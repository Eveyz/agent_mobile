use crate::types::{FunctionCall, StreamEvent, ToolCall};

pub struct ToolCallAccumulator {
    calls: std::collections::HashMap<usize, PartialToolCall>,
}

#[derive(Default)]
struct PartialToolCall {
    id: Option<String>,
    function_name: Option<String>,
    arguments: String,
    /// Last path hint we already notified the UI about (dedupe).
    notified_hint_path: Option<String>,
    /// Whether we have emitted at least one preparing notification for this slot.
    notified_once: bool,
}

/// Snapshot of a partial tool call worth surfacing to the UI mid-stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolPreparingNotify {
    pub index: usize,
    pub call_id: Option<String>,
    pub name: Option<String>,
    pub hint_path: Option<String>,
}

impl Default for ToolCallAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallAccumulator {
    pub fn new() -> Self {
        Self {
            calls: std::collections::HashMap::new(),
        }
    }

    /// Push a tool-call delta. Returns a notify snapshot when name, call_id, or
    /// hint_path first becomes available / changes — so callers can emit
    /// `tool_preparing` without flooding on every args fragment.
    pub fn push(&mut self, event: StreamEvent) -> Option<ToolPreparingNotify> {
        let StreamEvent::ToolCallDelta {
            index,
            id,
            function_name,
            arguments_delta,
        } = event
        else {
            return None;
        };

        let entry = self.calls.entry(index).or_default();
        let mut changed = !entry.notified_once;

        if let Some(id) = id {
            if entry.id.as_ref() != Some(&id) {
                entry.id = Some(id);
                changed = true;
            }
        }
        if let Some(name) = function_name {
            if entry.function_name.as_ref() != Some(&name) {
                entry.function_name = Some(name);
                changed = true;
            }
        }
        if let Some(delta) = arguments_delta {
            entry.arguments.push_str(&delta);
        }

        let hint = extract_path_hint(&entry.arguments);
        if hint.is_some() && hint != entry.notified_hint_path {
            entry.notified_hint_path = hint.clone();
            changed = true;
        }

        if !changed {
            return None;
        }

        entry.notified_once = true;
        Some(ToolPreparingNotify {
            index,
            call_id: entry.id.clone(),
            name: entry.function_name.clone(),
            hint_path: entry.notified_hint_path.clone(),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    pub fn into_tool_calls(self) -> Vec<ToolCall> {
        let mut sorted: Vec<_> = self.calls.into_iter().collect();
        sorted.sort_by_key(|(i, _)| *i);

        let mut seen_ids = std::collections::HashSet::new();

        sorted
            .into_iter()
            .filter_map(|(i, partial)| {
                let mut id = partial
                    .id
                    .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4()));

                while !seen_ids.insert(id.clone()) {
                    id = format!("{}_{}", id, i);
                }

                Some(ToolCall {
                    id,
                    call_type: "function".to_string(),
                    function: FunctionCall {
                        name: partial.function_name?,
                        arguments: partial.arguments,
                    },
                })
            })
            .collect()
    }
}

/// Best-effort extract of `"path"` / `"file_path"` from a partial JSON args
/// string. Does not require the full object to be valid JSON.
pub fn extract_path_hint(partial_args: &str) -> Option<String> {
    for key in ["\"path\"", "\"file_path\"", "\"file\""] {
        if let Some(v) = extract_json_string_after_key(partial_args, key) {
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn extract_json_string_after_key(s: &str, key: &str) -> Option<String> {
    let pos = s.find(key)?;
    let rest = &s[pos + key.len()..];
    let trimmed = rest.trim_start();
    let after_colon = trimmed.strip_prefix(':')?.trim_start();
    let after_quote = after_colon.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = after_quote.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some(n) => out.push(n),
                None => return None, // incomplete escape
            },
            '"' => return Some(out), // complete string only
            _ => out.push(c),
        }
    }
    // Incomplete string — wait for the closing quote before notifying.
    None
}

// ── Token accumulator (IPC debouncer) ───────────────────────────────

/// Default flush cadence ≈ one display frame (60fps). Keeps UI updates smooth
/// while still coalescing per-token IPC fan-out.
const DEFAULT_MAX_INTERVAL: std::time::Duration = std::time::Duration::from_millis(16);
/// Cap burst size so a fast model cannot dump a whole paragraph in one frame.
const DEFAULT_MAX_CHARS: usize = 64;

/// Time-and-size based accumulator that batches streaming text/thinking
/// deltas before emitting them, cutting IPC fan-out vs per-token emits.
///
/// A flush is triggered when:
/// 1. `max_interval` has elapsed since the last flush (default 16ms ~ 60fps), or
/// 2. `max_chars` of pending text has accumulated (default 64), or
/// 3. `force_flush()` is called (e.g. on `StreamEvent::Done`).
///
/// Callers should also select on [`Self::pending_flush_delay`] so pending text
/// is emitted on the interval even when the upstream SSE pauses mid-burst.
///
/// Pending text and thinking are tracked separately so they don't get mixed.
pub struct TokenAccumulator {
    text: String,
    thinking: String,
    last_flush: std::time::Instant,
    max_interval: std::time::Duration,
    max_chars: usize,
}

impl TokenAccumulator {
    pub fn new() -> Self {
        Self::with_params(DEFAULT_MAX_INTERVAL, DEFAULT_MAX_CHARS)
    }

    pub fn with_params(max_interval: std::time::Duration, max_chars: usize) -> Self {
        Self {
            text: String::new(),
            thinking: String::new(),
            last_flush: std::time::Instant::now(),
            max_interval,
            max_chars,
        }
    }

    pub fn push_text(&mut self, delta: &str) {
        self.text.push_str(delta);
    }

    pub fn push_thinking(&mut self, delta: &str) {
        self.thinking.push_str(delta);
    }

    pub fn has_pending(&self) -> bool {
        !self.text.is_empty() || !self.thinking.is_empty()
    }

    /// Remaining time until the interval flush is due, if anything is pending.
    /// `Some(0)` means flush immediately (interval already elapsed).
    pub fn pending_flush_delay(&self) -> Option<std::time::Duration> {
        if !self.has_pending() {
            return None;
        }
        Some(
            self.max_interval
                .checked_sub(self.last_flush.elapsed())
                .unwrap_or(std::time::Duration::ZERO),
        )
    }

    pub fn should_flush(&self) -> bool {
        let total = self.text.len() + self.thinking.len();
        total >= self.max_chars || self.last_flush.elapsed() >= self.max_interval
    }

    /// Drain pending text/thinking into `(text, thinking)`, resetting the timer.
    /// Returns `None` if nothing is pending.
    pub fn flush(&mut self) -> Option<(String, String)> {
        if self.text.is_empty() && self.thinking.is_empty() {
            return None;
        }
        let text = std::mem::take(&mut self.text);
        let thinking = std::mem::take(&mut self.thinking);
        self.last_flush = std::time::Instant::now();
        Some((text, thinking))
    }

    /// Force a flush regardless of thresholds (e.g. on stream end).
    pub fn force_flush(&mut self) -> Option<(String, String)> {
        self.last_flush = std::time::Instant::now() - self.max_interval;
        self.flush()
    }
}

impl Default for TokenAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_text_and_thinking_separately() {
        let mut acc = TokenAccumulator::new();
        acc.push_text("answer");
        acc.push_thinking("reasoning");
        assert_eq!(
            acc.force_flush(),
            Some(("answer".into(), "reasoning".into()))
        );
    }

    #[test]
    fn extracts_completed_path_hint() {
        assert_eq!(
            extract_path_hint(r#"{"path":"src/main.rs"}"#),
            Some("src/main.rs".into())
        );
        assert_eq!(extract_path_hint(r#"{"path":"src/main"#), None);
    }
}
