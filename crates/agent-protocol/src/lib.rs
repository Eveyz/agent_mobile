//! Stable, serializable types shared by agent runtimes, hosts, and bindings.
//!
//! This crate deliberately has no async runtime, HTTP, filesystem, or database
//! dependencies. Provider and host adapters translate their native values at
//! this boundary.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

pub type RunId = String;
pub type SessionId = String;
pub type PromptId = String;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::System => write!(f, "system"),
            Self::User => write!(f, "user"),
            Self::Assistant => write!(f, "assistant"),
            Self::Tool => write!(f, "tool"),
        }
    }
}

fn serialize_content<S>(content: &Option<String>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match content {
        Some(content) => serializer.serialize_str(content),
        None => serializer.serialize_str(""),
    }
}

fn deserialize_content<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<String>::deserialize(deserializer)? {
        Some(value) if value.is_empty() => Ok(None),
        other => Ok(other),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReasoningState {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encrypted_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

impl ReasoningState {
    pub fn from_text(text: impl Into<String>) -> Self {
        let text = text.into();
        if text.is_empty() {
            Self::default()
        } else {
            Self {
                text: Some(text),
                ..Self::default()
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.text.as_ref().is_none_or(String::is_empty)
            && self.encrypted_content.as_ref().is_none_or(String::is_empty)
            && self.signature.as_ref().is_none_or(String::is_empty)
            && self.summary.as_ref().is_none_or(String::is_empty)
    }

    pub fn has_opaque_blob(&self) -> bool {
        self.encrypted_content
            .as_ref()
            .is_some_and(|value| !value.is_empty())
            || self
                .signature
                .as_ref()
                .is_some_and(|value| !value.is_empty())
    }
}

/// Provider-ready image content. The protocol carries only an opaque URL or
/// data URL; adapters never read a local path.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageAttachment {
    pub url: String,
    pub mime_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(
        serialize_with = "serialize_content",
        deserialize_with = "deserialize_content"
    )]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<ImageAttachment>>,
}

impl Message {
    fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            model: None,
            metadata: None,
            reasoning: None,
            images: None,
        }
    }

    pub fn system(content: &str) -> Self {
        Self::new(Role::System, content)
    }

    pub fn user(content: &str) -> Self {
        Self::new(Role::User, content)
    }

    pub fn user_with_model(content: &str, model: &str) -> Self {
        let mut message = Self::user(content);
        message.model = Some(model.to_owned());
        message
    }

    pub fn assistant(content: &str) -> Self {
        Self::new(Role::Assistant, content)
    }

    pub fn assistant_with_tools(content: &str, tool_calls: Vec<ToolCall>) -> Self {
        let mut message = Self::assistant(content);
        message.tool_calls = Some(tool_calls);
        message
    }

    pub fn tool(tool_call_id: String, content: String, tool_name: Option<String>) -> Self {
        let mut message = Self::new(Role::Tool, content);
        message.tool_call_id = Some(tool_call_id);
        message.name = tool_name;
        message
    }

    pub fn with_reasoning(mut self, reasoning: ReasoningState) -> Self {
        if !reasoning.is_empty() {
            self.reasoning = Some(reasoning);
        }
        self
    }

    pub fn with_images(mut self, images: Vec<ImageAttachment>) -> Self {
        if !images.is_empty() {
            self.images = Some(images);
        }
        self
    }

    pub fn token_count(&self) -> usize {
        let mut count = 4;
        if let Some(content) = &self.content {
            count += content.len() / 4;
        }
        if let Some(tool_calls) = &self.tool_calls {
            for call in tool_calls {
                count += call.function.name.len() / 4;
                count += call.function.arguments.len() / 4;
                count += 10;
            }
        }
        if let Some(reasoning) = &self.reasoning {
            count += reasoning.text.as_ref().map_or(0, |value| value.len() / 4);
            count += reasoning
                .encrypted_content
                .as_ref()
                .map_or(0, |value| value.len() / 4);
            count += reasoning
                .signature
                .as_ref()
                .map_or(0, |value| value.len() / 4);
        }
        count
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionSchema,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<ToolCapability>,
}

/// Host-declared effects used by runtime policy. These are intentionally
/// platform-neutral: a runtime can authorize effects without knowing whether
/// a tool is implemented by Rust, Flutter, MCP, or a remote service.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ToolCapability {
    Read,
    Write,
    Network,
    Execute,
    Destructive,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionSchema {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelCacheStrategy {
    Full,
    Partial,
    #[default]
    None,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelCacheHint {
    pub stable_prefix_tokens: usize,
    pub cacheable_prefix_tokens: usize,
    pub can_reuse_cache: bool,
    pub strategy: ModelCacheStrategy,
    pub last_turn_elapsed_ms: u64,
    pub expected_cold_miss: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelSettings {
    pub model_id: String,
    pub max_context_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    pub max_iterations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelRequest {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_tool: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_hint: Option<ModelCacheHint>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ModelStreamEvent {
    TextDelta(String),
    ThinkingDelta(String),
    ReasoningBlob {
        encrypted_content: Option<String>,
        signature: Option<String>,
        summary: Option<String>,
    },
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        function_name: Option<String>,
        arguments_delta: Option<String>,
    },
    Done,
    CacheUsage {
        prompt_cache_hit_tokens: Option<u64>,
        prompt_cache_miss_tokens: Option<u64>,
    },
    CompleteWithUsage {
        prompt_cache_hit_tokens: Option<u64>,
        prompt_cache_miss_tokens: Option<u64>,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CacheUsage {
    pub hit_tokens: u64,
    pub miss_tokens: u64,
}

impl CacheUsage {
    pub fn total(&self) -> u64 {
        self.hit_tokens + self.miss_tokens
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            self.hit_tokens as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolExecutionMode {
    Sequential,
    #[default]
    Parallel,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum MessageDelta {
    Thinking(String),
    Text(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactRef {
    /// Opaque host-defined locator. The runtime must not parse or dereference it.
    pub locator: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCatalogContext {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolInvocationContext {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<SessionId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// Opaque scheduling declarations supplied by a host. Matching read/write
/// keys are ordered by the runtime without interpreting their meaning.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSchedulingHint {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub writes: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContextRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<SessionId>,
    pub iteration: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conversation: Vec<Message>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DynamicContext {
    pub content: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolOutcomeKind {
    #[default]
    Success,
    Error,
    Cancelled,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolOutcome {
    #[serde(default)]
    pub kind: ToolOutcomeKind,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<ArtifactRef>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
    /// Optional host-defined clarification required before the outcome can be
    /// returned to the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_request: Option<InputRequest>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolProgress {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl ArtifactRef {
    pub fn new(locator: impl Into<String>) -> Self {
        Self {
            locator: locator.into(),
            mime_type: None,
            size_bytes: None,
            sha256: None,
            metadata: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolResultRecord {
    pub tool_call_id: String,
    pub tool_name: String,
    pub result: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<ArtifactRef>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// A run-scoped approval is bound to the exact catalog declaration the host
/// exposed when the user approved it. A changed definition is re-evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovedTool {
    pub name: String,
    pub definition: ToolDefinition,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    #[default]
    Created,
    Running,
    AwaitingApproval,
    AwaitingInput,
    Paused,
    Completed,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunSnapshot {
    pub run_id: RunId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<SessionId>,
    #[serde(default)]
    pub state: RunState,
    #[serde(default)]
    pub iteration: usize,
    /// True after the checkpointed conversation has been sent to the model
    /// for this iteration. Resume advances before sending again.
    #[serde(default)]
    pub turn_started: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_settings: Option<ModelSettings>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conversation: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_window: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rolling_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_approval: Option<ApprovalRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_input: Option<InputRequest>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_tools: Vec<ToolCall>,
    /// Completed tool invocations waiting for host clarification. Keyed by
    /// tool call ID so resume never repeats their side effects.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pending_tool_outcomes: BTreeMap<String, ToolOutcome>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub approved_tools: Vec<ApprovedTool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steering_queue: Vec<Message>,
    #[serde(default)]
    pub context_tokens: usize,
    #[serde(default)]
    pub sequence: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// Everything the runtime needs to start a run. Persistence owners load these
/// values before crossing the runtime boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StartRunRequest {
    pub input: Message,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<RunSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<SessionId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl RunState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }

    pub fn is_blocked(self) -> bool {
        matches!(
            self,
            Self::AwaitingApproval | Self::AwaitingInput | Self::Paused
        )
    }

    pub fn is_alive(self) -> bool {
        !self.is_terminal()
    }
}

impl fmt::Display for RunState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = match self {
            Self::Created => "created",
            Self::Running => "running",
            Self::AwaitingApproval => "awaiting_approval",
            Self::AwaitingInput => "awaiting_input",
            Self::Paused => "paused",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        };
        f.write_str(state)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalChoice {
    AllowOnce,
    AllowRun,
    Deny,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RuntimeCommand {
    Pause,
    Resume,
    Cancel,
    Steer {
        message: Box<Message>,
    },
    SwitchModel {
        model: String,
    },
    ResolveApproval {
        prompt_id: PromptId,
        choice: ApprovalChoice,
    },
    ResolveInput {
        prompt_id: PromptId,
        answer: serde_json::Value,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub prompt_id: PromptId,
    pub tool_call: ToolCall,
    pub reason: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputRequest {
    pub prompt_id: PromptId,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<serde_json::Value>,
}

/// Serializable event-stream response for bindings. A lagging consumer gets a
/// recovery snapshot instead of an untyped transport error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "stream", rename_all = "snake_case")]
pub enum EventStreamItem {
    Event { envelope: EventEnvelope },
    Gap { skipped: u64, snapshot: RunSnapshot },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RuntimeEvent {
    RunStarted,
    StateChanged {
        from: RunState,
        to: RunState,
    },
    TurnStarted {
        index: usize,
    },
    ModelTextDelta {
        message_id: String,
        delta: String,
    },
    ModelReasoningDelta {
        message_id: String,
        delta: String,
    },
    ModelCacheUsage {
        usage: CacheUsage,
    },
    ModelChanged {
        model: String,
    },
    MessageEnded {
        message_id: String,
        message: Message,
    },
    ToolStarted {
        call: ToolCall,
    },
    ToolProgress {
        call_id: String,
        progress: ToolProgress,
    },
    ToolEnded {
        call_id: String,
        result: ToolResultRecord,
    },
    ApprovalRequired {
        request: ApprovalRequest,
    },
    ApprovalResolved {
        prompt_id: PromptId,
        choice: ApprovalChoice,
    },
    InputRequired {
        request: InputRequest,
    },
    InputResolved {
        prompt_id: PromptId,
    },
    ContextCompacted {
        summary: String,
        tokens_before: usize,
        tokens_after: usize,
    },
    CheckpointUpdated,
    RunCompleted {
        final_message: Message,
    },
    RunCancelled {
        reason: String,
    },
    RunFailed {
        error: RuntimeError,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventDurability {
    Transient,
    Durable,
}

impl RuntimeEvent {
    pub fn durability(&self) -> EventDurability {
        match self {
            Self::ModelTextDelta { .. }
            | Self::ModelReasoningDelta { .. }
            | Self::ModelCacheUsage { .. }
            | Self::ToolProgress { .. }
            | Self::TurnStarted { .. }
            | Self::ToolStarted { .. } => EventDurability::Transient,
            Self::RunStarted
            | Self::StateChanged { .. }
            | Self::ModelChanged { .. }
            | Self::MessageEnded { .. }
            | Self::ToolEnded { .. }
            | Self::ApprovalRequired { .. }
            | Self::ApprovalResolved { .. }
            | Self::InputRequired { .. }
            | Self::InputResolved { .. }
            | Self::ContextCompacted { .. }
            | Self::CheckpointUpdated
            | Self::RunCompleted { .. }
            | Self::RunCancelled { .. }
            | Self::RunFailed { .. } => EventDurability::Durable,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventEnvelope {
    pub sequence: u64,
    pub event_id: String,
    pub run_id: RunId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<SessionId>,
    #[serde(flatten)]
    pub event: RuntimeEvent,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    Configuration,
    ModelTransport,
    ToolExecution,
    Context,
    Cancelled,
    Protocol,
    Internal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeError {
    pub code: ErrorCode,
    pub message: String,
    #[serde(default)]
    pub retryable: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub details: BTreeMap<String, serde_json::Value>,
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for RuntimeError {}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = match self {
            Self::Configuration => "configuration",
            Self::ModelTransport => "model_transport",
            Self::ToolExecution => "tool_execution",
            Self::Context => "context",
            Self::Cancelled => "cancelled",
            Self::Protocol => "protocol",
            Self::Internal => "internal",
        };
        f.write_str(code)
    }
}
