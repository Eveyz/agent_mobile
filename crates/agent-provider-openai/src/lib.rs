pub mod providers;
pub mod resilience;
pub mod streaming;

use crate::resilience::{CircuitBreaker, CircuitBreakerConfig, calculate_backoff};
use agent_protocol::{
    ErrorCode, Message, ModelCacheHint, ModelCacheStrategy, ModelRequest,
    ModelStreamEvent as StreamEvent, RuntimeError, ToolCall, ToolDefinition,
};
use agent_runtime::{ModelStream, ModelTransport};
use anyhow::Result;
use async_trait::async_trait;
use reqwest::Response;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug)]
struct ProviderFailure {
    code: ErrorCode,
    message: String,
    retryable: bool,
}

impl std::fmt::Display for ProviderFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ProviderFailure {}

fn provider_failure(code: ErrorCode, message: impl Into<String>, retryable: bool) -> anyhow::Error {
    ProviderFailure {
        code,
        message: message.into(),
        retryable,
    }
    .into()
}

/// Cache hints handed to the client so it can (a) emit cache telemetry for
/// verification and (b) attach provider-specific cache markers
/// (e.g. Anthropic `cache_control`). Computed by `ContextEngine::cache_hint()`
/// and copied into this lightweight, dependency-free struct to avoid coupling
/// the client module to the context module.
#[derive(Clone, Copy)]
pub struct ClientCacheHint {
    pub stable_prefix_tokens: usize,
    pub can_reuse_cache: bool,
    pub strategy: &'static str,
    /// System + conversation history tokens that form a stable prefix
    /// (excludes the per-turn context injection that changes every turn).
    pub cacheable_prefix_tokens: usize,
    /// Milliseconds since the last turn (0 = first turn).
    pub last_turn_elapsed_ms: u64,
    /// True when the idle gap likely exceeds the provider's KV cache TTL.
    pub expected_cold_miss: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ApiMode {
    #[default]
    ChatCompletions,
    Responses,
    AnthropicMessages,
}

impl ApiMode {
    pub fn infer(base_url: &str, model_id: &str) -> Self {
        let url = base_url.to_lowercase();
        let model = model_id.to_lowercase();
        if url.contains("anthropic.com")
            || url.contains("api.anthropic")
            || model.contains("claude")
        {
            Self::AnthropicMessages
        } else if url.contains("/responses")
            || model.starts_with("o1")
            || model.starts_with("o3")
            || model.starts_with("o4")
            || model.contains("codex")
        {
            Self::Responses
        } else {
            Self::ChatCompletions
        }
    }
}

#[derive(Clone)]
pub struct OpenAIClientConfig {
    pub base_url: String,
    pub api_key: String,
    pub model_id: String,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    pub request_timeout_secs: u64,
    pub reasoning_effort: Option<String>,
    pub thinking_enabled: bool,
    pub supports_images: bool,
    pub api_mode: ApiMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAIEnvironment {
    pub api_key: String,
    pub base_url: String,
    pub model_id: String,
}

impl OpenAIEnvironment {
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| anyhow::anyhow!("OPENAI_API_KEY environment variable not set"))?;
        Ok(Self {
            api_key,
            base_url: std::env::var("OPENAI_BASE_URL")
                .unwrap_or_else(|_| "https://api.openai.com/v1".to_string()),
            model_id: std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_string()),
        })
    }
}

impl std::fmt::Debug for OpenAIClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAIClientConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &"[REDACTED]")
            .field("model_id", &self.model_id)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .field("request_timeout_secs", &self.request_timeout_secs)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("supports_images", &self.supports_images)
            .field("api_mode", &self.api_mode)
            .finish()
    }
}

#[derive(Debug, Clone, Default)]
pub struct RuntimeOverrides {
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
}

pub struct OpenAIClient {
    http: reqwest::Client,
    model: OpenAIClientConfig,
    overrides: RuntimeOverrides,
    circuit_breaker: Arc<CircuitBreaker>,
    fallback_client: Option<Box<OpenAIClient>>,
}

fn apply_request_max_output_tokens(
    body: &mut Value,
    api_mode: ApiMode,
    max_output_tokens: Option<u32>,
) {
    let Some(max_output_tokens) = max_output_tokens else {
        return;
    };
    let field = match api_mode {
        ApiMode::Responses => "max_output_tokens",
        ApiMode::ChatCompletions | ApiMode::AnthropicMessages => "max_tokens",
    };
    body[field] = serde_json::json!(max_output_tokens);
}

impl OpenAIClient {
    pub fn new(model: OpenAIClientConfig) -> Self {
        Self::with_fallback(model, None)
    }

    pub fn with_fallback(mut model: OpenAIClientConfig, fallback: Option<OpenAIClient>) -> Self {
        model.api_key = resolve_env_reference(&model.api_key);
        let http = Self::build_http_client(model.request_timeout_secs);
        Self {
            http,
            model,
            overrides: RuntimeOverrides {
                temperature: None,
                max_tokens: None,
            },
            circuit_breaker: CircuitBreaker::new(CircuitBreakerConfig::default()),
            fallback_client: fallback.map(Box::new),
        }
    }

    /// Reconfigure model without destroying the HTTP connection pool.
    pub fn switch_model(&mut self, model: OpenAIClientConfig) {
        let mut model = model;
        model.api_key = resolve_env_reference(&model.api_key);
        let new_timeout = Duration::from_secs(model.request_timeout_secs);
        let old_timeout = Duration::from_secs(self.model.request_timeout_secs);
        // Rebuild client only if timeout changed (affects connection pool settings)
        if new_timeout != old_timeout {
            self.http = Self::build_http_client(model.request_timeout_secs);
        }
        self.model = model;
    }

    pub fn model_id(&self) -> &str {
        &self.model.model_id
    }

    fn build_http_client(timeout_secs: u64) -> reqwest::Client {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs.saturating_add(30)))
            .read_timeout(Duration::from_secs(timeout_secs))
            .connect_timeout(Duration::from_secs(10))
            .pool_max_idle_per_host(32)
            .tcp_keepalive(Duration::from_secs(30))
            .no_gzip()
            .no_deflate()
            .no_brotli()
            .no_proxy()
            .build()
            .expect("failed to build http client")
    }

    pub fn set_temperature(&mut self, temp: f64) {
        self.overrides.temperature = Some(temp);
    }

    pub fn set_max_tokens(&mut self, max: u32) {
        self.overrides.max_tokens = Some(max);
    }

    fn build_request_body(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        stream: bool,
        cache_hint: Option<ClientCacheHint>,
        required_tool: Option<&str>,
    ) -> Value {
        let api_mode = self.model.api_mode;
        let temperature = self.overrides.temperature.or(self.model.temperature);
        let max_tokens = self.overrides.max_tokens.or(self.model.max_tokens);

        let mut body = providers::build_provider_body(
            api_mode,
            &self.model.model_id,
            messages,
            tools,
            stream,
            temperature,
            max_tokens,
            self.model.thinking_enabled,
            self.model.reasoning_effort.as_deref(),
            self.model.supports_images,
        );
        providers::apply_required_tool_choice(&mut body, api_mode, required_tool);

        // NVIDIA's API gateway wraps DeepSeek models behind a chat_template_kwargs
        // translation layer.  Sending top-level `thinking` / `reasoning_effort`
        // produces a 400 — they must live inside `chat_template_kwargs`.
        // Only applies to Chat Completions wire format.
        if api_mode == ApiMode::ChatCompletions {
            let is_nvidia = self.model.base_url.contains("nvidia.com");
            if is_nvidia {
                let mut ctk = serde_json::Map::new();
                if let Some(ref effort) = self.model.reasoning_effort {
                    ctk.insert("reasoning_effort".to_string(), serde_json::json!(effort));
                }
                if self.model.thinking_enabled {
                    ctk.insert("thinking".to_string(), serde_json::json!(true));
                }
                if !ctk.is_empty() {
                    body["chat_template_kwargs"] = serde_json::Value::Object(ctk);
                    body.as_object_mut().map(|o| {
                        o.remove("thinking");
                        o.remove("reasoning_effort");
                    });
                }
            } else {
                if let Some(effort) = &self.model.reasoning_effort {
                    body["reasoning_effort"] = serde_json::json!(effort);
                }
                if self.model.thinking_enabled {
                    body["thinking"] = serde_json::json!({
                        "type": "enabled"
                    });
                }
            }
        }

        // ── KV cache hint wiring ────────────────────────────────────
        if let Some(hint) = cache_hint {
            tracing::info!(
                target: "kv_cache",
                provider = %self.model.base_url,
                api_mode = ?api_mode,
                stable_prefix_tokens = hint.stable_prefix_tokens,
                cacheable_prefix_tokens = hint.cacheable_prefix_tokens,
                last_turn_elapsed_ms = hint.last_turn_elapsed_ms,
                expected_cold_miss = hint.expected_cold_miss,
                strategy = hint.strategy,
                can_reuse = hint.can_reuse_cache,
                "KV cache hint for this request"
            );

            if api_mode == ApiMode::AnthropicMessages
                && hint.can_reuse_cache
                && hint.strategy != "none"
            {
                // Anthropic: mark system with ephemeral cache_control when possible.
                if let Some(sys) = body.get_mut("system") {
                    if let Some(text) = sys.as_str() {
                        *sys = serde_json::json!([
                            {
                                "type": "text",
                                "text": text,
                                "cache_control": { "type": "ephemeral" }
                            }
                        ]);
                    }
                }
            } else if api_mode == ApiMode::ChatCompletions {
                let is_anthropic = self.model.base_url.contains("anthropic.com")
                    || self.model.base_url.contains("api.anthropic");
                if is_anthropic && hint.can_reuse_cache && hint.strategy != "none" {
                    if let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
                        for m in msgs.iter_mut() {
                            if m.get("role").and_then(|r| r.as_str()) == Some("system") {
                                if let Some(text) = m.get("content").and_then(|c| c.as_str()) {
                                    m["content"] = serde_json::json!([
                                        {
                                            "type": "text",
                                            "text": text,
                                            "cache_control": { "type": "ephemeral" }
                                        }
                                    ]);
                                }
                            }
                        }
                    }
                }
            }
        }

        body
    }

    pub async fn chat_completion(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
    ) -> Result<(String, Vec<ToolCall>)> {
        self.chat_completion_with_hint(messages, tools, None).await
    }

    /// Like [`chat_completion`](Self::chat_completion) but carries the KV cache
    /// hint so the client can emit cache telemetry and attach provider-specific
    /// cache markers.
    pub async fn chat_completion_with_hint(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        cache_hint: Option<ClientCacheHint>,
    ) -> Result<(String, Vec<ToolCall>)> {
        let body = self.build_request_body(messages, tools, false, cache_hint, None);
        let resp = self.send_with_retry(&body).await?;
        let data: Value = resp.json().await?;

        let choice = data["choices"][0]
            .as_object()
            .bail_if_none("no choices in response")?;

        let message = &choice["message"];
        let content = message["content"].as_str().unwrap_or("").to_string();

        let mut tool_calls: Vec<ToolCall> = if message["tool_calls"].is_array() {
            serde_json::from_value(message["tool_calls"].clone())?
        } else {
            vec![]
        };

        let mut seen = std::collections::HashSet::new();
        for (i, tc) in tool_calls.iter_mut().enumerate() {
            if tc.id.is_empty() {
                tc.id = format!("call_{}", uuid::Uuid::new_v4());
            }
            while !seen.insert(tc.id.clone()) {
                tc.id = format!("{}_{}", tc.id, i);
            }
        }

        Ok((content, tool_calls))
    }

    pub async fn chat_completion_stream(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
    ) -> Result<impl futures::Stream<Item = Result<StreamEvent>> + use<>> {
        self.chat_completion_stream_with_hint(messages, tools, None)
            .await
    }

    /// Like [`chat_completion_stream`](Self::chat_completion_stream) but carries
    /// the KV cache hint (see [`chat_completion_with_hint`]).
    pub async fn chat_completion_stream_with_hint(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        cache_hint: Option<ClientCacheHint>,
    ) -> Result<impl futures::Stream<Item = Result<StreamEvent>> + use<>> {
        self.chat_completion_stream_with_hint_and_required_tool(messages, tools, cache_hint, None)
            .await
    }

    /// Stream a completion while requiring the provider to call one named
    /// tool. Existing callers remain on automatic tool selection.
    pub async fn chat_completion_stream_with_hint_and_required_tool(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        cache_hint: Option<ClientCacheHint>,
        required_tool: Option<&str>,
    ) -> Result<impl futures::Stream<Item = Result<StreamEvent>> + use<>> {
        self.chat_completion_stream_for_request(messages, tools, cache_hint, required_tool, None)
            .await
    }

    /// Legacy transport entry point with per-request output token settings.
    pub async fn chat_completion_stream_for_request(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
        cache_hint: Option<ClientCacheHint>,
        required_tool: Option<&str>,
        max_output_tokens: Option<u32>,
    ) -> Result<impl futures::Stream<Item = Result<StreamEvent>> + use<>> {
        let request_t0 = std::time::Instant::now();
        let mut body = self.build_request_body(messages, tools, true, cache_hint, required_tool);
        apply_request_max_output_tokens(&mut body, self.model.api_mode, max_output_tokens);
        let request_build_ms = request_t0.elapsed().as_millis() as u64;
        let network_t0 = std::time::Instant::now();
        let resp = self.send_with_retry(&body).await?;
        let network_ms = network_t0.elapsed().as_millis() as u64;
        let status = resp.status();
        let ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("(none)");
        // info: one line per request — useful in prod for provider TTFB.
        tracing::info!(
            %status,
            content_type = %ct,
            request_build_ms,
            network_ms,
            http_ms = request_t0.elapsed().as_millis() as u64,
            model = %self.model.model_id,
            "LATENCY: LLM stream HTTP ready"
        );
        if !ct.starts_with("text/event-stream") {
            tracing::warn!(%status, %ct, "unexpected content-type for SSE stream");
        }
        Ok(streaming::SseParser::parse_stream(resp))
    }

    async fn send_with_retry(&self, body: &Value) -> Result<Response> {
        let mut current_client = self;

        loop {
            // Circuit breaker check — pause requests after repeated provider failures
            // so we don't hammer a dead endpoint. Fall back to the next model if set.
            if let Err(msg) = current_client.circuit_breaker.acquire_permit() {
                if let Some(ref fallback) = current_client.fallback_client {
                    tracing::warn!(
                        "Circuit breaker open for model {}: {}, falling back to {}",
                        current_client.model.model_id,
                        msg,
                        fallback.model.model_id
                    );
                    current_client = fallback.as_ref();
                    continue;
                }
                return Err(provider_failure(ErrorCode::ModelTransport, msg, true));
            }

            let url = providers::endpoint_for(
                current_client.model.api_mode,
                &current_client.model.base_url,
            );
            let base_delay = Duration::from_millis(500);
            let max_delay = Duration::from_secs(60);
            // Rate-limit retries (429 only) — separate from general network retries.
            // Transient 5xx / connection errors used to get only 3 attempts, which was too
            // few for flaky providers (a 503 is usually a brief overload). Bumped to match
            // the rate-limit budget (10) so behaviour is consistent across transient failures.
            // `calculate_backoff` still caps each wait at 60s, so the worst case is bounded.
            let rate_limit_max_retries = 10usize;
            let network_max_retries = 10usize;

            let mut final_error = None;
            let mut rate_limit_attempts = 0usize;
            let mut network_attempts = 0usize;

            loop {
                if rate_limit_attempts >= rate_limit_max_retries
                    || network_attempts >= network_max_retries
                {
                    break;
                }

                let mut req = current_client.http.post(&url).json(body);

                // Anthropic Messages uses x-api-key + version header, not Bearer.
                if current_client.model.api_mode == ApiMode::AnthropicMessages {
                    req = req
                        .header("x-api-key", &current_client.model.api_key)
                        .header("anthropic-version", "2023-06-01");
                } else {
                    req = req.bearer_auth(&current_client.model.api_key);
                }

                let resp = req.send().await;

                match resp {
                    Ok(r) if r.status().is_success() => {
                        current_client.circuit_breaker.record_success();
                        return Ok(r);
                    }
                    Ok(r) if r.status().as_u16() == 429 => {
                        current_client.circuit_breaker.record_failure();
                        rate_limit_attempts += 1;
                        if rate_limit_attempts >= rate_limit_max_retries {
                            final_error = Some(provider_failure(
                                ErrorCode::ModelTransport,
                                "The AI model service is rate-limiting requests right now (HTTP 429). I retried several times but it is still busy — please wait a moment and try again.",
                                true,
                            ));
                            break;
                        }

                        let retry_after = r
                            .headers()
                            .get("retry-after")
                            .and_then(|v| v.to_str().ok())
                            .and_then(|v| v.parse::<u64>().ok())
                            .map(Duration::from_secs);

                        let delay = retry_after.unwrap_or_else(|| {
                            calculate_backoff(rate_limit_attempts as u32, base_delay, max_delay)
                        });
                        tracing::warn!(
                            "Model {} 429 rate limited, attempt {}/{}, retrying in {:?}",
                            current_client.model.model_id,
                            rate_limit_attempts,
                            rate_limit_max_retries,
                            delay
                        );
                        tokio::time::sleep(delay).await;
                    }
                    Ok(r) if r.status().is_server_error() => {
                        current_client.circuit_breaker.record_failure();
                        network_attempts += 1;
                        if network_attempts >= network_max_retries {
                            final_error = Some(provider_failure(
                                ErrorCode::ModelTransport,
                                format!(
                                    "The AI model service is temporarily unavailable (it returned a {} error). I retried several times but it is still not responding — this is usually a brief overload on the provider's side, so please try again in a minute.",
                                    r.status()
                                ),
                                true,
                            ));
                            break;
                        }
                        let delay =
                            calculate_backoff(network_attempts as u32, base_delay, max_delay);
                        tracing::warn!(
                            "Model {} server error {}, attempt {}/{}, retrying in {:?}",
                            current_client.model.model_id,
                            r.status(),
                            network_attempts,
                            network_max_retries,
                            delay
                        );
                        tokio::time::sleep(delay).await;
                    }
                    Ok(r) => {
                        current_client.circuit_breaker.record_failure();
                        let status = r.status();
                        let body_text = r.text().await.unwrap_or_default();
                        // Trim the provider's raw error body so it stays readable in the UI.
                        let detail = if body_text.chars().count() > 300 {
                            format!("{}…", body_text.chars().take(300).collect::<String>())
                        } else {
                            body_text
                        };
                        final_error = Some(provider_failure(
                            ErrorCode::Configuration,
                            format!(
                                "The AI model service rejected the request (HTTP {}). This is usually a configuration problem — e.g. an invalid API key, model name, or request parameter. Details: {}",
                                status, detail
                            ),
                            false,
                        ));
                        break;
                    }
                    Err(e) => {
                        current_client.circuit_breaker.record_failure();
                        network_attempts += 1;
                        if network_attempts >= network_max_retries {
                            final_error = Some(provider_failure(
                                ErrorCode::ModelTransport,
                                format!(
                                    "I couldn't reach the AI model service (a network error occurred: {}). I retried several times without success. Please check your internet connection and the provider's status, then try again.",
                                    e
                                ),
                                true,
                            ));
                            break;
                        }
                        let delay =
                            calculate_backoff(network_attempts as u32, base_delay, max_delay);
                        tracing::warn!(
                            "Model {} network error: {}, attempt {}/{}, retrying in {:?}",
                            current_client.model.model_id,
                            e,
                            network_attempts,
                            network_max_retries,
                            delay
                        );
                        tokio::time::sleep(delay).await;
                    }
                }
            }

            // If we broke out of the loop with an error, try fallback
            if let Some(ref fallback) = current_client.fallback_client {
                tracing::warn!(
                    "Model {} exhausted retries or failed, falling back to {}",
                    current_client.model.model_id,
                    fallback.model.model_id
                );
                current_client = fallback.as_ref();
                continue;
            }

            if let Some(e) = final_error {
                return Err(e);
            }
            return Err(provider_failure(
                ErrorCode::ModelTransport,
                "maximum provider retries exceeded",
                true,
            ));
        }
    }
}

pub struct OpenAITransport {
    client: OpenAIClient,
}

impl OpenAITransport {
    pub fn new(client: OpenAIClient) -> Self {
        Self { client }
    }
}

fn transport_error(error: anyhow::Error) -> RuntimeError {
    if let Some(provider) = error.downcast_ref::<ProviderFailure>() {
        return RuntimeError {
            code: provider.code.clone(),
            message: provider.message.clone(),
            retryable: provider.retryable,
            details: Default::default(),
        };
    }
    let message = error.to_string();
    let retryable = !message.starts_with("invalid provider SSE payload:")
        && !message.starts_with("API returned non-SSE response:");
    RuntimeError {
        code: ErrorCode::ModelTransport,
        message,
        retryable,
        details: Default::default(),
    }
}

pub fn client_cache_hint(hint: ModelCacheHint) -> ClientCacheHint {
    ClientCacheHint {
        stable_prefix_tokens: hint.stable_prefix_tokens,
        can_reuse_cache: hint.can_reuse_cache,
        strategy: match hint.strategy {
            ModelCacheStrategy::Full => "full",
            ModelCacheStrategy::Partial => "partial",
            ModelCacheStrategy::None => "none",
        },
        cacheable_prefix_tokens: hint.cacheable_prefix_tokens,
        last_turn_elapsed_ms: hint.last_turn_elapsed_ms,
        expected_cold_miss: hint.expected_cold_miss,
    }
}

#[async_trait]
impl ModelTransport for OpenAITransport {
    async fn stream(
        &self,
        request: ModelRequest,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> Result<ModelStream, RuntimeError> {
        let stream = tokio::select! {
            _ = cancellation.cancelled() => return Err(RuntimeError {
                code: ErrorCode::Cancelled,
                message: "model request cancelled".into(),
                retryable: false,
                details: Default::default(),
            }),
            result = self.client.chat_completion_stream_for_request(
                &request.messages,
                &request.tools,
                request.cache_hint.map(client_cache_hint),
                request.required_tool.as_deref(),
                request.max_output_tokens,
            ) => result.map_err(transport_error)?,
        };

        use futures::StreamExt;
        Ok(Box::pin(
            stream
                .map(|event| event.map_err(transport_error))
                .take_until(cancellation.cancelled_owned()),
        ))
    }
}

pub fn resolve_env_reference(value: &str) -> String {
    let trimmed = value.trim();
    if let Some(name) = trimmed
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
    {
        std::env::var(name).unwrap_or_else(|_| value.to_owned())
    } else {
        value.to_owned()
    }
}

trait OptionExt<T> {
    fn bail_if_none(self, msg: &str) -> Result<T>;
}

impl<T> OptionExt<T> for Option<T> {
    fn bail_if_none(self, msg: &str) -> Result<T> {
        self.ok_or_else(|| anyhow::anyhow!("{msg}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_debug_redacts_api_key() {
        let config = OpenAIClientConfig {
            base_url: "https://example.invalid/v1".into(),
            api_key: "super-secret".into(),
            model_id: "model".into(),
            temperature: None,
            max_tokens: None,
            request_timeout_secs: 10,
            reasoning_effort: None,
            thinking_enabled: false,
            supports_images: false,
            api_mode: ApiMode::ChatCompletions,
        };
        let debug = format!("{config:?}");
        assert!(!debug.contains("super-secret"));
        assert!(debug.contains("[REDACTED]"));
    }

    #[test]
    fn request_token_override_uses_each_provider_wire_field() {
        for (mode, field) in [
            (ApiMode::ChatCompletions, "max_tokens"),
            (ApiMode::Responses, "max_output_tokens"),
            (ApiMode::AnthropicMessages, "max_tokens"),
        ] {
            let mut body = serde_json::json!({});
            apply_request_max_output_tokens(&mut body, mode, Some(2048));
            assert_eq!(body[field], 2048);
        }
    }

    #[test]
    fn provider_error_mapping_distinguishes_configuration_parse_and_network_failures() {
        let configuration = transport_error(provider_failure(
            ErrorCode::Configuration,
            "HTTP 401",
            false,
        ));
        assert_eq!(configuration.code, ErrorCode::Configuration);
        assert!(!configuration.retryable);

        let malformed = transport_error(anyhow::anyhow!(
            "invalid provider SSE payload: expected value"
        ));
        assert_eq!(malformed.code, ErrorCode::ModelTransport);
        assert!(!malformed.retryable);

        let network = transport_error(anyhow::anyhow!("stream error: connection reset"));
        assert!(network.retryable);
    }
}
