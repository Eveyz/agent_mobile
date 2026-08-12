use std::pin::Pin;
use std::sync::Arc;

use agent_protocol::{
    ErrorCode, ModelCacheHint, ModelCacheStrategy, ModelRequest, ModelSettings, RuntimeError,
};
use async_trait::async_trait;
use futures::Stream;
use tokio_util::sync::CancellationToken;

use crate::client::{ClientCacheHint, OpenAIClient};
use crate::types::StreamEvent;

pub type ModelStream =
    Pin<Box<dyn Stream<Item = Result<StreamEvent, RuntimeError>> + Send + 'static>>;

#[async_trait]
pub trait ModelTransport: Send + Sync {
    async fn stream(
        &self,
        request: ModelRequest,
        cancellation: CancellationToken,
    ) -> Result<ModelStream, RuntimeError>;
}

pub struct ModelTransportSelection {
    pub transport: Arc<dyn ModelTransport>,
    pub settings: ModelSettings,
}

pub trait ModelTransportFactory: Send + Sync {
    fn create(&self, model: &str) -> Result<ModelTransportSelection, RuntimeError>;
}

pub struct LegacyOpenAITransportFactory {
    config: crate::config::Config,
}

impl LegacyOpenAITransportFactory {
    pub fn new(config: crate::config::Config) -> Self {
        Self { config }
    }

    pub(crate) fn build_client(&self, model_config: crate::config::ModelConfig) -> OpenAIClient {
        let mut current = model_config.clone();
        let mut fallbacks = Vec::new();
        for _ in 0..3 {
            let Some(fallback_name) = current.fallback_model.as_deref() else {
                break;
            };
            let Some(fallback_config) = self.config.get_model(fallback_name).cloned() else {
                break;
            };
            fallbacks.push(fallback_config.clone());
            current = fallback_config;
        }

        let mut client = None;
        for fallback_config in fallbacks.into_iter().rev() {
            client = Some(match client {
                Some(child) => OpenAIClient::with_fallback(fallback_config, Some(child)),
                None => OpenAIClient::new(fallback_config),
            });
        }
        match client {
            Some(child) => OpenAIClient::with_fallback(model_config, Some(child)),
            None => OpenAIClient::new(model_config),
        }
    }
}

impl ModelTransportFactory for LegacyOpenAITransportFactory {
    fn create(&self, model: &str) -> Result<ModelTransportSelection, RuntimeError> {
        let model_config = self
            .config
            .get_model(model)
            .cloned()
            .ok_or_else(|| RuntimeError {
                code: ErrorCode::Configuration,
                message: format!("model '{model}' not found in transport factory"),
                retryable: false,
                details: Default::default(),
            })?;
        let settings = ModelSettings {
            model_id: model_config.model_id.clone(),
            max_context_tokens: model_config.max_context_tokens,
            max_output_tokens: model_config.max_tokens,
            max_iterations: model_config.max_iterations,
        };
        Ok(ModelTransportSelection {
            transport: Arc::new(LegacyOpenAITransport::new(self.build_client(model_config))),
            settings,
        })
    }
}

pub struct LegacyOpenAITransport {
    client: OpenAIClient,
}

impl LegacyOpenAITransport {
    pub fn new(client: OpenAIClient) -> Self {
        Self { client }
    }
}

fn transport_error(error: impl std::fmt::Display) -> RuntimeError {
    RuntimeError {
        code: ErrorCode::ModelTransport,
        message: error.to_string(),
        retryable: true,
        details: Default::default(),
    }
}

impl From<ModelCacheHint> for ClientCacheHint {
    fn from(hint: ModelCacheHint) -> Self {
        Self {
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
}

#[async_trait]
impl ModelTransport for LegacyOpenAITransport {
    async fn stream(
        &self,
        request: ModelRequest,
        cancellation: CancellationToken,
    ) -> Result<ModelStream, RuntimeError> {
        let stream = tokio::select! {
            _ = cancellation.cancelled() => return Err(cancelled_error()),
            result = self.client.chat_completion_stream_for_request(
                &request.messages,
                &request.tools,
                request.cache_hint.map(Into::into),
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

fn cancelled_error() -> RuntimeError {
    RuntimeError {
        code: ErrorCode::Cancelled,
        message: "model request cancelled".into(),
        retryable: false,
        details: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hint(strategy: ModelCacheStrategy) -> ModelCacheHint {
        ModelCacheHint {
            strategy,
            ..Default::default()
        }
    }

    #[test]
    fn legacy_cache_strategy_preserves_supported_values() {
        assert_eq!(
            ClientCacheHint::from(hint(ModelCacheStrategy::Full)).strategy,
            "full"
        );
        assert_eq!(
            ClientCacheHint::from(hint(ModelCacheStrategy::Partial)).strategy,
            "partial"
        );
        assert_eq!(
            ClientCacheHint::from(hint(ModelCacheStrategy::None)).strategy,
            "none"
        );
    }
}
