use std::sync::Arc;

use crate::client::OpenAIClient;
use agent_protocol::{ErrorCode, ModelSettings, RuntimeError};
pub use agent_runtime::{
    ModelStream, ModelTransport, ModelTransportFactory, ModelTransportSelection,
};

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
                Some(child) => {
                    OpenAIClient::with_fallback(provider_config(fallback_config), Some(child))
                }
                None => OpenAIClient::new(provider_config(fallback_config)),
            });
        }
        match client {
            Some(child) => OpenAIClient::with_fallback(provider_config(model_config), Some(child)),
            None => OpenAIClient::new(provider_config(model_config)),
        }
    }
}

pub fn provider_config(
    model: crate::config::ModelConfig,
) -> agent_provider_openai::OpenAIClientConfig {
    let supports_images = model.supports_images();
    let api_mode = model.resolved_api_mode();
    agent_provider_openai::OpenAIClientConfig {
        base_url: model.base_url,
        api_key: model.api_key,
        model_id: model.model_id,
        temperature: model.temperature,
        max_tokens: model.max_tokens,
        request_timeout_secs: model.request_timeout_secs,
        reasoning_effort: model.reasoning_effort,
        thinking_enabled: model.thinking_enabled,
        supports_images,
        api_mode,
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
            transport: Arc::new(agent_provider_openai::OpenAITransport::new(
                self.build_client(model_config),
            )),
            settings,
        })
    }
}

pub type LegacyOpenAITransport = agent_provider_openai::OpenAITransport;

#[cfg(test)]
mod tests {
    use agent_protocol::{ModelCacheHint, ModelCacheStrategy};

    fn hint(strategy: ModelCacheStrategy) -> ModelCacheHint {
        ModelCacheHint {
            strategy,
            ..Default::default()
        }
    }

    #[test]
    fn legacy_cache_strategy_preserves_supported_values() {
        assert_eq!(
            agent_provider_openai::client_cache_hint(hint(ModelCacheStrategy::Full)).strategy,
            "full"
        );
        assert_eq!(
            agent_provider_openai::client_cache_hint(hint(ModelCacheStrategy::Partial)).strategy,
            "partial"
        );
        assert_eq!(
            agent_provider_openai::client_cache_hint(hint(ModelCacheStrategy::None)).strategy,
            "none"
        );
    }
}
