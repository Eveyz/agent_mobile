//! Compatibility facade for legacy callers.
//!
//! Provider HTTP, wire-format, retry, and SSE code lives in
//! `agent-provider-openai`. New runtime code should depend on `ModelTransport`
//! rather than this module.

pub use agent_provider_openai::{ClientCacheHint, OpenAIClient};

pub mod providers {
    pub use agent_provider_openai::providers::*;
}

pub mod resilience {
    pub use agent_provider_openai::resilience::*;
}

pub mod streaming {
    pub use agent_provider_openai::streaming::*;
}
