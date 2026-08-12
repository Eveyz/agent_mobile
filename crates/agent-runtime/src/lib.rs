//! Provider-neutral runtime interfaces.
//!
//! This crate intentionally has no HTTP client, filesystem, process, database,
//! environment-variable, or product dependency.

use std::pin::Pin;
use std::sync::Arc;

use agent_protocol::{
    ContextRequest, DynamicContext, ErrorCode, ModelRequest, ModelSettings, ModelStreamEvent,
    RuntimeError, ToolCall, ToolCapability, ToolCatalogContext, ToolDefinition,
    ToolInvocationContext, ToolOutcome, ToolProgress, ToolSchedulingHint,
};
use async_trait::async_trait;
use futures::Stream;
use tokio_util::sync::CancellationToken;

mod runtime;

pub use runtime::{AgentRuntime, AgentRuntimeBuilder, RunHandle, RuntimeConfig};
pub use runtime::{IdGenerator, ProcessIdGenerator};

pub type ModelStream =
    Pin<Box<dyn Stream<Item = Result<ModelStreamEvent, RuntimeError>> + Send + 'static>>;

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

#[async_trait]
pub trait ToolHost: Send + Sync {
    async fn catalog(
        &self,
        context: ToolCatalogContext,
    ) -> Result<Vec<ToolDefinition>, RuntimeError>;

    async fn invoke(
        &self,
        call: ToolCall,
        context: ToolInvocationContext,
    ) -> Result<ToolOutcome, RuntimeError>;

    async fn scheduling_hint(
        &self,
        _call: &ToolCall,
        _context: &ToolInvocationContext,
    ) -> Result<ToolSchedulingHint, RuntimeError> {
        Ok(ToolSchedulingHint::default())
    }

    async fn invoke_with_progress(
        &self,
        call: ToolCall,
        context: ToolInvocationContext,
        progress: Arc<dyn Fn(ToolProgress) + Send + Sync>,
    ) -> Result<ToolOutcome, RuntimeError> {
        let _ = progress;
        self.invoke(call, context).await
    }
}

#[derive(Default)]
pub struct EmptyToolHost;

#[async_trait]
impl ToolHost for EmptyToolHost {
    async fn catalog(
        &self,
        _context: ToolCatalogContext,
    ) -> Result<Vec<ToolDefinition>, RuntimeError> {
        Ok(Vec::new())
    }

    async fn invoke(
        &self,
        call: ToolCall,
        _context: ToolInvocationContext,
    ) -> Result<ToolOutcome, RuntimeError> {
        Err(RuntimeError {
            code: ErrorCode::ToolExecution,
            message: format!("tool '{}' is not available", call.function.name),
            retryable: false,
            details: Default::default(),
        })
    }
}

#[async_trait]
pub trait ContextProvider: Send + Sync {
    async fn dynamic_context(
        &self,
        request: ContextRequest,
    ) -> Result<DynamicContext, RuntimeError>;
}

/// A generic authorization seam. The runtime reasons only about the host's
/// declared capabilities; it never parses shell commands, paths, or tool names.
pub trait ToolPolicy: Send + Sync {
    fn evaluate(&self, call: &ToolCall, capabilities: &[ToolCapability]) -> PolicyDecision;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyDecision {
    Allow,
    Deny { reason: String },
    Ask { reason: String },
}

#[derive(Default)]
pub struct AllowAllPolicy;

impl ToolPolicy for AllowAllPolicy {
    fn evaluate(&self, _call: &ToolCall, _capabilities: &[ToolCapability]) -> PolicyDecision {
        PolicyDecision::Allow
    }
}

#[derive(Default)]
pub struct EmptyContextProvider;

#[async_trait]
impl ContextProvider for EmptyContextProvider {
    async fn dynamic_context(
        &self,
        _request: ContextRequest,
    ) -> Result<DynamicContext, RuntimeError> {
        Ok(DynamicContext::default())
    }
}
