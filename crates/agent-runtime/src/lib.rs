//! Provider-neutral runtime interfaces.
//!
//! This crate intentionally has no HTTP client, filesystem, process, database,
//! environment-variable, or product dependency.

use std::pin::Pin;
use std::sync::Arc;

use agent_protocol::{ModelRequest, ModelSettings, ModelStreamEvent, RuntimeError};
use async_trait::async_trait;
use futures::Stream;
use tokio_util::sync::CancellationToken;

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
