//! Deterministic host adapters for testing an `agent-runtime` through its
//! public interface. This crate performs no network or filesystem I/O.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use agent_protocol::{
    ContextRequest, DynamicContext, ErrorCode, EventEnvelope, ModelRequest, ModelStreamEvent,
    RuntimeError, RuntimeEvent, ToolCall, ToolCatalogContext, ToolDefinition,
    ToolInvocationContext, ToolOutcome,
};
use agent_runtime::{ContextProvider, ModelStream, ModelTransport, ToolHost};
use async_trait::async_trait;
use futures::stream;
use tokio_util::sync::CancellationToken;

type ScriptedTurn = Result<Vec<ModelStreamEvent>, RuntimeError>;

#[derive(Clone, Default)]
pub struct ScriptedModel {
    script: Arc<Mutex<VecDeque<ScriptedTurn>>>,
    requests: Arc<Mutex<Vec<ModelRequest>>>,
}

impl ScriptedModel {
    pub fn new(script: impl IntoIterator<Item = Vec<ModelStreamEvent>>) -> Self {
        Self {
            script: Arc::new(Mutex::new(script.into_iter().map(Ok).collect())),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_results(
        script: impl IntoIterator<Item = Result<Vec<ModelStreamEvent>, RuntimeError>>,
    ) -> Self {
        Self {
            script: Arc::new(Mutex::new(script.into_iter().collect())),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn requests(&self) -> Vec<ModelRequest> {
        self.requests.lock().expect("request log poisoned").clone()
    }
}

#[async_trait]
impl ModelTransport for ScriptedModel {
    async fn stream(
        &self,
        request: ModelRequest,
        cancellation: CancellationToken,
    ) -> Result<ModelStream, RuntimeError> {
        if cancellation.is_cancelled() {
            return Err(error(ErrorCode::Cancelled, "cancelled", false));
        }
        self.requests
            .lock()
            .expect("request log poisoned")
            .push(request);
        let turn = self
            .script
            .lock()
            .expect("script poisoned")
            .pop_front()
            .ok_or_else(|| error(ErrorCode::Protocol, "script exhausted", false))??;
        Ok(Box::pin(stream::iter(turn.into_iter().map(Ok))))
    }
}

#[derive(Clone, Default)]
pub struct FakeToolHost {
    catalog: Vec<ToolDefinition>,
    outcomes: Arc<Mutex<HashMap<String, ToolOutcome>>>,
    calls: Arc<Mutex<Vec<ToolCall>>>,
}

impl FakeToolHost {
    pub fn new(catalog: Vec<ToolDefinition>) -> Self {
        Self {
            catalog,
            ..Self::default()
        }
    }

    pub fn outcome(self, tool_name: impl Into<String>, outcome: ToolOutcome) -> Self {
        self.outcomes
            .lock()
            .expect("outcome map poisoned")
            .insert(tool_name.into(), outcome);
        self
    }

    pub fn calls(&self) -> Vec<ToolCall> {
        self.calls.lock().expect("call log poisoned").clone()
    }
}

#[async_trait]
impl ToolHost for FakeToolHost {
    async fn catalog(
        &self,
        _context: ToolCatalogContext,
    ) -> Result<Vec<ToolDefinition>, RuntimeError> {
        Ok(self.catalog.clone())
    }

    async fn invoke(
        &self,
        call: ToolCall,
        _context: ToolInvocationContext,
    ) -> Result<ToolOutcome, RuntimeError> {
        self.calls
            .lock()
            .expect("call log poisoned")
            .push(call.clone());
        self.outcomes
            .lock()
            .expect("outcome map poisoned")
            .get(&call.function.name)
            .cloned()
            .ok_or_else(|| error(ErrorCode::ToolExecution, "missing fake tool outcome", false))
    }
}

#[derive(Clone, Default)]
pub struct InMemoryContextProvider {
    pub content: String,
    requests: Arc<Mutex<Vec<ContextRequest>>>,
}

impl InMemoryContextProvider {
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn requests(&self) -> Vec<ContextRequest> {
        self.requests.lock().expect("context log poisoned").clone()
    }
}

#[async_trait]
impl ContextProvider for InMemoryContextProvider {
    async fn dynamic_context(
        &self,
        request: ContextRequest,
    ) -> Result<DynamicContext, RuntimeError> {
        self.requests
            .lock()
            .expect("context log poisoned")
            .push(request);
        Ok(DynamicContext {
            content: self.content.clone(),
            metadata: BTreeMap::new(),
        })
    }
}

pub struct EventCollector;

impl EventCollector {
    pub async fn until_terminal(
        receiver: &mut tokio::sync::broadcast::Receiver<EventEnvelope>,
    ) -> Vec<EventEnvelope> {
        let mut events = Vec::new();
        loop {
            let envelope = tokio::time::timeout(std::time::Duration::from_secs(5), receiver.recv())
                .await
                .expect("runtime did not reach a terminal event")
                .expect("runtime event channel closed");
            let terminal = matches!(
                envelope.event,
                RuntimeEvent::RunCompleted { .. }
                    | RuntimeEvent::RunCancelled { .. }
                    | RuntimeEvent::RunFailed { .. }
            );
            events.push(envelope);
            if terminal {
                return events;
            }
        }
    }

    pub fn assert_monotonic(events: &[EventEnvelope]) {
        assert!(
            events
                .windows(2)
                .all(|pair| pair[0].sequence < pair[1].sequence)
        );
    }
}

pub fn error(code: ErrorCode, message: impl Into<String>, retryable: bool) -> RuntimeError {
    RuntimeError {
        code,
        message: message.into(),
        retryable,
        details: BTreeMap::new(),
    }
}
