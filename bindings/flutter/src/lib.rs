//! A deliberately small JSON boundary for Flutter binding generators.
//! Flutter never needs to understand internal Rust state or trait objects.

pub mod ffi;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use agent_protocol::{EventStreamItem, Message, RunSnapshot, RuntimeCommand, StartRunRequest};
use agent_runtime::{AgentRuntime, RunHandle};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, broadcast};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingError {
    pub code: String,
    pub message: String,
}

impl std::fmt::Display for BindingError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for BindingError {}

impl From<String> for BindingError {
    fn from(message: String) -> Self {
        Self {
            code: "ffi".into(),
            message,
        }
    }
}

impl From<serde_json::Error> for BindingError {
    fn from(error: serde_json::Error) -> Self {
        Self {
            code: "invalid_json".into(),
            message: error.to_string(),
        }
    }
}

struct BoundRun {
    handle: RunHandle,
    events: Mutex<EventCursor>,
}

struct EventCursor {
    receiver: broadcast::Receiver<agent_protocol::EventEnvelope>,
    pending: Option<agent_protocol::EventEnvelope>,
}

pub struct FlutterBinding {
    runtime: AgentRuntime,
    runs: Mutex<HashMap<String, Arc<BoundRun>>>,
    lifecycle: Mutex<()>,
    closed: AtomicBool,
}

impl FlutterBinding {
    /// Initialize the binding with a host-composed runtime. Provider, tools,
    /// context and persistence remain outside this binding crate.
    pub fn initialize(runtime: AgentRuntime) -> Self {
        Self {
            runtime,
            runs: Mutex::new(HashMap::new()),
            lifecycle: Mutex::new(()),
            closed: AtomicBool::new(false),
        }
    }

    pub async fn start(&self, request_json: String) -> Result<String, BindingError> {
        let _lifecycle = self.lifecycle.lock().await;
        self.ensure_open()?;
        let request: StartRunRequest = from_json(&request_json)?;
        self.start_request(request).await
    }

    pub async fn resume(
        &self,
        snapshot_json: String,
        input_json: String,
        metadata_json: String,
    ) -> Result<String, BindingError> {
        let _lifecycle = self.lifecycle.lock().await;
        self.ensure_open()?;
        let snapshot: RunSnapshot = from_json(&snapshot_json)?;
        let input: Option<Message> = from_json(&input_json)?;
        let metadata: BTreeMap<String, serde_json::Value> = from_json(&metadata_json)?;
        let handle = match input {
            Some(input) => self.runtime.resume(snapshot, input, metadata).await,
            None => self.runtime.resume_checkpoint(snapshot, metadata).await,
        }
        .map_err(runtime_error)?;
        self.insert(handle).await
    }

    pub async fn command(&self, run_id: String, command_json: String) -> Result<(), BindingError> {
        let command: RuntimeCommand = from_json(&command_json)?;
        let run = self.bound_run(&run_id).await?;
        run.handle.command(command).map_err(runtime_error)
    }

    /// Await the next event. Binding generators expose this as a Dart stream
    /// by repeatedly awaiting the method; no runtime lock is held across await.
    pub async fn next_event(&self, run_id: String) -> Result<String, BindingError> {
        let run = self.bound_run(&run_id).await?;
        let mut cursor = run.events.lock().await;
        let event = if let Some(event) = cursor.pending.take() {
            event
        } else {
            match cursor.receiver.recv().await {
                Ok(event) => event,
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    let snapshot = run.handle.snapshot().await.map_err(runtime_error)?;
                    while let Ok(envelope) = cursor.receiver.try_recv() {
                        if envelope.sequence > snapshot.sequence {
                            cursor.pending = Some(envelope);
                            break;
                        }
                    }
                    let gap = EventStreamItem::Gap { skipped, snapshot };
                    return to_json(&gap);
                }
                Err(broadcast::error::RecvError::Closed) => {
                    return Err(BindingError {
                        code: "event_stream_closed".into(),
                        message: "event stream closed".into(),
                    });
                }
            }
        };
        to_json(&EventStreamItem::Event { envelope: event })
    }

    pub async fn snapshot(&self, run_id: String) -> Result<String, BindingError> {
        let run = self.bound_run(&run_id).await?;
        let snapshot = run.handle.snapshot().await.map_err(runtime_error)?;
        to_json(&snapshot)
    }

    pub async fn close_run(&self, run_id: String) -> Result<(), BindingError> {
        let run = self
            .runs
            .lock()
            .await
            .remove(&run_id)
            .ok_or_else(|| missing_run(&run_id))?;
        run.handle.cancel();
        wait_for_terminal(&run.handle).await;
        Ok(())
    }

    pub async fn shutdown(&self) {
        let _lifecycle = self.lifecycle.lock().await;
        self.closed.store(true, Ordering::Release);
        let mut runs = self.runs.lock().await;
        for run in runs.values() {
            run.handle.cancel();
        }
        let handles: Vec<_> = runs.values().cloned().collect();
        runs.clear();
        drop(runs);
        for run in handles {
            wait_for_terminal(&run.handle).await;
        }
    }

    fn ensure_open(&self) -> Result<(), BindingError> {
        if self.closed.load(Ordering::Acquire) {
            Err(BindingError {
                code: "binding_closed".into(),
                message: "binding has been shut down".into(),
            })
        } else {
            Ok(())
        }
    }

    async fn start_request(&self, request: StartRunRequest) -> Result<String, BindingError> {
        let handle = self.runtime.start(request).await.map_err(runtime_error)?;
        self.insert(handle).await
    }

    async fn insert(&self, handle: RunHandle) -> Result<String, BindingError> {
        let run_id = handle.id().to_owned();
        let events = handle.subscribe();
        self.runs.lock().await.insert(
            run_id.clone(),
            Arc::new(BoundRun {
                handle,
                events: Mutex::new(EventCursor {
                    receiver: events,
                    pending: None,
                }),
            }),
        );
        Ok(run_id)
    }

    async fn bound_run(&self, run_id: &str) -> Result<Arc<BoundRun>, BindingError> {
        self.runs
            .lock()
            .await
            .get(run_id)
            .cloned()
            .ok_or_else(|| missing_run(run_id))
    }
}

async fn wait_for_terminal(handle: &RunHandle) {
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if handle
                .snapshot()
                .await
                .is_ok_and(|snapshot| snapshot.state.is_terminal())
            {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    })
    .await;
}

fn from_json<T: serde::de::DeserializeOwned>(json: &str) -> Result<T, BindingError> {
    serde_json::from_str(json).map_err(|error| BindingError {
        code: "invalid_json".into(),
        message: error.to_string(),
    })
}

fn to_json<T: Serialize>(value: &T) -> Result<String, BindingError> {
    serde_json::to_string(value).map_err(|error| BindingError {
        code: "serialization".into(),
        message: error.to_string(),
    })
}

fn runtime_error(error: agent_protocol::RuntimeError) -> BindingError {
    BindingError {
        code: error.code.to_string(),
        message: error.message,
    }
}

fn missing_run(run_id: &str) -> BindingError {
    BindingError {
        code: "run_not_found".into(),
        message: format!("run '{run_id}' not found"),
    }
}
