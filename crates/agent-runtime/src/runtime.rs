use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agent_protocol::{
    ApprovalChoice, ApprovalRequest, ContextRequest, ErrorCode, EventEnvelope, FunctionCall,
    Message, ModelRequest, ModelSettings, ModelStreamEvent, RunSnapshot, RunState, RuntimeCommand,
    RuntimeError, RuntimeEvent, StartRunRequest, ToolCall, ToolCatalogContext, ToolDefinition,
    ToolExecutionMode, ToolInvocationContext, ToolOutcome, ToolOutcomeKind, ToolProgress,
    ToolResultRecord, ToolSchedulingHint,
};
use futures::StreamExt;
use tokio::sync::{RwLock, broadcast, mpsc};
use tokio_util::sync::CancellationToken;

use crate::{
    AllowAllPolicy, ContextProvider, EmptyContextProvider, EmptyToolHost, ModelTransport,
    PolicyDecision, ToolHost, ToolPolicy,
};

const EVENT_CAPACITY: usize = 1024;

pub trait IdGenerator: Send + Sync {
    fn next_id(&self, kind: &str) -> String;
}

pub struct ProcessIdGenerator {
    prefix: String,
    counter: AtomicU64,
}

impl Default for ProcessIdGenerator {
    fn default() -> Self {
        let epoch_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        Self {
            prefix: format!("{epoch_nanos:032x}"),
            counter: AtomicU64::new(1),
        }
    }
}

impl IdGenerator for ProcessIdGenerator {
    fn next_id(&self, kind: &str) -> String {
        let value = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{kind}-{}-{value:016x}", self.prefix)
    }
}

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub identity: String,
    pub principles: String,
    pub model: ModelSettings,
    pub model_retries: usize,
    pub tool_timeout: Duration,
    pub tool_execution_mode: ToolExecutionMode,
    pub compaction_threshold: f32,
    pub retain_recent_messages: usize,
}

impl RuntimeConfig {
    pub fn new(model: ModelSettings) -> Self {
        Self {
            identity: "You are a helpful agent.".into(),
            principles: String::new(),
            model,
            model_retries: 2,
            tool_timeout: Duration::from_secs(120),
            tool_execution_mode: ToolExecutionMode::Parallel,
            compaction_threshold: 0.85,
            retain_recent_messages: 12,
        }
    }
}

#[derive(Clone)]
struct RuntimeDependencies {
    model: Arc<dyn ModelTransport>,
    tools: Arc<dyn ToolHost>,
    context: Arc<dyn ContextProvider>,
    policy: Arc<dyn ToolPolicy>,
    ids: Arc<dyn IdGenerator>,
    config: RuntimeConfig,
}

#[derive(Clone)]
pub struct AgentRuntime {
    dependencies: RuntimeDependencies,
}

pub struct AgentRuntimeBuilder {
    model: Option<Arc<dyn ModelTransport>>,
    tools: Arc<dyn ToolHost>,
    context: Arc<dyn ContextProvider>,
    policy: Arc<dyn ToolPolicy>,
    config: Option<RuntimeConfig>,
    ids: Arc<dyn IdGenerator>,
}

impl AgentRuntime {
    pub fn builder() -> AgentRuntimeBuilder {
        AgentRuntimeBuilder {
            model: None,
            tools: Arc::new(EmptyToolHost),
            context: Arc::new(EmptyContextProvider),
            policy: Arc::new(AllowAllPolicy),
            config: None,
            ids: Arc::new(ProcessIdGenerator::default()),
        }
    }

    pub async fn start(&self, request: StartRunRequest) -> Result<RunHandle, RuntimeError> {
        let seed = request.checkpoint.clone();
        if seed
            .as_ref()
            .is_some_and(|snapshot| snapshot.state.is_terminal())
        {
            return Err(runtime_error(
                ErrorCode::Protocol,
                "a terminal checkpoint cannot be resumed",
                false,
            ));
        }
        let run_id = seed
            .as_ref()
            .map(|snapshot| snapshot.run_id.clone())
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| self.dependencies.ids.next_id("run"));
        let session_id = request.session_id.clone().or_else(|| {
            seed.as_ref()
                .and_then(|snapshot| snapshot.session_id.clone())
        });
        let sequence = seed.as_ref().map_or(0, |snapshot| snapshot.sequence);
        let conversation = seed.as_ref().map_or_else(
            || request.history.clone(),
            |snapshot| snapshot.conversation.clone(),
        );
        let model_window = seed.as_ref().map_or_else(
            || conversation.clone(),
            |snapshot| snapshot.model_window.clone(),
        );
        let rolling_summary = seed
            .as_ref()
            .and_then(|snapshot| snapshot.rolling_summary.clone());

        let resumed_state = seed
            .as_ref()
            .map_or(RunState::Created, |snapshot| snapshot.state);
        let mut initial_snapshot = seed.unwrap_or_default();
        initial_snapshot.run_id = run_id.clone();
        initial_snapshot.session_id = session_id.clone();
        initial_snapshot.state = resumed_state;
        initial_snapshot.conversation = conversation.clone();
        initial_snapshot.model_window = model_window.clone();
        initial_snapshot.rolling_summary = rolling_summary.clone();
        initial_snapshot.sequence = sequence;
        initial_snapshot.metadata.extend(request.metadata.clone());

        let iteration = initial_snapshot.iteration;
        let pending_steers = initial_snapshot.steering_queue.clone();
        let snapshot = Arc::new(RwLock::new(initial_snapshot));
        let cancellation = CancellationToken::new();
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (events, _) = broadcast::channel(EVENT_CAPACITY);
        let initial_events = events.subscribe();
        let next_sequence = Arc::new(AtomicU64::new(sequence));

        let worker = Worker {
            dependencies: self.dependencies.clone(),
            run_id: run_id.clone(),
            session_id: session_id.clone(),
            metadata: request.metadata,
            conversation,
            model_window,
            rolling_summary,
            input: Some(request.input),
            command_rx,
            events: events.clone(),
            snapshot: snapshot.clone(),
            cancellation: cancellation.clone(),
            next_sequence: next_sequence.clone(),
            state: resumed_state,
            iteration,
            pending_steers,
        };
        tokio::spawn(worker.run());

        Ok(RunHandle {
            inner: Arc::new(RunHandleInner {
                run_id,
                session_id,
                commands,
                events,
                initial_events: StdMutex::new(Some(initial_events)),
                snapshot,
                cancellation,
            }),
        })
    }

    pub async fn resume(
        &self,
        snapshot: RunSnapshot,
        input: Message,
        metadata: BTreeMap<String, serde_json::Value>,
    ) -> Result<RunHandle, RuntimeError> {
        self.start(StartRunRequest {
            input,
            history: Vec::new(),
            session_id: snapshot.session_id.clone(),
            checkpoint: Some(snapshot),
            metadata,
        })
        .await
    }
}

impl AgentRuntimeBuilder {
    pub fn model<T: ModelTransport + 'static>(mut self, model: T) -> Self {
        self.model = Some(Arc::new(model));
        self
    }

    pub fn model_shared(mut self, model: Arc<dyn ModelTransport>) -> Self {
        self.model = Some(model);
        self
    }

    pub fn tools<T: ToolHost + 'static>(mut self, tools: T) -> Self {
        self.tools = Arc::new(tools);
        self
    }

    pub fn tools_shared(mut self, tools: Arc<dyn ToolHost>) -> Self {
        self.tools = tools;
        self
    }

    pub fn context<T: ContextProvider + 'static>(mut self, context: T) -> Self {
        self.context = Arc::new(context);
        self
    }

    pub fn context_shared(mut self, context: Arc<dyn ContextProvider>) -> Self {
        self.context = context;
        self
    }

    pub fn policy<T: ToolPolicy + 'static>(mut self, policy: T) -> Self {
        self.policy = Arc::new(policy);
        self
    }

    pub fn policy_shared(mut self, policy: Arc<dyn ToolPolicy>) -> Self {
        self.policy = policy;
        self
    }

    pub fn config(mut self, config: RuntimeConfig) -> Self {
        self.config = Some(config);
        self
    }

    pub fn id_generator<T: IdGenerator + 'static>(mut self, ids: T) -> Self {
        self.ids = Arc::new(ids);
        self
    }

    pub fn id_generator_shared(mut self, ids: Arc<dyn IdGenerator>) -> Self {
        self.ids = ids;
        self
    }

    pub fn build(self) -> Result<AgentRuntime, RuntimeError> {
        let model = self.model.ok_or_else(|| {
            runtime_error(
                ErrorCode::Configuration,
                "a ModelTransport is required",
                false,
            )
        })?;
        let config = self.config.ok_or_else(|| {
            runtime_error(
                ErrorCode::Configuration,
                "typed RuntimeConfig is required",
                false,
            )
        })?;
        if config.model.max_iterations == 0 || config.model.max_context_tokens == 0 {
            return Err(runtime_error(
                ErrorCode::Configuration,
                "model token and iteration limits must be greater than zero",
                false,
            ));
        }
        Ok(AgentRuntime {
            dependencies: RuntimeDependencies {
                model,
                tools: self.tools,
                context: self.context,
                policy: self.policy,
                ids: self.ids,
                config,
            },
        })
    }
}

struct RunHandleInner {
    run_id: String,
    session_id: Option<String>,
    commands: mpsc::UnboundedSender<RuntimeCommand>,
    events: broadcast::Sender<EventEnvelope>,
    initial_events: StdMutex<Option<broadcast::Receiver<EventEnvelope>>>,
    snapshot: Arc<RwLock<RunSnapshot>>,
    cancellation: CancellationToken,
}

impl Drop for RunHandleInner {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

#[derive(Clone)]
pub struct RunHandle {
    inner: Arc<RunHandleInner>,
}

impl RunHandle {
    pub fn id(&self) -> &str {
        &self.inner.run_id
    }

    pub fn session_id(&self) -> Option<&str> {
        self.inner.session_id.as_deref()
    }

    pub fn subscribe(&self) -> broadcast::Receiver<EventEnvelope> {
        self.inner
            .initial_events
            .lock()
            .expect("initial event receiver poisoned")
            .take()
            .unwrap_or_else(|| self.inner.events.subscribe())
    }

    pub fn command(&self, command: RuntimeCommand) -> Result<(), RuntimeError> {
        if matches!(command, RuntimeCommand::Cancel) {
            self.inner.cancellation.cancel();
        }
        self.inner
            .commands
            .send(command)
            .map_err(|_| runtime_error(ErrorCode::Protocol, "run command channel is closed", false))
    }

    pub async fn snapshot(&self) -> Result<RunSnapshot, RuntimeError> {
        Ok(self.inner.snapshot.read().await.clone())
    }

    pub fn cancel(&self) {
        self.inner.cancellation.cancel();
    }
}

struct Worker {
    dependencies: RuntimeDependencies,
    run_id: String,
    session_id: Option<String>,
    metadata: BTreeMap<String, serde_json::Value>,
    conversation: Vec<Message>,
    model_window: Vec<Message>,
    rolling_summary: Option<String>,
    input: Option<Message>,
    command_rx: mpsc::UnboundedReceiver<RuntimeCommand>,
    events: broadcast::Sender<EventEnvelope>,
    snapshot: Arc<RwLock<RunSnapshot>>,
    cancellation: CancellationToken,
    next_sequence: Arc<AtomicU64>,
    state: RunState,
    iteration: usize,
    pending_steers: Vec<Message>,
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

enum TurnControl {
    Continue,
    Complete(Box<Message>),
    Cancelled,
}

impl Worker {
    async fn run(mut self) {
        self.transition(RunState::Running).await;
        self.emit(RuntimeEvent::RunStarted).await;
        let pending_tools = self.snapshot.read().await.pending_tools.clone();
        if !pending_tools.is_empty() {
            let catalog = match self
                .dependencies
                .tools
                .catalog(ToolCatalogContext {
                    metadata: self.metadata.clone(),
                })
                .await
            {
                Ok(catalog) => catalog,
                Err(error) => {
                    self.failed(error).await;
                    return;
                }
            };
            if let Err(error) = self.execute_tools(pending_tools, &catalog).await {
                self.failed(error).await;
                return;
            }
        }
        if let Some(input) = self.input.take() {
            self.push_message(input);
        }

        loop {
            if self.cancellation.is_cancelled() {
                self.cancelled("cancelled by host").await;
                return;
            }
            if self.iteration >= self.dependencies.config.model.max_iterations {
                self.failed(runtime_error(
                    ErrorCode::Protocol,
                    "maximum model iterations reached",
                    false,
                ))
                .await;
                return;
            }
            self.inject_steers();
            self.compact_if_needed().await;
            self.emit(RuntimeEvent::TurnStarted {
                index: self.iteration,
            })
            .await;
            match self.model_turn().await {
                Ok(TurnControl::Continue) => self.iteration += 1,
                Ok(TurnControl::Complete(message)) => {
                    self.transition(RunState::Completed).await;
                    self.checkpoint().await;
                    self.emit(RuntimeEvent::RunCompleted {
                        final_message: *message,
                    })
                    .await;
                    return;
                }
                Ok(TurnControl::Cancelled) => {
                    self.cancelled("cancelled by host").await;
                    return;
                }
                Err(error) => {
                    self.failed(error).await;
                    return;
                }
            }
        }
    }

    async fn model_turn(&mut self) -> Result<TurnControl, RuntimeError> {
        let catalog = self
            .dependencies
            .tools
            .catalog(ToolCatalogContext {
                metadata: self.metadata.clone(),
            })
            .await?;
        let dynamic = self
            .dependencies
            .context
            .dynamic_context(ContextRequest {
                run_id: Some(self.run_id.clone()),
                session_id: self.session_id.clone(),
                iteration: self.iteration,
                conversation: self.conversation.clone(),
                metadata: self.metadata.clone(),
            })
            .await?;
        let messages = self.assemble_context(&dynamic.content, &catalog);
        let request = ModelRequest {
            model: self.dependencies.config.model.model_id.clone(),
            max_output_tokens: self.dependencies.config.model.max_output_tokens,
            messages,
            tools: catalog.clone(),
            required_tool: None,
            cache_hint: None,
            metadata: self.metadata.clone(),
        };

        let message_id = self.dependencies.ids.next_id("message");
        let mut attempts = 0;
        let mut emitted = false;
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut partial_tools: HashMap<usize, PartialToolCall> = HashMap::new();
        let turn_cancel = self.cancellation.child_token();

        loop {
            let stream_result = tokio::select! {
                _ = self.cancellation.cancelled() => return Ok(TurnControl::Cancelled),
                result = self.dependencies.model.stream(request.clone(), turn_cancel.clone()) => result,
            };
            let mut stream = match stream_result {
                Ok(stream) => stream,
                Err(error)
                    if error.retryable && attempts < self.dependencies.config.model_retries =>
                {
                    attempts += 1;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let mut retry = false;
            loop {
                tokio::select! {
                    _ = self.cancellation.cancelled() => return Ok(TurnControl::Cancelled),
                    command = self.command_rx.recv() => {
                        match command {
                            Some(RuntimeCommand::Cancel) | None => return Ok(TurnControl::Cancelled),
                            Some(RuntimeCommand::Steer { message }) => {
                                self.pending_steers.push(*message);
                                turn_cancel.cancel();
                                return Ok(TurnControl::Continue);
                            }
                            Some(RuntimeCommand::Pause) => self.pause_until_resumed().await?,
                            Some(_) => {}
                        }
                    }
                    event = stream.next() => match event {
                        Some(Ok(ModelStreamEvent::TextDelta(delta))) => {
                            emitted = true;
                            text.push_str(&delta);
                            self.emit(RuntimeEvent::ModelTextDelta { message_id: message_id.clone(), delta }).await;
                        }
                        Some(Ok(ModelStreamEvent::ThinkingDelta(delta))) => {
                            emitted = true;
                            reasoning.push_str(&delta);
                            self.emit(RuntimeEvent::ModelReasoningDelta { message_id: message_id.clone(), delta }).await;
                        }
                        Some(Ok(ModelStreamEvent::ToolCallDelta { index, id, function_name, arguments_delta })) => {
                            emitted = true;
                            let partial = partial_tools.entry(index).or_default();
                            if let Some(id) = id { partial.id = id; }
                            if let Some(name) = function_name { partial.name.push_str(&name); }
                            if let Some(arguments) = arguments_delta { partial.arguments.push_str(&arguments); }
                        }
                        Some(Ok(ModelStreamEvent::Done | ModelStreamEvent::CompleteWithUsage { .. })) | None => break,
                        Some(Ok(ModelStreamEvent::ReasoningBlob { .. } | ModelStreamEvent::CacheUsage { .. })) => {}
                        Some(Err(error)) if error.retryable && !emitted && attempts < self.dependencies.config.model_retries => {
                            attempts += 1;
                            retry = true;
                            break;
                        }
                        Some(Err(error)) => return Err(error),
                    }
                }
            }
            if retry {
                continue;
            }
            break;
        }

        let mut ordered: Vec<_> = partial_tools.into_iter().collect();
        ordered.sort_by_key(|(index, _)| *index);
        let tool_calls: Vec<ToolCall> = ordered
            .into_iter()
            .map(|(_, partial)| ToolCall {
                id: if partial.id.is_empty() {
                    self.dependencies.ids.next_id("call")
                } else {
                    partial.id
                },
                call_type: "function".into(),
                function: FunctionCall {
                    name: partial.name,
                    arguments: partial.arguments,
                },
            })
            .collect();
        let mut assistant = if tool_calls.is_empty() {
            Message::assistant(&text)
        } else {
            Message::assistant_with_tools(&text, tool_calls.clone())
        };
        if !reasoning.is_empty() {
            assistant =
                assistant.with_reasoning(agent_protocol::ReasoningState::from_text(reasoning));
        }
        self.push_message(assistant.clone());
        self.checkpoint().await;
        self.emit(RuntimeEvent::MessageEnded {
            message_id,
            message: assistant.clone(),
        })
        .await;
        if tool_calls.is_empty() {
            return Ok(TurnControl::Complete(Box::new(assistant)));
        }
        self.execute_tools(tool_calls, &catalog).await?;
        self.checkpoint().await;
        Ok(TurnControl::Continue)
    }

    async fn execute_tools(
        &mut self,
        calls: Vec<ToolCall>,
        catalog: &[ToolDefinition],
    ) -> Result<(), RuntimeError> {
        self.snapshot.write().await.pending_tools = calls.clone();
        self.checkpoint().await;
        let mut decisions = Vec::with_capacity(calls.len());
        let pending_approval = self.snapshot.read().await.pending_approval.clone();
        for call in &calls {
            let capabilities = catalog
                .iter()
                .find(|definition| definition.function.name == call.function.name)
                .map_or(&[][..], |definition| definition.capabilities.as_slice());
            decisions.push(
                if pending_approval
                    .as_ref()
                    .is_some_and(|request| request.tool_call.id == call.id)
                {
                    PolicyDecision::Ask {
                        reason: pending_approval
                            .as_ref()
                            .expect("checked above")
                            .reason
                            .clone(),
                    }
                } else {
                    self.dependencies.policy.evaluate(call, capabilities)
                },
            );
        }
        let can_parallelize = self.dependencies.config.tool_execution_mode
            == ToolExecutionMode::Parallel
            && !decisions
                .iter()
                .any(|decision| matches!(decision, PolicyDecision::Ask { .. }))
            && self.snapshot.read().await.pending_tool_outcomes.is_empty()
            && self.hints_are_parallel_safe(&calls, &decisions).await?;
        if can_parallelize {
            return self.execute_tools_parallel(calls, decisions).await;
        }
        for (call, decision) in calls.into_iter().zip(decisions) {
            if self.cancellation.is_cancelled() {
                return Err(runtime_error(ErrorCode::Cancelled, "run cancelled", false));
            }
            match decision {
                PolicyDecision::Allow => {}
                PolicyDecision::Deny { reason } => {
                    self.record_tool_outcome(
                        call,
                        ToolOutcome {
                            kind: ToolOutcomeKind::Error,
                            content: reason,
                            ..ToolOutcome::default()
                        },
                    )
                    .await;
                    continue;
                }
                PolicyDecision::Ask { reason } => {
                    if !self.await_approval(call.clone(), reason).await? {
                        self.record_tool_outcome(
                            call,
                            ToolOutcome {
                                kind: ToolOutcomeKind::Cancelled,
                                content: "tool execution denied by host".into(),
                                ..ToolOutcome::default()
                            },
                        )
                        .await;
                        continue;
                    }
                }
            }
            let saved_outcome = self
                .snapshot
                .read()
                .await
                .pending_tool_outcomes
                .get(&call.id)
                .cloned();
            let outcome = if let Some(outcome) = saved_outcome {
                outcome
            } else {
                self.emit(RuntimeEvent::ToolStarted { call: call.clone() })
                    .await;
                self.invoke_tool(call.clone()).await
            };
            self.finish_tool_outcome(call, outcome).await?;
        }
        Ok(())
    }

    async fn execute_tools_parallel(
        &mut self,
        calls: Vec<ToolCall>,
        decisions: Vec<PolicyDecision>,
    ) -> Result<(), RuntimeError> {
        let mut invocations = Vec::new();
        for (call, decision) in calls.into_iter().zip(decisions) {
            match decision {
                PolicyDecision::Deny { reason } => {
                    self.record_tool_outcome(
                        call,
                        ToolOutcome {
                            kind: ToolOutcomeKind::Error,
                            content: reason,
                            ..ToolOutcome::default()
                        },
                    )
                    .await
                }
                PolicyDecision::Allow => {
                    self.emit(RuntimeEvent::ToolStarted { call: call.clone() })
                        .await;
                    invocations.push(call);
                }
                PolicyDecision::Ask { .. } => unreachable!("approval batches are sequential"),
            }
        }
        let (progress_tx, mut progress_rx) = mpsc::unbounded_channel();
        let futures = invocations
            .iter()
            .cloned()
            .map(|call| {
                invoke_tool_raw(
                    self.dependencies.tools.clone(),
                    self.tool_context(),
                    call,
                    self.dependencies.config.tool_timeout,
                    self.cancellation.clone(),
                    progress_tx.clone(),
                )
            })
            .collect::<Vec<_>>();
        drop(progress_tx);
        let joined = futures::future::join_all(futures);
        tokio::pin!(joined);
        let outcomes = loop {
            tokio::select! {
                outcomes = &mut joined => break outcomes,
                progress = progress_rx.recv() => if let Some((call_id, progress)) = progress {
                    self.emit_tool_progress(call_id, progress).await;
                },
            }
        };
        while let Ok((call_id, progress)) = progress_rx.try_recv() {
            self.emit_tool_progress(call_id, progress).await;
        }
        {
            let mut snapshot = self.snapshot.write().await;
            for (call, outcome) in invocations.iter().zip(&outcomes) {
                snapshot
                    .pending_tool_outcomes
                    .insert(call.id.clone(), outcome.clone());
            }
        }
        self.checkpoint().await;
        for (call, outcome) in invocations.into_iter().zip(outcomes) {
            self.finish_tool_outcome(call, outcome).await?;
        }
        Ok(())
    }

    async fn finish_tool_outcome(
        &mut self,
        call: ToolCall,
        mut outcome: ToolOutcome,
    ) -> Result<(), RuntimeError> {
        if let Some(request) = outcome.input_request.take() {
            let mut saved = outcome.clone();
            saved.input_request = Some(request.clone());
            self.snapshot
                .write()
                .await
                .pending_tool_outcomes
                .insert(call.id.clone(), saved);
            self.checkpoint().await;
            let answer = self.await_input(request).await?;
            self.snapshot
                .write()
                .await
                .pending_tool_outcomes
                .remove(&call.id);
            outcome
                .metadata
                .insert("input_answer".into(), answer.clone());
            if outcome.content.is_empty() {
                outcome.content = answer.to_string();
            }
        }
        self.record_tool_outcome(call, outcome).await;
        Ok(())
    }

    async fn invoke_tool(&mut self, call: ToolCall) -> ToolOutcome {
        let (progress_tx, mut progress_rx) = mpsc::unbounded_channel();
        let invocation = invoke_tool_raw(
            self.dependencies.tools.clone(),
            self.tool_context(),
            call,
            self.dependencies.config.tool_timeout,
            self.cancellation.clone(),
            progress_tx,
        );
        tokio::pin!(invocation);
        loop {
            tokio::select! {
                outcome = &mut invocation => return outcome,
                progress = progress_rx.recv() => if let Some((call_id, progress)) = progress {
                    self.emit_tool_progress(call_id, progress).await;
                },
            }
        }
    }

    fn tool_context(&self) -> ToolInvocationContext {
        ToolInvocationContext {
            run_id: Some(self.run_id.clone()),
            session_id: self.session_id.clone(),
            metadata: self.metadata.clone(),
        }
    }

    async fn emit_tool_progress(&self, call_id: String, progress: ToolProgress) {
        self.emit(RuntimeEvent::ToolProgress {
            call_id,
            progress: serde_json::to_value(progress).unwrap_or_default(),
        })
        .await;
    }

    async fn hints_are_parallel_safe(
        &self,
        calls: &[ToolCall],
        decisions: &[PolicyDecision],
    ) -> Result<bool, RuntimeError> {
        let mut hints = Vec::new();
        for (call, decision) in calls.iter().zip(decisions) {
            if matches!(decision, PolicyDecision::Allow) {
                hints.push(
                    self.dependencies
                        .tools
                        .scheduling_hint(call, &self.tool_context())
                        .await?,
                );
            }
        }
        Ok(!hints.iter().enumerate().any(|(index, left)| {
            hints[index + 1..]
                .iter()
                .any(|right| scheduling_conflict(left, right))
        }))
    }

    async fn record_tool_outcome(&mut self, call: ToolCall, outcome: ToolOutcome) {
        let is_error = !matches!(outcome.kind, ToolOutcomeKind::Success);
        let result = ToolResultRecord {
            tool_call_id: call.id.clone(),
            tool_name: call.function.name.clone(),
            result: outcome.content.clone(),
            is_error,
            artifacts: outcome.artifacts,
            metadata: outcome.metadata,
        };
        self.push_message(Message::tool(
            call.id.clone(),
            outcome.content,
            Some(call.function.name),
        ));
        self.snapshot
            .write()
            .await
            .pending_tools
            .retain(|pending| pending.id != call.id);
        self.snapshot
            .write()
            .await
            .pending_tool_outcomes
            .remove(&call.id);
        self.checkpoint().await;
        self.emit(RuntimeEvent::ToolEnded {
            call_id: call.id,
            result,
        })
        .await;
    }

    async fn await_approval(
        &mut self,
        call: ToolCall,
        reason: String,
    ) -> Result<bool, RuntimeError> {
        let existing = self.snapshot.read().await.pending_approval.clone();
        let request = existing
            .filter(|request| request.tool_call.id == call.id)
            .unwrap_or_else(|| ApprovalRequest {
                prompt_id: self.dependencies.ids.next_id("approval"),
                tool_call: call,
                reason,
                metadata: BTreeMap::new(),
            });
        let prompt_id = request.prompt_id.clone();
        self.transition(RunState::AwaitingApproval).await;
        self.snapshot.write().await.pending_approval = Some(request.clone());
        self.checkpoint().await;
        self.emit(RuntimeEvent::ApprovalRequired { request }).await;
        loop {
            tokio::select! {
                _ = self.cancellation.cancelled() => return Err(runtime_error(ErrorCode::Cancelled, "run cancelled", false)),
                command = self.command_rx.recv() => match command {
                    Some(RuntimeCommand::ResolveApproval { prompt_id: resolved, choice }) if resolved == prompt_id => {
                        self.snapshot.write().await.pending_approval = None;
                        self.checkpoint().await;
                        self.emit(RuntimeEvent::ApprovalResolved { prompt_id, choice: choice.clone() }).await;
                        self.transition(RunState::Running).await;
                        return Ok(matches!(choice, ApprovalChoice::AllowOnce | ApprovalChoice::AllowRun));
                    }
                    Some(RuntimeCommand::Steer { message }) => self.pending_steers.push(*message),
                    Some(RuntimeCommand::Cancel) | None => return Err(runtime_error(ErrorCode::Cancelled, "run cancelled", false)),
                    Some(_) => {}
                }
            }
        }
    }

    async fn pause_until_resumed(&mut self) -> Result<(), RuntimeError> {
        self.transition(RunState::Paused).await;
        loop {
            tokio::select! {
                _ = self.cancellation.cancelled() => return Err(runtime_error(ErrorCode::Cancelled, "run cancelled", false)),
                command = self.command_rx.recv() => match command {
                    Some(RuntimeCommand::Resume) => {
                        self.transition(RunState::Running).await;
                        return Ok(());
                    }
                    Some(RuntimeCommand::Steer { message }) => self.pending_steers.push(*message),
                    Some(RuntimeCommand::Cancel) | None => return Err(runtime_error(ErrorCode::Cancelled, "run cancelled", false)),
                    Some(_) => {}
                }
            }
        }
    }

    async fn await_input(
        &mut self,
        mut request: agent_protocol::InputRequest,
    ) -> Result<serde_json::Value, RuntimeError> {
        if let Some(existing) = self.snapshot.read().await.pending_input.clone() {
            request = existing;
        }
        if request.prompt_id.is_empty() {
            request.prompt_id = self.dependencies.ids.next_id("input");
        }
        let prompt_id = request.prompt_id.clone();
        self.transition(RunState::AwaitingInput).await;
        self.snapshot.write().await.pending_input = Some(request.clone());
        self.checkpoint().await;
        self.emit(RuntimeEvent::InputRequired { request }).await;
        loop {
            tokio::select! {
                _ = self.cancellation.cancelled() => return Err(runtime_error(ErrorCode::Cancelled, "run cancelled", false)),
                command = self.command_rx.recv() => match command {
                    Some(RuntimeCommand::ResolveInput { prompt_id: resolved, answer }) if resolved == prompt_id => {
                        self.snapshot.write().await.pending_input = None;
                        self.checkpoint().await;
                        self.emit(RuntimeEvent::InputResolved { prompt_id }).await;
                        self.transition(RunState::Running).await;
                        return Ok(answer);
                    }
                    Some(RuntimeCommand::Steer { message }) => self.pending_steers.push(*message),
                    Some(RuntimeCommand::Cancel) | None => return Err(runtime_error(ErrorCode::Cancelled, "run cancelled", false)),
                    Some(_) => {}
                }
            }
        }
    }

    fn assemble_context(&self, dynamic: &str, _catalog: &[ToolDefinition]) -> Vec<Message> {
        let mut messages = vec![Message::system(&self.dependencies.config.identity)];
        if !self.dependencies.config.principles.is_empty() {
            messages.push(Message::system(&self.dependencies.config.principles));
        }
        if let Some(summary) = &self.rolling_summary {
            messages.push(Message::system(&format!(
                "Conversation summary:\n{summary}"
            )));
        }
        if !dynamic.is_empty() {
            messages.push(Message::system(dynamic));
        }
        messages.extend(self.model_window.clone());
        messages
    }

    async fn compact_if_needed(&mut self) {
        let tokens: usize = self.model_window.iter().map(Message::token_count).sum();
        let limit = self.dependencies.config.model.max_context_tokens;
        if tokens < (limit as f32 * self.dependencies.config.compaction_threshold) as usize
            || self.model_window.len() <= self.dependencies.config.retain_recent_messages
        {
            return;
        }
        let split = self.model_window.len() - self.dependencies.config.retain_recent_messages;
        let removed = self.model_window.drain(..split).collect::<Vec<_>>();
        let summary = removed
            .iter()
            .filter_map(|message| message.content.as_deref())
            .collect::<Vec<_>>()
            .join("\n");
        let summary = if summary.len() > 8_000 {
            summary[..8_000].to_string()
        } else {
            summary
        };
        self.rolling_summary = Some(match self.rolling_summary.take() {
            Some(previous) => format!("{previous}\n{summary}"),
            None => summary,
        });
        let after: usize = self.model_window.iter().map(Message::token_count).sum();
        self.emit(RuntimeEvent::ContextCompacted {
            summary: self.rolling_summary.clone().unwrap_or_default(),
            tokens_before: tokens,
            tokens_after: after,
        })
        .await;
        self.checkpoint().await;
    }

    fn push_message(&mut self, message: Message) {
        self.conversation.push(message.clone());
        self.model_window.push(message);
    }

    fn inject_steers(&mut self) {
        for message in std::mem::take(&mut self.pending_steers) {
            self.push_message(message);
        }
    }

    async fn transition(&mut self, next: RunState) {
        if self.state == next {
            return;
        }
        let previous = self.state;
        self.state = next;
        self.snapshot.write().await.state = next;
        self.emit(RuntimeEvent::StateChanged {
            from: previous,
            to: next,
        })
        .await;
    }

    async fn emit(&self, event: RuntimeEvent) {
        let sequence = self.next_sequence.fetch_add(1, Ordering::Relaxed) + 1;
        {
            let mut snapshot = self.snapshot.write().await;
            snapshot.sequence = sequence;
        }
        let _ = self.events.send(EventEnvelope {
            sequence,
            event_id: format!("{}:{sequence}", self.run_id),
            run_id: self.run_id.clone(),
            session_id: self.session_id.clone(),
            event,
        });
    }

    async fn checkpoint(&mut self) {
        let context_tokens = self.model_window.iter().map(Message::token_count).sum();
        let sequence = self.next_sequence.fetch_add(1, Ordering::Relaxed) + 1;
        {
            let mut snapshot = self.snapshot.write().await;
            snapshot.state = self.state;
            snapshot.iteration = self.iteration;
            snapshot.conversation = self.conversation.clone();
            snapshot.model_window = self.model_window.clone();
            snapshot.rolling_summary = self.rolling_summary.clone();
            snapshot.steering_queue = self.pending_steers.clone();
            snapshot.context_tokens = context_tokens;
            snapshot.sequence = sequence;
        }
        let _ = self.events.send(EventEnvelope {
            sequence,
            event_id: format!("{}:{sequence}", self.run_id),
            run_id: self.run_id.clone(),
            session_id: self.session_id.clone(),
            event: RuntimeEvent::CheckpointUpdated,
        });
    }

    async fn cancelled(&mut self, reason: &str) {
        self.transition(RunState::Cancelled).await;
        self.checkpoint().await;
        self.emit(RuntimeEvent::RunCancelled {
            reason: reason.into(),
        })
        .await;
    }

    async fn failed(&mut self, error: RuntimeError) {
        if error.code == ErrorCode::Cancelled {
            self.cancelled(&error.message).await;
            return;
        }
        self.transition(RunState::Failed).await;
        self.checkpoint().await;
        self.emit(RuntimeEvent::RunFailed { error }).await;
    }
}

async fn invoke_tool_raw(
    tools: Arc<dyn ToolHost>,
    context: ToolInvocationContext,
    call: ToolCall,
    timeout: Duration,
    cancellation: CancellationToken,
    progress_tx: mpsc::UnboundedSender<(String, ToolProgress)>,
) -> ToolOutcome {
    let call_id = call.id.clone();
    let progress = Arc::new(move |progress| {
        let _ = progress_tx.send((call_id.clone(), progress));
    });
    let invocation = tools.invoke_with_progress(call, context, progress);
    tokio::select! {
        _ = cancellation.cancelled() => ToolOutcome {
            kind: ToolOutcomeKind::Cancelled,
            content: "tool execution cancelled".into(),
            ..ToolOutcome::default()
        },
        result = tokio::time::timeout(timeout, invocation) => match result {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(error)) => ToolOutcome {
                kind: ToolOutcomeKind::Error,
                content: error.to_string(),
                ..ToolOutcome::default()
            },
            Err(_) => ToolOutcome {
                kind: ToolOutcomeKind::Error,
                content: "tool execution timed out".into(),
                ..ToolOutcome::default()
            },
        }
    }
}

fn scheduling_conflict(left: &ToolSchedulingHint, right: &ToolSchedulingHint) -> bool {
    left.writes
        .iter()
        .any(|key| right.writes.contains(key) || right.reads.contains(key))
        || right.writes.iter().any(|key| left.reads.contains(key))
}

fn runtime_error(code: ErrorCode, message: impl Into<String>, retryable: bool) -> RuntimeError {
    RuntimeError {
        code,
        message: message.into(),
        retryable,
        details: BTreeMap::new(),
    }
}
