use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use agent_protocol::{
    ApprovalChoice, ErrorCode, FunctionSchema, InputRequest, Message, ModelRequest, ModelSettings,
    ModelStreamEvent, RunState, RuntimeCommand, RuntimeError, RuntimeEvent, StartRunRequest,
    ToolCall, ToolCapability, ToolCatalogContext, ToolDefinition, ToolExecutionMode,
    ToolInvocationContext, ToolOutcome, ToolProgress,
};
use agent_runtime::{
    AgentRuntime, ModelStream, ModelTransport, ModelTransportFactory, ModelTransportSelection,
    PolicyDecision, RuntimeConfig, ToolHost, ToolPolicy,
};
use agent_runtime_testkit::{
    EventCollector, FakeToolHost, InMemoryContextProvider, ScriptedModel, error,
};
use async_trait::async_trait;
use futures::stream;
use tokio_util::sync::CancellationToken;

fn config() -> RuntimeConfig {
    RuntimeConfig::new(ModelSettings {
        model_id: "mock".into(),
        max_context_tokens: 8_192,
        max_output_tokens: Some(1_024),
        max_iterations: 8,
    })
}

fn tool_definition() -> ToolDefinition {
    ToolDefinition {
        tool_type: "function".into(),
        function: FunctionSchema {
            name: "lookup".into(),
            description: "lookup".into(),
            parameters: serde_json::json!({}),
        },
        capabilities: vec![ToolCapability::Read],
    }
}

fn tool_turn() -> Vec<ModelStreamEvent> {
    vec![
        ModelStreamEvent::ToolCallDelta {
            index: 0,
            id: Some("call-1".into()),
            function_name: Some("lookup".into()),
            arguments_delta: Some("{\"id\":1}".into()),
        },
        ModelStreamEvent::Done,
    ]
}

fn request(input: &str) -> StartRunRequest {
    StartRunRequest {
        input: Message::user(input),
        history: Vec::new(),
        checkpoint: None,
        session_id: Some("session-1".into()),
        metadata: BTreeMap::new(),
    }
}

#[tokio::test]
async fn text_only_stream_completes_without_tools() {
    let model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("hel".into()),
        ModelStreamEvent::TextDelta("lo".into()),
        ModelStreamEvent::Done,
    ]]);
    let runtime = AgentRuntime::builder()
        .model(model.clone())
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("hi")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;

    EventCollector::assert_monotonic(&events);
    assert!(events.iter().any(|event| matches!(
        &event.event,
        RuntimeEvent::RunCompleted { final_message }
            if final_message.content.as_deref() == Some("hello")
    )));
    assert!(model.requests()[0].tools.is_empty());
    assert_eq!(run.snapshot().await.unwrap().state, RunState::Completed);
}

#[tokio::test]
async fn tool_call_continues_into_a_second_model_turn() {
    let model = ScriptedModel::new([
        vec![
            ModelStreamEvent::ToolCallDelta {
                index: 0,
                id: Some("call-1".into()),
                function_name: Some("lookup".into()),
                arguments_delta: Some("{\"id\":1}".into()),
            },
            ModelStreamEvent::Done,
        ],
        vec![
            ModelStreamEvent::TextDelta("found".into()),
            ModelStreamEvent::Done,
        ],
    ]);
    let tools = FakeToolHost::new(vec![tool_definition()]).outcome(
        "lookup",
        ToolOutcome {
            content: "record".into(),
            ..ToolOutcome::default()
        },
    );
    let runtime = AgentRuntime::builder()
        .model(model.clone())
        .tools(tools.clone())
        .context(InMemoryContextProvider::new("profile"))
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("find it")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;

    assert_eq!(tools.calls().len(), 1);
    assert_eq!(model.requests().len(), 2);
    assert!(
        events
            .iter()
            .any(|event| matches!(&event.event, RuntimeEvent::ToolEnded { .. }))
    );
    assert!(
        run.snapshot()
            .await
            .unwrap()
            .conversation
            .iter()
            .any(|message| {
                message.role == agent_protocol::Role::Tool
                    && message.content.as_deref() == Some("record")
            })
    );
}

#[derive(Clone)]
struct HangingThenTextModel {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl ModelTransport for HangingThenTextModel {
    async fn stream(
        &self,
        _request: ModelRequest,
        _cancellation: CancellationToken,
    ) -> Result<ModelStream, RuntimeError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            Ok(Box::pin(stream::pending()))
        } else {
            Ok(Box::pin(stream::iter([
                Ok(ModelStreamEvent::TextDelta("steered".into())),
                Ok(ModelStreamEvent::Done),
            ])))
        }
    }
}

#[tokio::test]
async fn cancel_interrupts_an_active_model_stream() {
    let model = HangingThenTextModel {
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let runtime = AgentRuntime::builder()
        .model(model)
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("wait")).await.unwrap();
    let mut receiver = run.subscribe();
    run.command(RuntimeCommand::Cancel).unwrap();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert!(matches!(
        events.last().unwrap().event,
        RuntimeEvent::RunCancelled { .. }
    ));
}

#[tokio::test]
async fn active_turn_snapshot_contains_the_current_user_input() {
    let calls = Arc::new(AtomicUsize::new(0));
    let runtime = AgentRuntime::builder()
        .model(HangingThenTextModel { calls })
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("checkpoint me")).await.unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;

    let snapshot = run.snapshot().await.unwrap();
    assert!(
        snapshot
            .conversation
            .iter()
            .any(|message| message.role == agent_protocol::Role::User
                && message.content.as_deref() == Some("checkpoint me"))
    );
    run.cancel();
}

#[tokio::test]
async fn interrupted_checkpoint_resumes_without_duplicating_the_user_input() {
    let first = AgentRuntime::builder()
        .model(HangingThenTextModel {
            calls: Arc::new(AtomicUsize::new(0)),
        })
        .config(config())
        .build()
        .unwrap()
        .start(request("checkpoint once"))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    let snapshot = first.snapshot().await.unwrap();
    first.cancel();

    let model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("resumed".into()),
        ModelStreamEvent::Done,
    ]]);
    let runtime = AgentRuntime::builder()
        .model(model)
        .config(config())
        .build()
        .unwrap();
    let resumed = runtime
        .resume_checkpoint(snapshot, BTreeMap::new())
        .await
        .unwrap();
    let mut receiver = resumed.subscribe();
    EventCollector::until_terminal(&mut receiver).await;
    let snapshot = resumed.snapshot().await.unwrap();

    assert_eq!(
        snapshot
            .conversation
            .iter()
            .filter(|message| message.content.as_deref() == Some("checkpoint once"))
            .count(),
        1
    );
    assert_eq!(snapshot.iteration, 1);
}

#[tokio::test]
async fn steer_interrupts_the_turn_and_is_injected_next() {
    let calls = Arc::new(AtomicUsize::new(0));
    let model = HangingThenTextModel {
        calls: calls.clone(),
    };
    let runtime = AgentRuntime::builder()
        .model(model)
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("wait")).await.unwrap();
    let mut receiver = run.subscribe();
    run.command(RuntimeCommand::Steer {
        message: Box::new(Message::user("new direction")),
    })
    .unwrap();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert!(matches!(
        events.last().unwrap().event,
        RuntimeEvent::RunCompleted { .. }
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(
        run.snapshot()
            .await
            .unwrap()
            .conversation
            .iter()
            .any(|message| message.content.as_deref() == Some("new direction"))
    );
}

#[tokio::test]
async fn maximum_iterations_is_a_typed_terminal_failure() {
    let model = ScriptedModel::new([tool_turn()]);
    let tools =
        FakeToolHost::new(vec![tool_definition()]).outcome("lookup", ToolOutcome::default());
    let mut limited = config();
    limited.model.max_iterations = 1;
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(tools)
        .config(limited)
        .build()
        .unwrap();
    let run = runtime.start(request("loop")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert!(matches!(
        &events.last().unwrap().event,
        RuntimeEvent::RunFailed { error } if error.code == ErrorCode::Protocol
    ));
}

struct AskPolicy;

impl ToolPolicy for AskPolicy {
    fn evaluate(&self, _call: &ToolCall, _capabilities: &[ToolCapability]) -> PolicyDecision {
        PolicyDecision::Ask {
            reason: "confirm".into(),
        }
    }
}

async fn approval_case(
    choice: ApprovalChoice,
) -> (Vec<agent_protocol::EventEnvelope>, FakeToolHost) {
    let model = ScriptedModel::new([
        tool_turn(),
        vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ],
    ]);
    let tools = FakeToolHost::new(vec![tool_definition()]).outcome(
        "lookup",
        ToolOutcome {
            content: "ok".into(),
            ..ToolOutcome::default()
        },
    );
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(tools.clone())
        .policy(AskPolicy)
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("approve")).await.unwrap();
    let mut receiver = run.subscribe();
    let prompt_id = loop {
        let event = receiver.recv().await.unwrap();
        if let RuntimeEvent::ApprovalRequired { request } = event.event {
            break request.prompt_id;
        }
    };
    run.command(RuntimeCommand::ResolveApproval { prompt_id, choice })
        .unwrap();
    (EventCollector::until_terminal(&mut receiver).await, tools)
}

#[tokio::test]
async fn approval_allow_invokes_tool_and_deny_returns_error_to_model() {
    let (allowed, allowed_tools) = approval_case(ApprovalChoice::AllowOnce).await;
    assert_eq!(allowed_tools.calls().len(), 1);
    assert!(
        allowed
            .iter()
            .any(|event| matches!(event.event, RuntimeEvent::ApprovalResolved { .. }))
    );

    let (denied, denied_tools) = approval_case(ApprovalChoice::Deny).await;
    assert!(denied_tools.calls().is_empty());
    assert!(denied.iter().any(|event| matches!(
        &event.event,
        RuntimeEvent::ToolEnded { result, .. } if result.is_error
    )));
}

#[tokio::test]
async fn allow_run_skips_reapproval_for_the_same_tool() {
    let model = ScriptedModel::new([
        tool_turn(),
        tool_turn(),
        vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ],
    ]);
    let tools = FakeToolHost::new(vec![tool_definition()]).outcome(
        "lookup",
        ToolOutcome {
            content: "ok".into(),
            ..ToolOutcome::default()
        },
    );
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(tools.clone())
        .policy(AskPolicy)
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("approve run")).await.unwrap();
    let mut receiver = run.subscribe();
    let prompt_id = loop {
        if let RuntimeEvent::ApprovalRequired { request } = receiver.recv().await.unwrap().event {
            break request.prompt_id;
        }
    };
    run.command(RuntimeCommand::ResolveApproval {
        prompt_id,
        choice: ApprovalChoice::AllowRun,
    })
    .unwrap();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert_eq!(tools.calls().len(), 2);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event.event, RuntimeEvent::ApprovalRequired { .. }))
            .count(),
        0
    );
    let approved = run.snapshot().await.unwrap().approved_tools;
    assert_eq!(approved.len(), 1);
    assert_eq!(approved[0].name, "lookup");
}

#[tokio::test]
async fn incremental_tool_name_and_arguments_are_assembled_in_order() {
    let model = ScriptedModel::new([
        vec![
            ModelStreamEvent::ToolCallDelta {
                index: 0,
                id: Some("incremental".into()),
                function_name: Some("look".into()),
                arguments_delta: Some("{\"id\":".into()),
            },
            ModelStreamEvent::ToolCallDelta {
                index: 0,
                id: None,
                function_name: Some("up".into()),
                arguments_delta: Some("42}".into()),
            },
            ModelStreamEvent::Done,
        ],
        vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ],
    ]);
    let tools =
        FakeToolHost::new(vec![tool_definition()]).outcome("lookup", ToolOutcome::default());
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(tools.clone())
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("incremental")).await.unwrap();
    let mut receiver = run.subscribe();
    EventCollector::until_terminal(&mut receiver).await;
    let call = &tools.calls()[0];
    assert_eq!(call.function.name, "lookup");
    assert_eq!(call.function.arguments, "{\"id\":42}");
}

#[tokio::test]
async fn clarification_input_resolves_into_structured_tool_metadata() {
    let model = ScriptedModel::new([
        tool_turn(),
        vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ],
    ]);
    let tools = FakeToolHost::new(vec![tool_definition()]).outcome(
        "lookup",
        ToolOutcome {
            input_request: Some(InputRequest {
                prompt_id: "question-1".into(),
                prompt: "Which?".into(),
                schema: None,
            }),
            ..ToolOutcome::default()
        },
    );
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(tools)
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("ask")).await.unwrap();
    let mut receiver = run.subscribe();
    loop {
        let event = receiver.recv().await.unwrap();
        if matches!(event.event, RuntimeEvent::InputRequired { .. }) {
            break;
        }
    }
    run.command(RuntimeCommand::ResolveInput {
        prompt_id: "question-1".into(),
        answer: serde_json::json!("A"),
    })
    .unwrap();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert!(events.iter().any(|event| matches!(
        &event.event,
        RuntimeEvent::ToolEnded { result, .. }
            if result.metadata.get("input_answer") == Some(&serde_json::json!("A"))
    )));
}

#[tokio::test]
async fn retry_is_transport_neutral_and_does_not_duplicate_deltas() {
    let model = ScriptedModel::with_results([
        Err(error(ErrorCode::ModelTransport, "temporary", true)),
        Ok(vec![
            ModelStreamEvent::TextDelta("once".into()),
            ModelStreamEvent::Done,
        ]),
    ]);
    let runtime = AgentRuntime::builder()
        .model(model.clone())
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("retry")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;
    let deltas = events
        .iter()
        .filter(|event| matches!(event.event, RuntimeEvent::ModelTextDelta { .. }))
        .count();
    assert_eq!(deltas, 1);
    assert_eq!(model.requests().len(), 2);
}

#[tokio::test]
async fn resume_keeps_transcript_and_sequence_continuous() {
    let first_model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("first".into()),
        ModelStreamEvent::Done,
    ]]);
    let first_runtime = AgentRuntime::builder()
        .model(first_model)
        .config(config())
        .build()
        .unwrap();
    let first = first_runtime.start(request("one")).await.unwrap();
    let mut receiver = first.subscribe();
    EventCollector::until_terminal(&mut receiver).await;
    let snapshot = first.snapshot().await.unwrap();
    let mut resumable = snapshot.clone();
    resumable.state = RunState::Running;

    let second_model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("second".into()),
        ModelStreamEvent::Done,
    ]]);
    let second_runtime = AgentRuntime::builder()
        .model(second_model.clone())
        .config(config())
        .build()
        .unwrap();
    let resumed = second_runtime
        .resume(resumable, Message::user("two"), BTreeMap::new())
        .await
        .unwrap();
    let mut receiver = resumed.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;

    assert_eq!(resumed.id(), snapshot.run_id);
    assert!(events.first().unwrap().sequence > snapshot.sequence);
    assert!(
        second_model.requests()[0]
            .messages
            .iter()
            .any(|message| message.content.as_deref() == Some("first"))
    );

    let error = second_runtime
        .resume(snapshot, Message::user("invalid"), BTreeMap::new())
        .await
        .err()
        .expect("terminal snapshots must not resume");
    assert_eq!(error.code, ErrorCode::Protocol);
}

#[tokio::test]
async fn paused_snapshot_waits_for_resume_before_calling_the_model() {
    let model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("resumed".into()),
        ModelStreamEvent::Done,
    ]]);
    let snapshot = agent_protocol::RunSnapshot {
        run_id: "paused-run".into(),
        state: RunState::Paused,
        model_settings: Some(config().model),
        ..agent_protocol::RunSnapshot::default()
    };
    let runtime = AgentRuntime::builder()
        .model(model.clone())
        .config(config())
        .build()
        .unwrap();
    let run = runtime
        .resume(snapshot, Message::user("continue"), BTreeMap::new())
        .await
        .unwrap();
    let mut receiver = run.subscribe();
    tokio::task::yield_now().await;
    assert!(model.requests().is_empty());
    assert_eq!(run.snapshot().await.unwrap().state, RunState::Paused);
    run.command(RuntimeCommand::Resume).unwrap();
    EventCollector::until_terminal(&mut receiver).await;
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn dropping_the_last_handle_cancels_the_worker() {
    let model = HangingThenTextModel {
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let runtime = AgentRuntime::builder()
        .model(model)
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("drop")).await.unwrap();
    let mut receiver = run.subscribe();
    drop(run);
    let event = tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            let event = receiver.recv().await.unwrap();
            if matches!(event.event, RuntimeEvent::RunCancelled { .. }) {
                return event;
            }
        }
    })
    .await
    .expect("worker did not terminate after last handle drop");
    assert!(matches!(event.event, RuntimeEvent::RunCancelled { .. }));
}

#[derive(Clone)]
struct ConcurrencyToolHost {
    active: Arc<AtomicUsize>,
    maximum: Arc<AtomicUsize>,
}

#[async_trait]
impl ToolHost for ConcurrencyToolHost {
    async fn catalog(
        &self,
        _context: ToolCatalogContext,
    ) -> Result<Vec<ToolDefinition>, RuntimeError> {
        Ok(["first", "second"]
            .into_iter()
            .map(|name| ToolDefinition {
                tool_type: "function".into(),
                function: FunctionSchema {
                    name: name.into(),
                    description: name.into(),
                    parameters: serde_json::json!({}),
                },
                capabilities: vec![ToolCapability::Read],
            })
            .collect())
    }

    async fn invoke(
        &self,
        call: ToolCall,
        context: ToolInvocationContext,
    ) -> Result<ToolOutcome, RuntimeError> {
        self.invoke_with_progress(call, context, Arc::new(|_| {}))
            .await
    }

    async fn invoke_with_progress(
        &self,
        call: ToolCall,
        _context: ToolInvocationContext,
        progress: Arc<dyn Fn(ToolProgress) + Send + Sync>,
    ) -> Result<ToolOutcome, RuntimeError> {
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.maximum.fetch_max(active, Ordering::SeqCst);
        progress(ToolProgress {
            content: Some(format!("{} started", call.function.name)),
            ..ToolProgress::default()
        });
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(ToolOutcome {
            content: call.function.name,
            ..ToolOutcome::default()
        })
    }
}

#[derive(Clone)]
struct ConflictingToolHost {
    inner: ConcurrencyToolHost,
}

#[async_trait]
impl ToolHost for ConflictingToolHost {
    async fn catalog(
        &self,
        context: ToolCatalogContext,
    ) -> Result<Vec<ToolDefinition>, RuntimeError> {
        self.inner.catalog(context).await
    }

    async fn invoke(
        &self,
        call: ToolCall,
        context: ToolInvocationContext,
    ) -> Result<ToolOutcome, RuntimeError> {
        self.inner.invoke(call, context).await
    }

    async fn invoke_with_progress(
        &self,
        call: ToolCall,
        context: ToolInvocationContext,
        progress: Arc<dyn Fn(ToolProgress) + Send + Sync>,
    ) -> Result<ToolOutcome, RuntimeError> {
        self.inner
            .invoke_with_progress(call, context, progress)
            .await
    }

    async fn scheduling_hint(
        &self,
        call: &ToolCall,
        _context: &ToolInvocationContext,
    ) -> Result<agent_protocol::ToolSchedulingHint, RuntimeError> {
        Ok(if call.function.name == "first" {
            agent_protocol::ToolSchedulingHint {
                reads: vec![],
                writes: vec!["resource".into()],
            }
        } else {
            agent_protocol::ToolSchedulingHint {
                reads: vec!["resource".into()],
                writes: vec![],
            }
        })
    }
}

fn two_tool_turn() -> Vec<ModelStreamEvent> {
    vec![
        ModelStreamEvent::ToolCallDelta {
            index: 0,
            id: Some("call-a".into()),
            function_name: Some("first".into()),
            arguments_delta: Some("{}".into()),
        },
        ModelStreamEvent::ToolCallDelta {
            index: 1,
            id: Some("call-b".into()),
            function_name: Some("second".into()),
            arguments_delta: Some("{}".into()),
        },
        ModelStreamEvent::Done,
    ]
}

async fn execution_mode_case(
    mode: ToolExecutionMode,
) -> (usize, Vec<agent_protocol::EventEnvelope>) {
    let model = ScriptedModel::new([
        two_tool_turn(),
        vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ],
    ]);
    let maximum = Arc::new(AtomicUsize::new(0));
    let tools = ConcurrencyToolHost {
        active: Arc::new(AtomicUsize::new(0)),
        maximum: maximum.clone(),
    };
    let mut runtime_config = config();
    runtime_config.tool_execution_mode = mode;
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(tools)
        .config(runtime_config)
        .build()
        .unwrap();
    let run = runtime.start(request("use both")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;
    (maximum.load(Ordering::SeqCst), events)
}

#[tokio::test]
async fn tool_execution_mode_controls_concurrency_and_emits_progress() {
    let (parallelism, parallel_events) = execution_mode_case(ToolExecutionMode::Parallel).await;
    assert_eq!(parallelism, 2);
    assert_eq!(
        parallel_events
            .iter()
            .filter(|event| matches!(event.event, RuntimeEvent::ToolProgress { .. }))
            .count(),
        2
    );

    let (parallelism, _) = execution_mode_case(ToolExecutionMode::Sequential).await;
    assert_eq!(parallelism, 1);
}

#[tokio::test]
async fn opaque_scheduling_conflicts_force_order_even_in_parallel_mode() {
    let model = ScriptedModel::new([
        two_tool_turn(),
        vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ],
    ]);
    let maximum = Arc::new(AtomicUsize::new(0));
    let tools = ConflictingToolHost {
        inner: ConcurrencyToolHost {
            active: Arc::new(AtomicUsize::new(0)),
            maximum: maximum.clone(),
        },
    };
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(tools)
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("conflict")).await.unwrap();
    let mut receiver = run.subscribe();
    EventCollector::until_terminal(&mut receiver).await;
    assert_eq!(maximum.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn resume_rehydrates_pending_approval_before_tool_execution() {
    let first_tools = FakeToolHost::new(vec![tool_definition()]).outcome(
        "lookup",
        ToolOutcome {
            content: "ok".into(),
            ..ToolOutcome::default()
        },
    );
    let first_runtime = AgentRuntime::builder()
        .model(ScriptedModel::new([tool_turn()]))
        .tools(first_tools.clone())
        .policy(AskPolicy)
        .config(config())
        .build()
        .unwrap();
    let first = first_runtime.start(request("approve")).await.unwrap();
    let mut receiver = first.subscribe();
    loop {
        if matches!(
            receiver.recv().await.unwrap().event,
            RuntimeEvent::ApprovalRequired { .. }
        ) {
            break;
        }
    }
    let snapshot = first.snapshot().await.unwrap();
    first.cancel();
    assert!(first_tools.calls().is_empty());

    let resumed_tools = FakeToolHost::new(vec![tool_definition()]).outcome(
        "lookup",
        ToolOutcome {
            content: "ok".into(),
            ..ToolOutcome::default()
        },
    );
    let resumed_runtime = AgentRuntime::builder()
        .model(ScriptedModel::new([vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ]]))
        .tools(resumed_tools.clone())
        .policy(AskPolicy)
        .config(config())
        .build()
        .unwrap();
    let resumed = resumed_runtime
        .resume(snapshot, Message::user("continue"), BTreeMap::new())
        .await
        .unwrap();
    let mut receiver = resumed.subscribe();
    let prompt_id = loop {
        if let RuntimeEvent::ApprovalRequired { request } = receiver.recv().await.unwrap().event {
            break request.prompt_id;
        }
    };
    resumed
        .command(RuntimeCommand::ResolveApproval {
            prompt_id,
            choice: ApprovalChoice::AllowOnce,
        })
        .unwrap();
    EventCollector::until_terminal(&mut receiver).await;
    assert_eq!(resumed_tools.calls().len(), 1);
}

#[tokio::test]
async fn resume_pending_input_does_not_repeat_completed_tool_side_effects() {
    let first_tools = FakeToolHost::new(vec![tool_definition()]).outcome(
        "lookup",
        ToolOutcome {
            input_request: Some(InputRequest {
                prompt_id: "question-resume".into(),
                prompt: "Which?".into(),
                schema: None,
            }),
            ..ToolOutcome::default()
        },
    );
    let first_runtime = AgentRuntime::builder()
        .model(ScriptedModel::new([tool_turn()]))
        .tools(first_tools.clone())
        .config(config())
        .build()
        .unwrap();
    let first = first_runtime.start(request("ask")).await.unwrap();
    let mut receiver = first.subscribe();
    loop {
        if matches!(
            receiver.recv().await.unwrap().event,
            RuntimeEvent::InputRequired { .. }
        ) {
            break;
        }
    }
    let snapshot = first.snapshot().await.unwrap();
    first.cancel();
    assert_eq!(first_tools.calls().len(), 1);

    let resumed_tools = FakeToolHost::new(vec![tool_definition()]);
    let resumed_runtime = AgentRuntime::builder()
        .model(ScriptedModel::new([vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ]]))
        .tools(resumed_tools.clone())
        .config(config())
        .build()
        .unwrap();
    let resumed = resumed_runtime
        .resume(snapshot, Message::user("continue"), BTreeMap::new())
        .await
        .unwrap();
    let mut receiver = resumed.subscribe();
    loop {
        let event = receiver.recv().await.unwrap();
        if matches!(event.event, RuntimeEvent::InputRequired { .. }) {
            break;
        }
    }
    resumed
        .command(RuntimeCommand::ResolveInput {
            prompt_id: "question-resume".into(),
            answer: serde_json::json!("A"),
        })
        .unwrap();
    EventCollector::until_terminal(&mut receiver).await;
    assert!(resumed_tools.calls().is_empty());
}

#[tokio::test]
async fn parallel_completed_outcomes_resume_without_repeating_any_side_effect() {
    let model = ScriptedModel::new([two_tool_turn()]);
    let catalog = ["first", "second"]
        .into_iter()
        .map(|name| ToolDefinition {
            tool_type: "function".into(),
            function: FunctionSchema {
                name: name.into(),
                description: name.into(),
                parameters: serde_json::json!({}),
            },
            capabilities: vec![ToolCapability::Read],
        })
        .collect();
    let tools = FakeToolHost::new(catalog)
        .outcome(
            "first",
            ToolOutcome {
                input_request: Some(InputRequest {
                    prompt_id: "parallel-question".into(),
                    prompt: "Which?".into(),
                    schema: None,
                }),
                ..ToolOutcome::default()
            },
        )
        .outcome(
            "second",
            ToolOutcome {
                content: "side effect complete".into(),
                ..ToolOutcome::default()
            },
        );
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(tools.clone())
        .config(config())
        .build()
        .unwrap();
    let first = runtime.start(request("parallel resume")).await.unwrap();
    let mut receiver = first.subscribe();
    loop {
        if matches!(
            receiver.recv().await.unwrap().event,
            RuntimeEvent::InputRequired { .. }
        ) {
            break;
        }
    }
    let snapshot = first.snapshot().await.unwrap();
    assert_eq!(tools.calls().len(), 2);
    assert_eq!(snapshot.pending_tool_outcomes.len(), 2);
    first.cancel();

    let resumed_tools = FakeToolHost::new(vec![]);
    let resumed_runtime = AgentRuntime::builder()
        .model(ScriptedModel::new([vec![
            ModelStreamEvent::TextDelta("done".into()),
            ModelStreamEvent::Done,
        ]]))
        .tools(resumed_tools.clone())
        .config(config())
        .build()
        .unwrap();
    let resumed = resumed_runtime
        .resume(snapshot, Message::user("continue"), BTreeMap::new())
        .await
        .unwrap();
    let mut receiver = resumed.subscribe();
    loop {
        if matches!(
            receiver.recv().await.unwrap().event,
            RuntimeEvent::InputRequired { .. }
        ) {
            break;
        }
    }
    resumed
        .command(RuntimeCommand::ResolveInput {
            prompt_id: "parallel-question".into(),
            answer: serde_json::json!("A"),
        })
        .unwrap();
    EventCollector::until_terminal(&mut receiver).await;
    assert!(resumed_tools.calls().is_empty());
}

struct TestModelFactory {
    replacement: ScriptedModel,
}

impl ModelTransportFactory for TestModelFactory {
    fn create(&self, model: &str) -> Result<ModelTransportSelection, RuntimeError> {
        assert_eq!(model, "replacement");
        Ok(ModelTransportSelection {
            transport: Arc::new(self.replacement.clone()),
            settings: ModelSettings {
                model_id: model.into(),
                max_context_tokens: 8_192,
                max_output_tokens: Some(512),
                max_iterations: 8,
            },
        })
    }
}

#[tokio::test]
async fn model_switch_uses_injected_factory_and_restarts_the_turn() {
    let calls = Arc::new(AtomicUsize::new(0));
    let original = HangingThenTextModel { calls };
    let replacement = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("replacement answer".into()),
        ModelStreamEvent::Done,
    ]]);
    let runtime = AgentRuntime::builder()
        .model(original)
        .model_factory(TestModelFactory {
            replacement: replacement.clone(),
        })
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("switch")).await.unwrap();
    let mut receiver = run.subscribe();
    run.command(RuntimeCommand::SwitchModel {
        model: "replacement".into(),
    })
    .unwrap();
    let events = EventCollector::until_terminal(&mut receiver).await;

    assert!(events.iter().any(|event| matches!(
        &event.event,
        RuntimeEvent::ModelChanged { model } if model == "replacement"
    )));
    assert_eq!(replacement.requests().len(), 1);
}

#[tokio::test]
async fn resume_restores_the_checkpointed_model_through_the_factory() {
    let replacement = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("restored".into()),
        ModelStreamEvent::Done,
    ]]);
    let mut snapshot = agent_protocol::RunSnapshot {
        run_id: "restored-run".into(),
        state: RunState::Running,
        model_settings: Some(ModelSettings {
            model_id: "replacement".into(),
            max_context_tokens: 8_192,
            max_output_tokens: Some(512),
            max_iterations: 8,
        }),
        ..agent_protocol::RunSnapshot::default()
    };
    snapshot.conversation.push(Message::user("before restart"));
    snapshot.model_window = snapshot.conversation.clone();
    let runtime = AgentRuntime::builder()
        .model(ScriptedModel::new(std::iter::empty()))
        .model_factory(TestModelFactory {
            replacement: replacement.clone(),
        })
        .config(config())
        .build()
        .unwrap();
    let run = runtime
        .resume(snapshot, Message::user("continue"), BTreeMap::new())
        .await
        .unwrap();
    let mut receiver = run.subscribe();
    EventCollector::until_terminal(&mut receiver).await;
    assert_eq!(replacement.requests().len(), 1);
    assert_eq!(
        run.snapshot()
            .await
            .unwrap()
            .model_settings
            .unwrap()
            .model_id,
        "replacement"
    );
}

#[tokio::test]
async fn compaction_preserves_full_transcript_and_emits_cache_hints() {
    let history = (0..8)
        .map(|index| Message::user(&format!("history-{index}-{}", "x".repeat(80))))
        .collect::<Vec<_>>();
    let model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("compacted".into()),
        ModelStreamEvent::Done,
    ]]);
    let mut runtime_config = config();
    runtime_config.model.max_context_tokens = 100;
    runtime_config.model.max_output_tokens = Some(20);
    runtime_config.compaction_threshold = 0.5;
    runtime_config.retain_recent_messages = 2;
    let runtime = AgentRuntime::builder()
        .model(model.clone())
        .config(runtime_config)
        .build()
        .unwrap();
    let mut start = request("new");
    start.history = history.clone();
    let run = runtime.start(start).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;
    let snapshot = run.snapshot().await.unwrap();

    assert!(
        events
            .iter()
            .any(|event| matches!(event.event, RuntimeEvent::ContextCompacted { .. }))
    );
    assert!(
        snapshot
            .rolling_summary
            .as_ref()
            .is_some_and(|summary| summary.len() <= 8_000)
    );
    for message in history {
        assert!(snapshot.conversation.contains(&message));
    }
    let hint = model.requests()[0].cache_hint.clone().unwrap();
    assert!(hint.stable_prefix_tokens > 0);
}

#[tokio::test]
async fn compaction_handles_multibyte_content_and_bounds_rolling_summary() {
    let history = (0..80)
        .map(|index| Message::user(&format!("history-{index}-{}", "界".repeat(200))))
        .collect::<Vec<_>>();
    let model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("done".into()),
        ModelStreamEvent::Done,
    ]]);
    let mut runtime_config = config();
    runtime_config.model.max_context_tokens = 200;
    runtime_config.model.max_output_tokens = Some(20);
    runtime_config.compaction_threshold = 0.5;
    runtime_config.retain_recent_messages = 2;
    let runtime = AgentRuntime::builder()
        .model(model)
        .config(runtime_config)
        .build()
        .unwrap();
    let mut start = request("new");
    start.history = history;

    let run = runtime.start(start).await.unwrap();
    let mut receiver = run.subscribe();
    EventCollector::until_terminal(&mut receiver).await;
    let snapshot = run.snapshot().await.unwrap();

    assert!(
        snapshot.rolling_summary.as_ref().is_some_and(
            |summary| summary.len() <= 8_000 && summary.is_char_boundary(summary.len())
        )
    );
}

#[tokio::test]
async fn opaque_reasoning_and_cache_usage_survive_stream_and_snapshot() {
    let model = ScriptedModel::new([vec![
        ModelStreamEvent::ThinkingDelta("visible".into()),
        ModelStreamEvent::ReasoningBlob {
            encrypted_content: Some("encrypted".into()),
            signature: Some("signature".into()),
            summary: Some("summary".into()),
        },
        ModelStreamEvent::CompleteWithUsage {
            prompt_cache_hit_tokens: Some(10),
            prompt_cache_miss_tokens: Some(2),
        },
    ]]);
    let runtime = AgentRuntime::builder()
        .model(model)
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("reason")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;
    let snapshot = run.snapshot().await.unwrap();
    let reasoning = snapshot
        .conversation
        .last()
        .and_then(|message| message.reasoning.as_ref())
        .unwrap();
    assert_eq!(reasoning.encrypted_content.as_deref(), Some("encrypted"));
    assert!(events.iter().any(|event| matches!(
        &event.event,
        RuntimeEvent::ModelCacheUsage { usage }
            if usage.hit_tokens == 10 && usage.miss_tokens == 2
    )));
}

#[tokio::test]
async fn dynamic_context_is_injected_and_final_request_respects_token_budget() {
    let dynamic = "profile ".repeat(300);
    let context = InMemoryContextProvider::new(dynamic.clone());
    let model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("bounded".into()),
        ModelStreamEvent::Done,
    ]]);
    let mut runtime_config = config();
    runtime_config.model.max_context_tokens = 96;
    runtime_config.model.max_output_tokens = Some(16);
    runtime_config.retain_recent_messages = 1;
    let runtime = AgentRuntime::builder()
        .model(model.clone())
        .context(context.clone())
        .config(runtime_config)
        .build()
        .unwrap();
    let run = runtime.start(request(&"input ".repeat(200))).await.unwrap();
    let mut receiver = run.subscribe();
    EventCollector::until_terminal(&mut receiver).await;
    let sent = &model.requests()[0];
    assert!(context.requests().len() == 1);
    assert!(sent.messages.iter().any(|message| {
        message.role == agent_protocol::Role::System
            && message
                .content
                .as_deref()
                .is_some_and(|content| content.starts_with("profile"))
    }));
    assert!(
        sent.messages
            .iter()
            .map(Message::token_count)
            .sum::<usize>()
            <= 80,
        "request exceeded input budget"
    );
    assert!(
        context.requests()[0].conversation[0]
            .content
            .as_deref()
            .unwrap()
            .starts_with("input")
    );
}

#[tokio::test]
async fn oversized_tool_catalog_fails_before_calling_the_model() {
    let tools = FakeToolHost::new(vec![ToolDefinition {
        tool_type: "function".into(),
        function: FunctionSchema {
            name: "oversized".into(),
            description: "schema ".repeat(1_000),
            parameters: serde_json::json!({"description": "parameter ".repeat(1_000)}),
        },
        capabilities: vec![ToolCapability::Read],
    }]);
    let model = ScriptedModel::new([vec![ModelStreamEvent::Done]]);
    let mut runtime_config = config();
    runtime_config.model.max_context_tokens = 128;
    runtime_config.model.max_output_tokens = Some(16);
    let runtime = AgentRuntime::builder()
        .model(model.clone())
        .tools(tools)
        .config(runtime_config)
        .build()
        .unwrap();

    let run = runtime.start(request("hello")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;

    assert!(model.requests().is_empty());
    assert!(events.iter().any(|event| matches!(
        &event.event,
        RuntimeEvent::RunFailed { error } if error.code == ErrorCode::Context
    )));
}

#[test]
fn runtime_config_rejects_invalid_thresholds_and_timeouts() {
    let model = ScriptedModel::new([]);
    let mut runtime_config = config();
    runtime_config.compaction_threshold = f32::NAN;
    let error = AgentRuntime::builder()
        .model(model.clone())
        .config(runtime_config)
        .build()
        .err()
        .expect("invalid threshold must fail");
    assert_eq!(error.code, ErrorCode::Configuration);

    let mut runtime_config = config();
    runtime_config.tool_timeout = Duration::ZERO;
    let error = AgentRuntime::builder()
        .model(model)
        .config(runtime_config)
        .build()
        .err()
        .expect("zero timeout must fail");
    assert_eq!(error.code, ErrorCode::Configuration);
}

#[derive(Clone)]
struct InterruptedThenTextModel {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl ModelTransport for InterruptedThenTextModel {
    async fn stream(
        &self,
        _request: ModelRequest,
        _cancellation: CancellationToken,
    ) -> Result<ModelStream, RuntimeError> {
        let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
        if first {
            Ok(Box::pin(stream::iter([Err(error(
                ErrorCode::ModelTransport,
                "interrupted before content",
                true,
            ))])))
        } else {
            Ok(Box::pin(stream::iter([
                Ok(ModelStreamEvent::TextDelta("retry success".into())),
                Ok(ModelStreamEvent::Done),
            ])))
        }
    }
}

#[tokio::test]
async fn interrupted_stream_retries_only_before_any_visible_content() {
    let calls = Arc::new(AtomicUsize::new(0));
    let runtime = AgentRuntime::builder()
        .model(InterruptedThenTextModel {
            calls: calls.clone(),
        })
        .config(config())
        .build()
        .unwrap();
    let run = runtime.start(request("retry stream")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event.event, RuntimeEvent::ModelTextDelta { .. }))
            .count(),
        1
    );
}

#[tokio::test]
async fn model_idle_timeout_retries_then_returns_a_typed_failure() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut runtime_config = config();
    runtime_config.model_idle_timeout = Duration::from_millis(1);
    runtime_config.model_retries = 1;
    let runtime = AgentRuntime::builder()
        .model(HangingThenTextModel {
            calls: calls.clone(),
        })
        .config(runtime_config)
        .build()
        .unwrap();
    let run = runtime.start(request("timeout")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(matches!(
        &events.last().unwrap().event,
        RuntimeEvent::RunCompleted { final_message }
            if final_message.content.as_deref() == Some("steered")
    ));

    let mut failing_config = config();
    failing_config.model_idle_timeout = Duration::from_millis(1);
    failing_config.model_retries = 0;
    let runtime = AgentRuntime::builder()
        .model(HangingThenTextModel {
            calls: Arc::new(AtomicUsize::new(0)),
        })
        .config(failing_config)
        .build()
        .unwrap();
    let run = runtime.start(request("timeout fail")).await.unwrap();
    let mut receiver = run.subscribe();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert!(matches!(
        &events.last().unwrap().event,
        RuntimeEvent::RunFailed { error }
            if error.code == ErrorCode::ModelTransport && error.retryable
    ));
}

#[derive(Clone)]
struct HangingToolHost;

#[async_trait]
impl ToolHost for HangingToolHost {
    async fn catalog(
        &self,
        _context: ToolCatalogContext,
    ) -> Result<Vec<ToolDefinition>, RuntimeError> {
        Ok(vec![tool_definition()])
    }

    async fn invoke(
        &self,
        _call: ToolCall,
        _context: ToolInvocationContext,
    ) -> Result<ToolOutcome, RuntimeError> {
        futures::future::pending().await
    }
}

async fn start_hanging_tool(
    timeout: Duration,
) -> (
    agent_runtime::RunHandle,
    tokio::sync::broadcast::Receiver<agent_protocol::EventEnvelope>,
) {
    let model = ScriptedModel::new([
        tool_turn(),
        vec![
            ModelStreamEvent::TextDelta("after tool".into()),
            ModelStreamEvent::Done,
        ],
    ]);
    let mut runtime_config = config();
    runtime_config.tool_timeout = timeout;
    let runtime = AgentRuntime::builder()
        .model(model)
        .tools(HangingToolHost)
        .config(runtime_config)
        .build()
        .unwrap();
    let run = runtime.start(request("hang")).await.unwrap();
    let receiver = run.subscribe();
    (run, receiver)
}

#[tokio::test]
async fn cancel_during_tool_terminates_without_waiting_for_timeout() {
    let (run, mut receiver) = start_hanging_tool(Duration::from_secs(60)).await;
    loop {
        if matches!(
            receiver.recv().await.unwrap().event,
            RuntimeEvent::ToolStarted { .. }
        ) {
            break;
        }
    }
    run.command(RuntimeCommand::Cancel).unwrap();
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert!(matches!(
        events.last().unwrap().event,
        RuntimeEvent::RunCancelled { .. }
    ));
}

#[tokio::test]
async fn tool_timeout_is_returned_to_the_model_as_a_typed_error_result() {
    let (_run, mut receiver) = start_hanging_tool(Duration::from_millis(1)).await;
    let events = EventCollector::until_terminal(&mut receiver).await;
    assert!(events.iter().any(|event| matches!(
        &event.event,
        RuntimeEvent::ToolEnded { result, .. }
            if result.is_error && result.result.contains("timed out")
    )));
}
