use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use agent_protocol::{
    ApprovalChoice, ErrorCode, FunctionSchema, InputRequest, Message, ModelRequest, ModelSettings,
    ModelStreamEvent, RunState, RuntimeCommand, RuntimeError, RuntimeEvent, StartRunRequest,
    ToolCall, ToolCapability, ToolCatalogContext, ToolDefinition, ToolExecutionMode,
    ToolInvocationContext, ToolOutcome, ToolProgress,
};
use agent_runtime::{
    AgentRuntime, ModelStream, ModelTransport, PolicyDecision, RuntimeConfig, ToolHost, ToolPolicy,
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
