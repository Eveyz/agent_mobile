use std::collections::BTreeMap;

use agent_protocol::{
    ErrorCode, FunctionSchema, Message, ModelSettings, ModelStreamEvent, RunState, RuntimeEvent,
    StartRunRequest, ToolCapability, ToolDefinition, ToolOutcome,
};
use agent_runtime::{AgentRuntime, RuntimeConfig};
use agent_runtime_testkit::{
    EventCollector, FakeToolHost, InMemoryContextProvider, ScriptedModel, error,
};

fn config() -> RuntimeConfig {
    RuntimeConfig::new(ModelSettings {
        model_id: "mock".into(),
        max_context_tokens: 8_192,
        max_output_tokens: Some(1_024),
        max_iterations: 8,
    })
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
    let definition = ToolDefinition {
        tool_type: "function".into(),
        function: FunctionSchema {
            name: "lookup".into(),
            description: "lookup".into(),
            parameters: serde_json::json!({}),
        },
        capabilities: vec![ToolCapability::Read],
    };
    let tools = FakeToolHost::new(vec![definition]).outcome(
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
