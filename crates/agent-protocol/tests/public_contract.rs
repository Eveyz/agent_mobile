use agent_protocol::{
    ApprovalChoice, ArtifactRef, ErrorCode, EventDurability, EventEnvelope, EventStreamItem,
    FunctionCall, ImageAttachment, Message, ModelCacheHint, ModelCacheStrategy, ModelRequest,
    ModelSettings, ModelStreamEvent, ReasoningState, RunSnapshot, RunState, RuntimeCommand,
    RuntimeError, RuntimeEvent, ToolCall, ToolDefinition, ToolExecutionMode, ToolResultRecord,
};

fn assert_serializable<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}

#[test]
fn public_protocol_types_are_serializable() {
    assert_serializable::<Message>();
    assert_serializable::<ToolCall>();
    assert_serializable::<ToolDefinition>();
    assert_serializable::<ToolResultRecord>();
    assert_serializable::<ModelStreamEvent>();
    assert_serializable::<ModelCacheHint>();
    assert_serializable::<ModelCacheStrategy>();
    assert_serializable::<ModelRequest>();
    assert_serializable::<ModelSettings>();
    assert_serializable::<ToolExecutionMode>();
    assert_serializable::<RuntimeCommand>();
    assert_serializable::<RuntimeEvent>();
    assert_serializable::<EventEnvelope>();
    assert_serializable::<RunState>();
    assert_serializable::<RuntimeError>();
    assert_serializable::<ArtifactRef>();
    assert_serializable::<RunSnapshot>();
    assert_serializable::<EventStreamItem>();
}

#[test]
fn snapshot_round_trip_preserves_reasoning_and_opaque_images() {
    let message = Message::assistant("result")
        .with_reasoning(ReasoningState {
            text: Some("thinking".into()),
            encrypted_content: Some("opaque".into()),
            signature: Some("signature".into()),
            summary: Some("summary".into()),
        })
        .with_images(vec![ImageAttachment {
            url: "https://objects.example/image.png".into(),
            mime_type: "image/png".into(),
            sha256: Some("hash".into()),
        }]);
    let snapshot = RunSnapshot {
        conversation: vec![message.clone()],
        model_window: vec![message],
        ..RunSnapshot::default()
    };

    let encoded = serde_json::to_vec(&snapshot).unwrap();
    assert!(!String::from_utf8_lossy(&encoded).contains("/Users/"));
    let decoded: RunSnapshot = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, snapshot);
}

#[test]
fn model_request_contains_only_transport_inputs() {
    let request = ModelRequest {
        model: "mock-model".into(),
        max_output_tokens: Some(1024),
        messages: vec![Message::user("hello")],
        tools: vec![],
        required_tool: None,
        cache_hint: None,
        metadata: Default::default(),
    };

    let value = serde_json::to_value(request).unwrap();
    assert_eq!(value["model"], "mock-model");
    assert_eq!(value["max_output_tokens"], 1024);
    assert!(value.get("api_key").is_none());
    assert!(value.get("base_url").is_none());
}

#[test]
fn artifact_locator_is_opaque_and_carries_integrity_metadata() {
    let artifact = ArtifactRef {
        locator: "supabase://artifacts/object-42".into(),
        mime_type: Some("application/json".into()),
        size_bytes: Some(128),
        sha256: Some("abc123".into()),
        metadata: Default::default(),
    };

    let value = serde_json::to_value(artifact).unwrap();
    assert_eq!(value["locator"], "supabase://artifacts/object-42");
    assert!(value.get("path").is_none());
}

#[test]
fn runtime_errors_use_stable_typed_codes() {
    let error = RuntimeError {
        code: ErrorCode::ModelTransport,
        message: "stream interrupted".into(),
        retryable: true,
        details: Default::default(),
    };

    let value = serde_json::to_value(error).unwrap();
    assert_eq!(value["code"], "model_transport");
    assert_eq!(value["retryable"], true);
}

#[test]
fn events_classify_transient_and_durable_output() {
    let delta = RuntimeEvent::ModelTextDelta {
        message_id: "message-1".into(),
        delta: "hel".into(),
    };
    let completed = RuntimeEvent::RunCompleted {
        final_message: Message::assistant("hello"),
    };

    assert_eq!(delta.durability(), EventDurability::Transient);
    assert_eq!(completed.durability(), EventDurability::Durable);
}

#[test]
fn commands_cover_runtime_control_without_product_concepts() {
    let commands = [
        RuntimeCommand::Steer {
            message: Box::new(Message::user("change course")),
        },
        RuntimeCommand::Cancel,
        RuntimeCommand::ResolveApproval {
            prompt_id: "approval-1".into(),
            choice: ApprovalChoice::AllowOnce,
        },
        RuntimeCommand::ResolveInput {
            prompt_id: "input-1".into(),
            answer: serde_json::json!({"choice": "yes"}),
        },
    ];

    for command in commands {
        let json = serde_json::to_value(command).unwrap();
        assert!(json.get("type").is_some());
    }
}

#[test]
fn message_and_tool_call_keep_the_wire_contract() {
    let message = Message::assistant_with_tools(
        "checking",
        vec![ToolCall {
            id: "call-1".into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "weather".into(),
                arguments: r#"{"city":"Hong Kong"}"#.into(),
            },
        }],
    );

    let value = serde_json::to_value(message).unwrap();
    assert_eq!(value["role"], "assistant");
    assert_eq!(value["tool_calls"][0]["type"], "function");
    assert_eq!(value["tool_calls"][0]["function"]["name"], "weather");
}
