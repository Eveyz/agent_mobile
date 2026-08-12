use agent_protocol::{
    FunctionCall, Message, ModelStreamEvent, ToolCall, ToolDefinition, ToolExecutionMode,
    ToolResultRecord,
};

fn assert_serializable<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}

#[test]
fn public_protocol_types_are_serializable() {
    assert_serializable::<Message>();
    assert_serializable::<ToolCall>();
    assert_serializable::<ToolDefinition>();
    assert_serializable::<ToolResultRecord>();
    assert_serializable::<ModelStreamEvent>();
    assert_serializable::<ToolExecutionMode>();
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
