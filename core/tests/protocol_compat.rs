use agent_protocol::{FunctionCall, Message, Role, RunState, ToolCall};

#[test]
fn legacy_core_reexports_are_the_same_protocol_types() {
    let call = ToolCall {
        id: "call-1".into(),
        call_type: "function".into(),
        function: FunctionCall {
            name: "weather".into(),
            arguments: r#"{"city":"Hong Kong"}"#.into(),
        },
    };

    let legacy: agent_core::ToolCall = call.clone();
    let protocol: ToolCall = legacy;
    assert_eq!(protocol.function.name, "weather");

    let message: agent_core::Message = Message::user("hello");
    assert_eq!(message.role, Role::User);

    let state: agent_core::RunState = RunState::Running;
    assert!(state.is_alive());
}
