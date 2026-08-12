use std::collections::BTreeMap;

use agent_flutter_binding::FlutterBinding;
use agent_protocol::{
    Message, ModelSettings, ModelStreamEvent, RunSnapshot, RuntimeEvent, StartRunRequest,
};
use agent_runtime::{AgentRuntime, RuntimeConfig};
use agent_runtime_testkit::ScriptedModel;
use std::ffi::{CStr, CString};

#[tokio::test]
async fn json_binding_exposes_start_events_snapshot_and_shutdown() {
    let runtime = AgentRuntime::builder()
        .model(ScriptedModel::new([vec![
            ModelStreamEvent::TextDelta("hello".into()),
            ModelStreamEvent::Done,
        ]]))
        .config(RuntimeConfig::new(ModelSettings {
            model_id: "mock".into(),
            max_context_tokens: 8_192,
            max_output_tokens: Some(512),
            max_iterations: 4,
        }))
        .build()
        .unwrap();
    let binding = FlutterBinding::initialize(runtime);
    let request = StartRunRequest {
        input: Message::user("hi"),
        history: Vec::new(),
        checkpoint: None,
        session_id: Some("session-1".into()),
        metadata: BTreeMap::new(),
    };
    let run_id = binding
        .start(serde_json::to_string(&request).unwrap())
        .await
        .unwrap();

    loop {
        let json = binding.next_event(run_id.clone()).await.unwrap();
        let item: agent_protocol::EventStreamItem = serde_json::from_str(&json).unwrap();
        if matches!(item, agent_protocol::EventStreamItem::Event { envelope } if matches!(envelope.event, RuntimeEvent::RunCompleted { .. }))
        {
            break;
        }
    }
    let snapshot: RunSnapshot =
        serde_json::from_str(&binding.snapshot(run_id).await.unwrap()).unwrap();
    assert_eq!(snapshot.session_id.as_deref(), Some("session-1"));
    assert!(snapshot.state.is_terminal());
    binding.shutdown().await;
    let error = binding
        .start(serde_json::to_string(&request).unwrap())
        .await
        .expect_err("shutdown must close the binding");
    assert_eq!(error.code, "binding_closed");
}

#[tokio::test]
async fn slow_consumer_receives_a_typed_gap_with_recovery_snapshot() {
    let deltas = (0..16)
        .map(|_| ModelStreamEvent::TextDelta("x".into()))
        .chain(std::iter::once(ModelStreamEvent::Done))
        .collect::<Vec<_>>();
    let mut runtime_config = RuntimeConfig::new(ModelSettings {
        model_id: "mock".into(),
        max_context_tokens: 8_192,
        max_output_tokens: Some(512),
        max_iterations: 4,
    });
    runtime_config.event_capacity = 4;
    let runtime = AgentRuntime::builder()
        .model(ScriptedModel::new([deltas]))
        .config(runtime_config)
        .build()
        .unwrap();
    let binding = FlutterBinding::initialize(runtime);
    let request = StartRunRequest {
        input: Message::user("hi"),
        history: Vec::new(),
        checkpoint: None,
        session_id: None,
        metadata: BTreeMap::new(),
    };
    let run_id = binding
        .start(serde_json::to_string(&request).unwrap())
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    let value: serde_json::Value =
        serde_json::from_str(&binding.next_event(run_id.clone()).await.unwrap()).unwrap();
    assert_eq!(value["stream"], "gap");
    assert_eq!(value["snapshot"]["run_id"], run_id);
    let watermark = value["snapshot"]["sequence"].as_u64().unwrap();
    let state: agent_protocol::RunState =
        serde_json::from_value(value["snapshot"]["state"].clone()).unwrap();
    if !state.is_terminal() {
        let next: agent_protocol::EventStreamItem =
            serde_json::from_str(&binding.next_event(run_id.clone()).await.unwrap()).unwrap();
        if let agent_protocol::EventStreamItem::Event { envelope } = next {
            assert!(envelope.sequence > watermark);
        }
    }
    binding.shutdown().await;
}

#[test]
fn c_abi_initializes_and_shuts_down_an_opaque_binding() {
    let config = CString::new(
        serde_json::json!({
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "model": {
                "model_id": "mock",
                "max_context_tokens": 8192,
                "max_output_tokens": 512,
                "max_iterations": 4
            }
        })
        .to_string(),
    )
    .unwrap();
    let response = unsafe { agent_flutter_binding::ffi::agent_flutter_initialize(config.as_ptr()) };
    let value: serde_json::Value = unsafe { CStr::from_ptr(response) }
        .to_str()
        .map(serde_json::from_str)
        .unwrap()
        .unwrap();
    unsafe { agent_flutter_binding::ffi::agent_flutter_string_free(response) };
    assert_eq!(value["ok"], true);
    let handle = value["value"]["handle"].as_u64().unwrap();
    let shutdown = agent_flutter_binding::ffi::agent_flutter_shutdown(handle);
    unsafe { agent_flutter_binding::ffi::agent_flutter_string_free(shutdown) };
}

#[test]
fn c_abi_preserves_typed_binding_errors() {
    let run_id = CString::new("missing-run").unwrap();
    let response =
        unsafe { agent_flutter_binding::ffi::agent_flutter_next_event(u64::MAX, run_id.as_ptr()) };
    let value: serde_json::Value = unsafe { CStr::from_ptr(response) }
        .to_str()
        .map(serde_json::from_str)
        .unwrap()
        .unwrap();
    unsafe { agent_flutter_binding::ffi::agent_flutter_string_free(response) };
    assert_eq!(value["ok"], false);
    assert_eq!(value["error"]["code"], "binding_not_found");
}
