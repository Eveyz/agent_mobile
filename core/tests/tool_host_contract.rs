use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use agent_core::{
    Brain, CancellationToken, Config, EmptyToolHost, FunctionSchema, ModelRequest, ModelSettings,
    ModelStream, ModelTransport, ModelTransportFactory, ModelTransportSelection, RunCommand,
    RunEvent, RunManager, StreamEvent, ToolCall, ToolCapability, ToolDefinition, ToolHost,
    ToolInvocationContext, ToolOutcome, ToolOutcomeKind,
};
use agent_protocol::{RuntimeError, ToolCatalogContext};
use async_trait::async_trait;

struct ToolCallingTransport {
    attempts: AtomicUsize,
    saw_catalog: std::sync::atomic::AtomicBool,
}

struct TextOnlyTransport;

#[async_trait]
impl ModelTransport for TextOnlyTransport {
    async fn stream(
        &self,
        request: ModelRequest,
        _cancellation: CancellationToken,
    ) -> Result<ModelStream, RuntimeError> {
        assert!(request.tools.is_empty());
        Ok(Box::pin(futures::stream::iter([
            Ok(StreamEvent::TextDelta("done".into())),
            Ok(StreamEvent::Done),
        ])))
    }
}

#[async_trait]
impl ModelTransport for ToolCallingTransport {
    async fn stream(
        &self,
        request: ModelRequest,
        _cancellation: CancellationToken,
    ) -> Result<ModelStream, RuntimeError> {
        let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            self.saw_catalog.store(
                request
                    .tools
                    .iter()
                    .any(|tool| tool.function.name == "lookup"),
                Ordering::SeqCst,
            );
            return Ok(Box::pin(futures::stream::iter([
                Ok(StreamEvent::ToolCallDelta {
                    index: 0,
                    id: Some("call-1".into()),
                    function_name: Some("lookup".into()),
                    arguments_delta: Some(r#"{"key":"answer"}"#.into()),
                }),
                Ok(StreamEvent::Done),
            ])));
        }

        let tool_result = request
            .messages
            .iter()
            .rev()
            .find(|message| message.tool_call_id.as_deref() == Some("call-1"))
            .and_then(|message| message.content.as_deref());
        assert_eq!(tool_result, Some("42"));
        Ok(Box::pin(futures::stream::iter([
            Ok(StreamEvent::TextDelta("done".into())),
            Ok(StreamEvent::Done),
        ])))
    }
}

struct SingleTransportFactory(Arc<dyn ModelTransport>);

impl ModelTransportFactory for SingleTransportFactory {
    fn create(&self, _model: &str) -> Result<ModelTransportSelection, RuntimeError> {
        Ok(ModelTransportSelection {
            transport: self.0.clone(),
            settings: ModelSettings {
                model_id: "scripted".into(),
                max_context_tokens: 16_384,
                max_output_tokens: Some(1024),
                max_iterations: 8,
            },
        })
    }
}

#[derive(Default)]
struct FakeToolHost {
    catalogs: AtomicUsize,
    invocations: AtomicUsize,
}

#[async_trait]
impl ToolHost for FakeToolHost {
    async fn catalog(
        &self,
        _context: ToolCatalogContext,
    ) -> Result<Vec<ToolDefinition>, RuntimeError> {
        self.catalogs.fetch_add(1, Ordering::SeqCst);
        Ok(vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionSchema {
                name: "lookup".into(),
                description: "Look up a value".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "key": { "type": "string" } },
                    "required": ["key"]
                }),
            },
            capabilities: vec![ToolCapability::Read],
        }])
    }

    async fn invoke(
        &self,
        call: ToolCall,
        context: ToolInvocationContext,
    ) -> Result<ToolOutcome, RuntimeError> {
        self.invocations.fetch_add(1, Ordering::SeqCst);
        assert_eq!(call.function.name, "lookup");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&call.function.arguments).unwrap(),
            serde_json::json!({"key": "answer"})
        );
        assert!(context.run_id.is_some());
        Ok(ToolOutcome {
            kind: ToolOutcomeKind::Success,
            content: "42".into(),
            artifacts: vec![],
            metadata: Default::default(),
        })
    }
}

fn runtime_config() -> Config {
    let mut config: Config = toml::from_str(
        r#"
default_model = "test/default"

[memory]
mode = "stateless"

[permissions]
mode = "yolo"

[providers.test]
name = "test"
base_url = "http://127.0.0.1:1"
api_key = "unused"

[providers.test.models]
default = { model_id = "unused" }
"#,
    )
    .unwrap();
    config.rebuild_models();
    config
}

async fn completed_text(manager: &RunManager) -> String {
    let run_id = manager
        .create_run("hello", None, vec![])
        .await
        .unwrap()
        .run_id;
    let mut events = manager.subscribe(&run_id).await.unwrap();
    manager.command(&run_id, RunCommand::Start).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            match events.recv().await.unwrap().event {
                RunEvent::RunCompleted { final_text } => break final_text,
                RunEvent::RunFailed { error } => panic!("scripted runtime failed: {error}"),
                RunEvent::RunCancelled { reason } => panic!("scripted runtime cancelled: {reason}"),
                _ => {}
            }
        }
    })
    .await
    .expect("scripted runtime should complete")
}

#[tokio::test]
async fn run_catalogs_and_invokes_only_the_injected_tool_host() {
    let transport = Arc::new(ToolCallingTransport {
        attempts: AtomicUsize::new(0),
        saw_catalog: false.into(),
    });
    let host = Arc::new(FakeToolHost::default());
    let manager = RunManager::new(Brain::from_config(runtime_config()).unwrap())
        .with_model_transport_factory(Arc::new(SingleTransportFactory(transport.clone())))
        .with_tool_host(host.clone());

    assert_eq!(completed_text(&manager).await, "done");
    assert!(transport.saw_catalog.load(Ordering::SeqCst));
    assert_eq!(transport.attempts.load(Ordering::SeqCst), 2);
    assert_eq!(host.catalogs.load(Ordering::SeqCst), 1);
    assert_eq!(host.invocations.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn run_completes_with_an_explicit_zero_tool_host() {
    let transport = Arc::new(TextOnlyTransport);
    let manager = RunManager::new(Brain::from_config(runtime_config()).unwrap())
        .with_model_transport_factory(Arc::new(SingleTransportFactory(transport)))
        .with_tool_host(Arc::new(EmptyToolHost));

    assert_eq!(completed_text(&manager).await, "done");
}
