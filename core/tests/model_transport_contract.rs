use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use agent_core::{
    Brain, CancellationToken, Config, ModelRequest, ModelSettings, ModelStream, ModelTransport,
    ModelTransportFactory, ModelTransportSelection, RunCommand, RunEvent, RunManager, StreamEvent,
};
use async_trait::async_trait;
use futures::StreamExt;

struct ScriptedTransport;

#[async_trait]
impl ModelTransport for ScriptedTransport {
    async fn stream(
        &self,
        _request: ModelRequest,
        _cancellation: CancellationToken,
    ) -> Result<ModelStream, agent_protocol::RuntimeError> {
        Ok(Box::pin(futures::stream::iter([
            Ok(StreamEvent::TextDelta("hello".into())),
            Ok(StreamEvent::Done),
        ])))
    }
}

struct ScriptedFactory {
    transport: Arc<dyn ModelTransport>,
    creates: AtomicUsize,
}

impl ModelTransportFactory for ScriptedFactory {
    fn create(
        &self,
        _model: &str,
    ) -> Result<ModelTransportSelection, agent_protocol::RuntimeError> {
        self.creates.fetch_add(1, Ordering::SeqCst);
        Ok(ModelTransportSelection {
            transport: self.transport.clone(),
            settings: ModelSettings {
                model_id: "scripted".into(),
                max_context_tokens: 16_384,
                max_output_tokens: Some(1024),
                max_iterations: 8,
            },
        })
    }
}

struct RetryOnceTransport {
    attempts: AtomicUsize,
}

struct NonRetryableTransport {
    attempts: AtomicUsize,
    error_in_stream: bool,
}

#[async_trait]
impl ModelTransport for NonRetryableTransport {
    async fn stream(
        &self,
        _request: ModelRequest,
        _cancellation: CancellationToken,
    ) -> Result<ModelStream, agent_protocol::RuntimeError> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        let error = agent_protocol::RuntimeError {
            code: agent_protocol::ErrorCode::Configuration,
            message: "bad scripted configuration".into(),
            retryable: false,
            details: Default::default(),
        };
        if self.error_in_stream {
            Ok(Box::pin(futures::stream::iter([Err(error)])))
        } else {
            Err(error)
        }
    }
}

#[async_trait]
impl ModelTransport for RetryOnceTransport {
    async fn stream(
        &self,
        _request: ModelRequest,
        _cancellation: CancellationToken,
    ) -> Result<ModelStream, agent_protocol::RuntimeError> {
        if self.attempts.fetch_add(1, Ordering::SeqCst) == 0 {
            return Ok(Box::pin(futures::stream::iter([Err(
                agent_protocol::RuntimeError {
                    code: agent_protocol::ErrorCode::ModelTransport,
                    message: "scripted interruption".into(),
                    retryable: true,
                    details: Default::default(),
                },
            )])));
        }
        Ok(Box::pin(futures::stream::iter([
            Ok(StreamEvent::TextDelta("recovered".into())),
            Ok(StreamEvent::Done),
        ])))
    }
}

fn runtime_config() -> Config {
    let mut config: Config = toml::from_str(
        r#"
default_model = "test/default"

[memory]
mode = "stateless"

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

#[tokio::test]
async fn model_transport_streams_protocol_events() {
    let request = ModelRequest {
        model: "scripted".into(),
        max_output_tokens: None,
        messages: vec![],
        tools: vec![],
        required_tool: None,
        cache_hint: None,
        metadata: Default::default(),
    };
    let mut stream = ScriptedTransport
        .stream(request, CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        StreamEvent::TextDelta("hello".into())
    );
}

#[tokio::test]
async fn model_transport_observes_pre_cancelled_requests() {
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let result = agent_core::LegacyOpenAITransport::new(agent_core::client::OpenAIClient::new(
        agent_core::model_transport::provider_config(
            runtime_config().get_model("test/default").unwrap().clone(),
        ),
    ))
    .stream(
        ModelRequest {
            model: "unused".into(),
            max_output_tokens: None,
            messages: vec![],
            tools: vec![],
            required_tool: None,
            cache_hint: None,
            metadata: Default::default(),
        },
        cancellation,
    )
    .await;
    let error = match result {
        Ok(_) => panic!("pre-cancelled model request unexpectedly started"),
        Err(error) => error,
    };

    assert_eq!(error.code, agent_protocol::ErrorCode::Cancelled);
}

#[tokio::test]
async fn run_streaming_and_retry_use_the_injected_transport_factory() {
    let transport = Arc::new(RetryOnceTransport {
        attempts: AtomicUsize::new(0),
    });
    let factory = Arc::new(ScriptedFactory {
        transport: transport.clone(),
        creates: AtomicUsize::new(0),
    });
    let manager = RunManager::new(Brain::from_config(runtime_config()).unwrap())
        .with_model_transport_factory(factory.clone());
    let run_id = manager
        .create_run("hello", None, vec![])
        .await
        .unwrap()
        .run_id;
    let mut events = manager.subscribe(&run_id).await.unwrap();
    manager.command(&run_id, RunCommand::Start).await.unwrap();

    let final_text = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let event = events.recv().await.unwrap().event;
            match event {
                RunEvent::RunCompleted { final_text } => break final_text,
                RunEvent::RunFailed { error } => panic!("scripted runtime failed: {error}"),
                RunEvent::RunCancelled { reason } => {
                    panic!("scripted runtime cancelled: {reason}")
                }
                _ => {}
            }
        }
    })
    .await
    .expect("scripted runtime should complete");

    assert_eq!(final_text, "recovered");
    assert_eq!(factory.creates.load(Ordering::SeqCst), 1);
    assert_eq!(transport.attempts.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn run_does_not_retry_non_retryable_transport_errors() {
    let transport = Arc::new(NonRetryableTransport {
        attempts: AtomicUsize::new(0),
        error_in_stream: false,
    });
    let factory = Arc::new(ScriptedFactory {
        transport: transport.clone(),
        creates: AtomicUsize::new(0),
    });
    let manager = RunManager::new(Brain::from_config(runtime_config()).unwrap())
        .with_model_transport_factory(factory);
    let run_id = manager
        .create_run("hello", None, vec![])
        .await
        .unwrap()
        .run_id;
    let mut events = manager.subscribe(&run_id).await.unwrap();
    manager.command(&run_id, RunCommand::Start).await.unwrap();

    let error = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let RunEvent::RunFailed { error } = events.recv().await.unwrap().event {
                break error;
            }
        }
    })
    .await
    .expect("non-retryable failure should terminate promptly");

    assert!(error.contains("bad scripted configuration"));
    assert_eq!(transport.attempts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn run_does_not_retry_non_retryable_stream_items() {
    let transport = Arc::new(NonRetryableTransport {
        attempts: AtomicUsize::new(0),
        error_in_stream: true,
    });
    let factory = Arc::new(ScriptedFactory {
        transport: transport.clone(),
        creates: AtomicUsize::new(0),
    });
    let manager = RunManager::new(Brain::from_config(runtime_config()).unwrap())
        .with_model_transport_factory(factory);
    let run_id = manager
        .create_run("hello", None, vec![])
        .await
        .unwrap()
        .run_id;
    let mut events = manager.subscribe(&run_id).await.unwrap();
    manager.command(&run_id, RunCommand::Start).await.unwrap();

    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if matches!(
                events.recv().await.unwrap().event,
                RunEvent::RunFailed { .. }
            ) {
                break;
            }
        }
    })
    .await
    .expect("non-retryable stream item should terminate promptly");

    assert_eq!(transport.attempts.load(Ordering::SeqCst), 1);
}
