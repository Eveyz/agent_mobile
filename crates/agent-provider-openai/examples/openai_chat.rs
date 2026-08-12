use std::collections::BTreeMap;

use agent_protocol::{Message, ModelSettings, RuntimeEvent, StartRunRequest};
use agent_provider_openai::{
    ApiMode, OpenAIClient, OpenAIClientConfig, OpenAIEnvironment, OpenAITransport,
};
use agent_runtime::{AgentRuntime, RuntimeConfig};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let environment = OpenAIEnvironment::from_env()?;
    let model_id = environment.model_id.clone();
    let transport = OpenAIClient::new(OpenAIClientConfig {
        api_mode: ApiMode::infer(&environment.base_url, &model_id),
        base_url: environment.base_url,
        api_key: environment.api_key,
        model_id: model_id.clone(),
        temperature: None,
        max_tokens: Some(1_024),
        request_timeout_secs: 60,
        reasoning_effort: None,
        thinking_enabled: false,
        supports_images: false,
    });
    let runtime = AgentRuntime::builder()
        .model(OpenAITransport::new(transport))
        .config(RuntimeConfig::new(ModelSettings {
            model_id,
            max_context_tokens: 128_000,
            max_output_tokens: Some(1_024),
            max_iterations: 8,
        }))
        .build()?;
    let run = runtime
        .start(StartRunRequest {
            input: Message::user("Reply with one short greeting."),
            history: Vec::new(),
            checkpoint: None,
            session_id: None,
            metadata: BTreeMap::new(),
        })
        .await?;
    let mut events = run.subscribe();
    while let Ok(event) = events.recv().await {
        match event.event {
            RuntimeEvent::ModelTextDelta { delta, .. } => print!("{delta}"),
            RuntimeEvent::RunCompleted { .. }
            | RuntimeEvent::RunCancelled { .. }
            | RuntimeEvent::RunFailed { .. } => break,
            _ => {}
        }
    }
    println!();
    Ok(())
}
