use std::collections::BTreeMap;

use agent_protocol::{Message, ModelSettings, ModelStreamEvent, RuntimeEvent, StartRunRequest};
use agent_runtime::{AgentRuntime, RuntimeConfig};
use agent_runtime_testkit::{EventCollector, ScriptedModel};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = ScriptedModel::new([vec![
        ModelStreamEvent::TextDelta("Hello from the offline runtime.".into()),
        ModelStreamEvent::Done,
    ]]);
    let runtime = AgentRuntime::builder()
        .model(model)
        .config(RuntimeConfig::new(ModelSettings {
            model_id: "scripted".into(),
            max_context_tokens: 8_192,
            max_output_tokens: Some(1_024),
            max_iterations: 4,
        }))
        .build()?;
    let run = runtime
        .start(StartRunRequest {
            input: Message::user("Say hello"),
            history: Vec::new(),
            checkpoint: None,
            session_id: None,
            metadata: BTreeMap::new(),
        })
        .await?;
    let mut events = run.subscribe();
    for event in EventCollector::until_terminal(&mut events).await {
        if let RuntimeEvent::ModelTextDelta { delta, .. } = event.event {
            print!("{delta}");
        }
    }
    println!();
    Ok(())
}
