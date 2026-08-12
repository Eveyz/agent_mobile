//! Context assembly through the injected provider seam.

use serde_json::Value;

use crate::context::ContextEngine as Context;
use crate::types::Message;

use super::Run;

impl Run {
    pub(super) fn build_messages(&self) -> Vec<Message> {
        let mut messages = self.context.messages();
        for processor in &self.context_processors {
            messages = (processor.transform)(messages);
        }
        messages
    }

    pub(super) fn snapshot_messages_for_hook(&self, messages: &[Message]) -> Vec<Value> {
        messages
            .iter()
            .map(|message| {
                serde_json::json!({
                    "role": format!("{:?}", message.role),
                    "preview": truncate_for_hook_preview(message.content.as_deref().unwrap_or("")),
                })
            })
            .collect()
    }

    pub(super) async fn refresh_context_segments(&mut self, iteration: usize) {
        if let Some((_, cached)) = &self.tool_catalog_cache {
            self.context.set_tool_catalog(cached);
        } else {
            let danger_map =
                super::build_danger_map(&self.tool_definitions, &self.permission_policy);
            self.context
                .set_tool_catalog(&Context::build_tool_catalog_string(
                    &self.tool_definitions,
                    &danger_map,
                ));
        }

        let request = agent_protocol::ContextRequest {
            run_id: Some(self.id.clone()),
            session_id: self.session_id.clone(),
            iteration,
            conversation: self.context.raw_messages().to_vec(),
            metadata: Default::default(),
        };
        match self.context_provider.dynamic_context(request).await {
            Ok(dynamic) => self.context.set_dynamic_context(&dynamic.content),
            Err(error) => tracing::warn!(%error, "dynamic context provider failed"),
        }
    }
}

fn truncate_for_hook_preview(content: &str) -> String {
    const MAX: usize = 200;
    if content.len() <= MAX {
        return content.to_string();
    }
    let boundary = content
        .char_indices()
        .take_while(|(index, _)| *index <= MAX)
        .map(|(index, _)| index)
        .last()
        .unwrap_or(0);
    format!("{}… (truncated)", &content[..boundary])
}
