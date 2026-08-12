use std::sync::Arc;

use agent_protocol::{ContextRequest, DynamicContext, RuntimeError};
use agent_runtime::ContextProvider;
use async_trait::async_trait;

use crate::runtime::Brain;

/// Legacy product context assembled outside the runtime loop.
pub struct LegacyContextProvider {
    brain: Arc<Brain>,
    working_dir: Option<String>,
}

impl LegacyContextProvider {
    pub fn new(brain: Arc<Brain>, working_dir: Option<String>) -> Self {
        Self { brain, working_dir }
    }
}

#[async_trait]
impl ContextProvider for LegacyContextProvider {
    async fn dynamic_context(
        &self,
        request: ContextRequest,
    ) -> Result<DynamicContext, RuntimeError> {
        let mut sections = Vec::new();
        let mode = self.brain.memory_mode();
        sections.push(crate::prompt::memory_mode_prompt(&mode).to_string());

        if mode != crate::config::MemoryMode::Stateless {
            if let Some(memory) = &self.brain.memory
                && let Some(guard) = memory.try_lock_for(std::time::Duration::from_secs(1))
            {
                let core = guard.core().to_nonempty_context_string();
                if !core.is_empty() {
                    sections.push(format!("Core Memory:\n{core}"));
                }
            }
        }

        if let Some(dir) = &self.working_dir {
            for name in ["agverse.md", "AGENTS.md"] {
                let path = std::path::Path::new(dir).join(name);
                if let Ok(content) = std::fs::read_to_string(path) {
                    sections.push(format!("Project Instructions:\n{content}"));
                    break;
                }
            }
        }

        if let Ok(Some(manager)) = self
            .brain
            .skill_manager_for_workspace(self.working_dir.as_deref().map(std::path::Path::new))
        {
            let manager = manager.lock();
            let active = manager.build_active_context_for(request.session_id.as_deref());
            if !active.is_empty() {
                sections.push(active);
            }
        }

        Ok(DynamicContext {
            content: sections.join("\n\n"),
            metadata: Default::default(),
        })
    }
}
