use std::sync::Arc;

use agent_protocol::{
    ErrorCode, RuntimeError, ToolCall, ToolCatalogContext, ToolDefinition, ToolInvocationContext,
    ToolOutcome, ToolOutcomeKind, ToolProgress,
};
use agent_runtime::ToolHost;
use async_trait::async_trait;

use crate::tools::{ToolRegistry, ToolUpdateFn};

/// Compatibility adapter that keeps legacy tools outside the runtime seam.
pub struct LegacyToolHost {
    registry: ToolRegistry,
}

impl LegacyToolHost {
    pub fn new(registry: ToolRegistry) -> Self {
        Self { registry }
    }

    pub fn fingerprint(&self) -> String {
        self.registry.registry_fingerprint()
    }
}

pub struct BorrowedLegacyToolHost<'a> {
    registry: &'a ToolRegistry,
}

macro_rules! impl_legacy_tool_host {
    ($host:ty) => {
        #[async_trait]
        impl ToolHost for $host {
            async fn catalog(
                &self,
                _context: ToolCatalogContext,
            ) -> Result<Vec<ToolDefinition>, RuntimeError> {
                Ok(self.registry.tool_definitions())
            }

            async fn invoke(
                &self,
                call: ToolCall,
                context: ToolInvocationContext,
            ) -> Result<ToolOutcome, RuntimeError> {
                invoke_registry(&self.registry, call, context, Arc::new(|_| {})).await
            }

            async fn invoke_with_progress(
                &self,
                call: ToolCall,
                context: ToolInvocationContext,
                progress: Arc<dyn Fn(ToolProgress) + Send + Sync>,
            ) -> Result<ToolOutcome, RuntimeError> {
                invoke_registry(&self.registry, call, context, progress).await
            }
        }
    };
}

impl_legacy_tool_host!(BorrowedLegacyToolHost<'_>);
impl_legacy_tool_host!(LegacyToolHost);

impl<'a> BorrowedLegacyToolHost<'a> {
    pub fn new(registry: &'a ToolRegistry) -> Self {
        Self { registry }
    }
}

async fn invoke_registry(
    registry: &ToolRegistry,
    mut call: ToolCall,
    context: ToolInvocationContext,
    progress: Arc<dyn Fn(ToolProgress) + Send + Sync>,
) -> Result<ToolOutcome, RuntimeError> {
    let mut args: serde_json::Value = serde_json::from_str(&call.function.arguments)
        .map_err(|error| tool_error(format!("invalid tool arguments: {error}"), false))?;
    if let Some(object) = args.as_object_mut() {
        if let Some(run_id) = context.run_id {
            object.insert("_parent_run_id".into(), run_id.into());
        }
        if let Some(session_id) = context.session_id {
            object.insert("_session_id".into(), session_id.into());
        }
        for (key, value) in context.metadata {
            object.insert(key, value);
        }
    }
    call.function.arguments =
        serde_json::to_string(&args).map_err(|error| tool_error(error.to_string(), false))?;

    let tool_name = call.function.name.clone();
    let selected = registry
        .get(&tool_name)
        .ok_or_else(|| tool_error(format!("tool '{tool_name}' not found"), false))?;
    registry
        .validate_args(&tool_name, &args)
        .map_err(|error| tool_error(error.to_string(), false))?;

    let progress_for_update = progress.clone();
    let update: ToolUpdateFn = Arc::new(move |content| {
        progress_for_update(ToolProgress {
            content: Some(content.to_string()),
            metadata: Default::default(),
        });
    });
    let result = selected.execute_with_stream(args, Some(update), None).await;
    match result {
        Ok(content) => Ok(ToolOutcome {
            kind: ToolOutcomeKind::Success,
            content,
            artifacts: Vec::new(),
            metadata: Default::default(),
        }),
        Err(error) => Ok(ToolOutcome {
            kind: ToolOutcomeKind::Error,
            content: error.to_string(),
            artifacts: Vec::new(),
            metadata: Default::default(),
        }),
    }
}

fn tool_error(message: String, retryable: bool) -> RuntimeError {
    RuntimeError {
        code: ErrorCode::ToolExecution,
        message,
        retryable,
        details: Default::default(),
    }
}
