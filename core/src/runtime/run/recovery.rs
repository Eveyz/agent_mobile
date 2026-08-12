//! Error recovery — retry, compact, escalate, or switch models.

use crate::error_recovery::{RecoveryAction, RecoveryContext};
use crate::runtime::event::RunEvent;

use super::{RecoveryOutcome, Run};

impl Run {
    pub(super) async fn try_recover(&mut self, _error: &str) -> RecoveryOutcome {
        let action = self.recovery.determine_strategy(&self.recovery_ctx);
        match action {
            RecoveryAction::CompactContext { target_ratio } => {
                self.emit(RunEvent::Notice {
                    code: "context_compaction_retry".to_string(),
                    severity: "warning".to_string(),
                    recoverable: true,
                    message: format!(
                        "context too long; compacting to {:.0}% before retry",
                        target_ratio * 100.0
                    ),
                });
                self.force_compact(target_ratio).await;
                RecoveryOutcome::Retry
            }
            RecoveryAction::EscalateTokens { new_max_tokens } => {
                self.emit(RunEvent::Notice {
                    code: "max_tokens_escalation".to_string(),
                    severity: "info".to_string(),
                    recoverable: true,
                    message: format!("escalating max_tokens to {new_max_tokens}"),
                });
                self.model_settings.max_output_tokens = Some(new_max_tokens);
                RecoveryOutcome::Retry
            }
            RecoveryAction::Retry { delay_ms, reason } => {
                self.emit(RunEvent::Notice {
                    code: "model_retry".to_string(),
                    severity: "warning".to_string(),
                    recoverable: true,
                    message: format!(
                        "Failed to connect to remote model ({}), retrying in {}s (attempt {}/{})",
                        reason.as_str(),
                        delay_ms / 1000,
                        self.recovery_ctx.attempt,
                        self.recovery.max_retries(),
                    ),
                });
                tokio::select! {
                    _ = self.cancel.cancelled() => return RecoveryOutcome::GiveUp,
                    _ = tokio::time::sleep(std::time::Duration::from_millis(delay_ms.min(30_000))) => {}
                }
                RecoveryOutcome::Retry
            }
            RecoveryAction::SwitchModel { model } => {
                self.emit(RunEvent::Notice {
                    code: "fallback_model".to_string(),
                    severity: "warning".to_string(),
                    recoverable: true,
                    message: format!("switching to fallback model: {model}"),
                });
                match self.model_transport_factory.create(&model) {
                    Ok(selection) => {
                        let max_tokens = selection.settings.max_context_tokens;
                        self.model_transport = selection.transport;
                        self.model_settings = selection.settings;
                        self.recovery_ctx = RecoveryContext::new(&model, max_tokens);
                        tracing::info!(
                            model = %model,
                            "switched model mid-run, continuing"
                        );
                        RecoveryOutcome::Retry
                    }
                    Err(error) => {
                        tracing::error!(
                            model = %model,
                            %error,
                            "fallback model transport could not be created"
                        );
                        RecoveryOutcome::GiveUp
                    }
                }
            }
            RecoveryAction::Fail => RecoveryOutcome::GiveUp,
        }
    }
}
