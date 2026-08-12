use serde::{Deserialize, Serialize};

pub use agent_protocol::{
    ArtifactRef, CacheUsage, FunctionCall, FunctionSchema, ImageAttachment, Message, MessageDelta,
    ModelStreamEvent, ReasoningState, Role, ToolCall, ToolCapability, ToolDefinition,
    ToolExecutionMode, ToolInvocationContext, ToolOutcome, ToolOutcomeKind, ToolProgress,
    ToolResultRecord,
};

/// Legacy name retained while provider code migrates to the protocol term.
pub type StreamEvent = ModelStreamEvent;

/// Channel sender for tools to emit `AgentEvent`s back to the parent agent.
pub type EventSender = tokio::sync::mpsc::UnboundedSender<AgentEvent>;
/// Channel receiver for the parent agent to consume tool-emitted events.
pub type EventReceiver = tokio::sync::mpsc::UnboundedReceiver<AgentEvent>;

// ── Rich Agent Events ───────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AgentEvent {
    // ── Agent lifecycle ─────────────────────────────────────────────
    AgentStart,
    AgentEnd {
        messages: Vec<Message>,
    },

    // ── Turn lifecycle ──────────────────────────────────────────────
    TurnStart {
        turn_index: usize,
    },
    TurnEnd {
        turn_index: usize,
        assistant_message: Message,
        tool_results: Vec<ToolResultRecord>,
    },

    // ── Message lifecycle (user, assistant, toolResult) ─────────────
    MessageStart {
        message_id: String,
        message: Message,
    },
    MessageUpdate {
        message_id: String,
        delta: MessageDelta,
    },
    MessageEnd {
        message_id: String,
        message: Message,
    },

    // ── Tool execution ─────────────────────────────────────────────
    /// Mid-stream: model is still generating tool-call args (UI placeholder).
    ToolPreparing {
        index: usize,
        call_id: Option<String>,
        name: Option<String>,
        hint_path: Option<String>,
    },
    ToolExecutionStart {
        tool_call_id: String,
        tool_name: String,
        args: serde_json::Value,
    },
    ToolExecutionUpdate {
        tool_call_id: String,
        tool_name: String,
        partial_result: String,
    },
    ToolExecutionEnd {
        tool_call_id: String,
        tool_name: String,
        result: String,
        is_error: bool,
    },

    // ── Subagent lifecycle ─────────────────────────────────────────
    SubagentStart {
        subagent_id: String,
        role_name: String,
        task: String,
    },
    SubagentTurnStart {
        subagent_id: String,
        turn_index: usize,
    },
    SubagentMessageUpdate {
        subagent_id: String,
        message_id: String,
        delta: MessageDelta,
    },
    SubagentToolStart {
        subagent_id: String,
        tool_call_id: String,
        tool_name: String,
        args: serde_json::Value,
    },
    SubagentToolUpdate {
        subagent_id: String,
        tool_call_id: String,
        partial_result: String,
    },
    SubagentToolEnd {
        subagent_id: String,
        tool_call_id: String,
        tool_name: String,
        result: String,
        is_error: bool,
    },
    SubagentEnd {
        subagent_id: String,
        role_name: String,
        success: bool,
        iterations_used: usize,
    },
    SubagentApprovalRequired {
        subagent_id: String,
        prompt_id: String,
        tool_name: String,
        tool_input: serde_json::Value,
        danger_level: String,
        explanation: String,
    },

    // ── Permissions ─────────────────────────────────────────────────
    ApprovalRequired {
        prompt_id: String,
        tool_name: String,
        tool_input: serde_json::Value,
        danger_level: String,
        explanation: String,
    },
    /// Emitted when an approval oneshot is resolved (Allow/Deny), including
    /// programmatic `resolve_approval` paths that bypass `RunCommand::Approve`.
    ApprovalResolved {
        prompt_id: String,
        /// Debug string of [`crate::permission::ApprovalChoice`].
        choice: String,
    },

    // ── Human clarification (ask_user) ──────────────────────────────
    InputRequested {
        prompt_id: String,
        title: Option<String>,
        questions: Vec<crate::runtime::input::ClarificationQuestion>,
    },

    // ── Errors ─────────────────────────────────────────────────────
    Error(String),

    // ── Cancellation ───────────────────────────────────────────────
    /// Emitted when the agent run was cancelled by the user (or a parent
    /// task). This is the termination contract: front-ends should treat it
    /// as the authoritative "run has stopped" signal and transition to a
    /// `stopped` state, rather than assuming success the moment an abort
    /// is *requested*.
    Aborted {
        reason: String,
    },

    // ── Workflow lifecycle (PLAN-0009) ─────────────────────────────
    WorkflowStarted {
        workflow_id: String,
        run_id: String,
    },
    WorkflowNodeStarted {
        run_id: String,
        node_id: String,
        node_type: String,
        label: String,
    },
    WorkflowNodeEnded {
        run_id: String,
        node_id: String,
        status: String,
        output: serde_json::Value,
    },
    WorkflowCompleted {
        run_id: String,
        status: String,
        output: serde_json::Value,
    },
}

// ── Agent runtime state ─────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentState {
    Idle,
    Streaming,
    ExecutingTools,
    Aborted,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_event_variants() {
        let events = vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart { turn_index: 0 },
            AgentEvent::TurnEnd {
                turn_index: 0,
                assistant_message: Message::assistant("done"),
                tool_results: vec![],
            },
            AgentEvent::MessageStart {
                message_id: "m1".to_string(),
                message: Message::user("hello"),
            },
            AgentEvent::MessageUpdate {
                message_id: "m1".to_string(),
                delta: MessageDelta::Text("chunk".to_string()),
            },
            AgentEvent::MessageUpdate {
                message_id: "m1".to_string(),
                delta: MessageDelta::Thinking("reasoning".to_string()),
            },
            AgentEvent::MessageEnd {
                message_id: "m1".to_string(),
                message: Message::assistant("response"),
            },
            AgentEvent::ToolExecutionStart {
                tool_call_id: "call_1".to_string(),
                tool_name: "read_file".to_string(),
                args: serde_json::json!({"path": "/tmp/test"}),
            },
            AgentEvent::ToolExecutionUpdate {
                tool_call_id: "call_1".to_string(),
                tool_name: "read_file".to_string(),
                partial_result: "partial...".to_string(),
            },
            AgentEvent::ToolExecutionEnd {
                tool_call_id: "call_1".to_string(),
                tool_name: "read_file".to_string(),
                result: "file content".to_string(),
                is_error: false,
            },
            AgentEvent::Error("something went wrong".to_string()),
        ];

        assert_eq!(events.len(), 11);
    }

    #[test]
    fn test_agent_state_transitions() {
        assert_eq!(AgentState::Idle, AgentState::Idle);
        assert_ne!(AgentState::Idle, AgentState::Streaming);
        assert_ne!(AgentState::Streaming, AgentState::ExecutingTools);
        assert_ne!(AgentState::ExecutingTools, AgentState::Aborted);
    }

    #[test]
    fn test_tool_execution_mode_default() {
        assert_eq!(ToolExecutionMode::default(), ToolExecutionMode::Parallel);
    }

    #[test]
    fn test_tool_result_record() {
        let record = ToolResultRecord {
            tool_call_id: "call_1".to_string(),
            tool_name: "read_file".to_string(),
            result: "content".to_string(),
            is_error: false,
            artifacts: vec![],
            metadata: Default::default(),
        };
        assert_eq!(record.tool_name, "read_file");
        assert!(!record.is_error);
    }

    #[test]
    fn test_message_delta_variants() {
        let thinking = MessageDelta::Thinking("reasoning".to_string());
        let text = MessageDelta::Text("output".to_string());

        match thinking {
            MessageDelta::Thinking(s) => assert_eq!(s, "reasoning"),
            _ => panic!("expected Thinking"),
        }
        match text {
            MessageDelta::Text(s) => assert_eq!(s, "output"),
            _ => panic!("expected Text"),
        }
    }

    #[test]
    fn test_agent_end_contains_messages() {
        let msgs = vec![Message::user("hi"), Message::assistant("hello")];
        let event = AgentEvent::AgentEnd {
            messages: msgs.clone(),
        };
        match event {
            AgentEvent::AgentEnd { messages } => {
                assert_eq!(messages.len(), 2);
            }
            _ => panic!("expected AgentEnd"),
        }
    }

    #[test]
    fn test_turn_end_with_tool_results() {
        let results = vec![ToolResultRecord {
            tool_call_id: "c1".to_string(),
            tool_name: "shell".to_string(),
            result: "ok".to_string(),
            is_error: false,
            artifacts: vec![],
            metadata: Default::default(),
        }];
        let event = AgentEvent::TurnEnd {
            turn_index: 2,
            assistant_message: Message::assistant("done"),
            tool_results: results,
        };
        match event {
            AgentEvent::TurnEnd {
                turn_index,
                tool_results,
                ..
            } => {
                assert_eq!(turn_index, 2);
                assert_eq!(tool_results.len(), 1);
                assert_eq!(tool_results[0].tool_name, "shell");
            }
            _ => panic!("expected TurnEnd"),
        }
    }

    #[test]
    fn test_subagent_events() {
        let events = [
            AgentEvent::SubagentStart {
                subagent_id: "researcher".to_string(),
                role_name: "test_role".to_string(),
                task: "analyze codebase".to_string(),
            },
            AgentEvent::SubagentTurnStart {
                subagent_id: "researcher".to_string(),
                turn_index: 0,
            },
            AgentEvent::SubagentMessageUpdate {
                subagent_id: "researcher".to_string(),
                message_id: "m2".to_string(),
                delta: MessageDelta::Text("looking at files...".to_string()),
            },
            AgentEvent::SubagentToolStart {
                subagent_id: "researcher".to_string(),
                tool_call_id: "call_1".to_string(),
                tool_name: "read_file".to_string(),
                args: serde_json::json!({"path": "Cargo.toml"}),
            },
            AgentEvent::SubagentToolEnd {
                subagent_id: "researcher".to_string(),
                tool_call_id: "call_1".to_string(),
                tool_name: "read_file".to_string(),
                result: "[package]...".to_string(),
                is_error: false,
            },
            AgentEvent::SubagentEnd {
                subagent_id: "researcher".to_string(),
                role_name: "test_role".to_string(),
                success: true,
                iterations_used: 2,
            },
        ];
        assert_eq!(events.len(), 6);

        // Verify SubagentStart structure
        match &events[0] {
            AgentEvent::SubagentStart {
                subagent_id, task, ..
            } => {
                assert_eq!(subagent_id, "researcher");
                assert_eq!(task, "analyze codebase");
            }
            _ => panic!("expected SubagentStart"),
        }

        // Verify SubagentEnd structure
        match &events[5] {
            AgentEvent::SubagentEnd {
                subagent_id,
                role_name,
                success,
                iterations_used,
            } => {
                assert_eq!(subagent_id, "researcher");
                assert!(success);
                assert_eq!(*iterations_used, 2);
            }
            _ => panic!("expected SubagentEnd"),
        }
    }

    #[test]
    fn test_event_sender_channel() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();

        tx.send(AgentEvent::SubagentStart {
            subagent_id: "test".to_string(),
            role_name: "test_role".to_string(),
            task: "test task".to_string(),
        })
        .unwrap();

        tx.send(AgentEvent::SubagentEnd {
            subagent_id: "test".to_string(),
            role_name: "test_role".to_string(),
            success: true,
            iterations_used: 1,
        })
        .unwrap();

        drop(tx);

        let mut received = Vec::new();
        while let Ok(event) = rx.try_recv() {
            received.push(event);
        }

        assert_eq!(received.len(), 2);
    }
}
