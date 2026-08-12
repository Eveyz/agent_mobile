//! Run lifecycle state machine.
//!
//! Each user request creates a [`crate::runtime::Run`] that progresses through
//! a well-defined set of states. Transitions are guarded — illegal transitions
//! return an error rather than silently corrupting state.

pub use agent_protocol::RunState;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_states() {
        assert!(RunState::Completed.is_terminal());
        assert!(RunState::Cancelled.is_terminal());
        assert!(RunState::Failed.is_terminal());
        assert!(!RunState::Running.is_terminal());
        assert!(!RunState::Created.is_terminal());
    }

    #[test]
    fn blocked_states() {
        assert!(RunState::AwaitingApproval.is_blocked());
        assert!(RunState::AwaitingInput.is_blocked());
        assert!(RunState::Paused.is_blocked());
        assert!(!RunState::Running.is_blocked());
    }

    #[test]
    fn alive_states() {
        assert!(RunState::Created.is_alive());
        assert!(RunState::Running.is_alive());
        assert!(!RunState::Completed.is_alive());
        assert!(!RunState::Cancelled.is_alive());
    }
}
