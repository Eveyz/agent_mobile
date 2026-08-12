use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use agent_cloud_supabase::{
    CloudCoordinator, CloudError, CloudMemoryContext, CloudRepository, FileOutbox, InMemoryOutbox,
    Outbox, OutboxEntry, VersionedCheckpoint,
};
use agent_protocol::{
    ContextRequest, DynamicContext, EventEnvelope, Message, RunSnapshot, RuntimeEvent,
};
use agent_runtime::ContextProvider;
use async_trait::async_trait;

#[derive(Default)]
struct RecordingRepository {
    applied: Mutex<Vec<OutboxEntry>>,
    fail_retryably: Mutex<bool>,
    fail_nonretryably: Mutex<bool>,
}

#[async_trait]
impl CloudRepository for RecordingRepository {
    async fn apply(&self, entry: &OutboxEntry) -> Result<(), CloudError> {
        if *self.fail_retryably.lock().unwrap() {
            return Err(CloudError {
                message: "offline".into(),
                retryable: true,
            });
        }
        if *self.fail_nonretryably.lock().unwrap() {
            return Err(CloudError {
                message: "invalid operation".into(),
                retryable: false,
            });
        }
        self.applied.lock().unwrap().push(entry.clone());
        Ok(())
    }

    async fn load_checkpoint(
        &self,
        _user_id: &str,
        _run_id: &str,
    ) -> Result<Option<VersionedCheckpoint>, CloudError> {
        Ok(None)
    }

    async fn load_session_snapshot(
        &self,
        _user_id: &str,
        _session_id: &str,
    ) -> Result<Option<VersionedCheckpoint>, CloudError> {
        Ok(None)
    }

    async fn load_memory_context(
        &self,
        _user_id: &str,
        _session_id: Option<&str>,
        _query: &str,
    ) -> Result<DynamicContext, CloudError> {
        Ok(DynamicContext {
            content: "cloud memory".into(),
            metadata: BTreeMap::new(),
        })
    }
}

#[tokio::test]
async fn memory_repository_composes_as_a_runtime_context_provider() {
    let provider = CloudMemoryContext::new(Arc::new(RecordingRepository::default()), "user-a");
    let dynamic = provider
        .dynamic_context(ContextRequest {
            session_id: Some("session-a".into()),
            conversation: vec![Message::user("query")],
            ..ContextRequest::default()
        })
        .await
        .unwrap();
    assert_eq!(dynamic.content, "cloud memory");
}

fn event(sequence: u64, payload: RuntimeEvent) -> EventEnvelope {
    EventEnvelope {
        sequence,
        event_id: format!("run-1:{sequence}"),
        run_id: "run-1".into(),
        session_id: Some("session-1".into()),
        event: payload,
    }
}

#[tokio::test]
async fn durable_events_are_idempotent_and_transient_events_are_skipped() {
    let repository = Arc::new(RecordingRepository::default());
    let outbox = Arc::new(InMemoryOutbox::default());
    let coordinator = CloudCoordinator::new(repository.clone(), outbox.clone());
    let transient = event(
        1,
        RuntimeEvent::ModelTextDelta {
            message_id: "m".into(),
            delta: "x".into(),
        },
    );
    assert!(
        !coordinator
            .consume_event("user-a", transient)
            .await
            .unwrap()
    );

    let durable = event(
        2,
        RuntimeEvent::MessageEnded {
            message_id: "m".into(),
            message: Message::assistant("done"),
        },
    );
    assert!(
        coordinator
            .consume_event("user-a", durable.clone())
            .await
            .unwrap()
    );
    coordinator.consume_event("user-a", durable).await.unwrap();
    assert_eq!(outbox.ready("user-a", 10).await.unwrap().len(), 1);
    assert_eq!(coordinator.flush("user-a", 10).await.unwrap(), 1);
    assert_eq!(repository.applied.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn outbox_is_user_isolated_and_retryable_failures_stay_queued() {
    let repository = Arc::new(RecordingRepository::default());
    *repository.fail_retryably.lock().unwrap() = true;
    let outbox = Arc::new(InMemoryOutbox::default());
    let coordinator = CloudCoordinator::new(repository.clone(), outbox.clone());
    let snapshot = RunSnapshot {
        run_id: "run-1".into(),
        conversation: vec![Message::user("hello")],
        metadata: BTreeMap::new(),
        ..RunSnapshot::default()
    };
    coordinator
        .save_checkpoint("user-a", snapshot.clone(), Some(1))
        .await
        .unwrap();
    coordinator
        .save_checkpoint("user-b", snapshot, Some(1))
        .await
        .unwrap();
    assert_eq!(outbox.ready("user-a", 10).await.unwrap().len(), 1);
    assert_eq!(outbox.ready("user-b", 10).await.unwrap().len(), 1);

    assert_eq!(coordinator.flush("user-a", 10).await.unwrap(), 0);
    assert!(outbox.ready("user-a", 10).await.unwrap().is_empty());
    assert_eq!(outbox.ready("user-b", 10).await.unwrap().len(), 1);
}

#[tokio::test]
async fn file_outbox_survives_reopen() {
    let path = std::env::temp_dir().join(format!(
        "agent-outbox-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let repository = Arc::new(RecordingRepository::default());
    let outbox = Arc::new(FileOutbox::open(&path).unwrap());
    let coordinator = CloudCoordinator::new(repository, outbox);
    coordinator
        .consume_event(
            "user-a",
            event(
                7,
                RuntimeEvent::MessageEnded {
                    message_id: "m".into(),
                    message: Message::assistant("saved"),
                },
            ),
        )
        .await
        .unwrap();
    drop(coordinator);

    let reopened = FileOutbox::open(&path).unwrap();
    assert_eq!(reopened.ready("user-a", 10).await.unwrap().len(), 1);
    let _ = std::fs::remove_file(path);
}

#[tokio::test]
async fn permanent_failures_are_dead_lettered_instead_of_hot_looping() {
    let repository = Arc::new(RecordingRepository::default());
    *repository.fail_nonretryably.lock().unwrap() = true;
    let outbox = Arc::new(InMemoryOutbox::default());
    let coordinator = CloudCoordinator::new(repository, outbox.clone());
    coordinator
        .consume_event(
            "user-a",
            event(
                8,
                RuntimeEvent::MessageEnded {
                    message_id: "m".into(),
                    message: Message::assistant("invalid"),
                },
            ),
        )
        .await
        .unwrap();

    let error = coordinator.flush("user-a", 10).await.unwrap_err();
    assert!(!error.retryable);
    assert!(outbox.ready("user-a", 10).await.unwrap().is_empty());
}

#[tokio::test]
async fn finalize_is_one_atomic_outbox_operation() {
    let repository = Arc::new(RecordingRepository::default());
    let outbox = Arc::new(InMemoryOutbox::default());
    let coordinator = CloudCoordinator::new(repository, outbox.clone());
    let snapshot = RunSnapshot {
        run_id: "run-1".into(),
        sequence: 12,
        ..RunSnapshot::default()
    };
    let terminal = event(
        12,
        RuntimeEvent::RunCompleted {
            final_message: Message::assistant("done"),
        },
    );
    coordinator
        .finalize_run("user-a", snapshot, terminal, Some(3))
        .await
        .unwrap();

    let entries = outbox.ready("user-a", 10).await.unwrap();
    assert_eq!(entries.len(), 1);
    assert!(matches!(
        entries[0].operation,
        agent_cloud_supabase::CloudOperation::FinalizeRun {
            expected_version: Some(3),
            ..
        }
    ));
}
