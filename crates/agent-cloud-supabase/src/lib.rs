//! Host-side durable event/checkpoint adapter. This crate consumes runtime
//! output; `agent-runtime` intentionally does not depend on it.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agent_protocol::{
    ArtifactRef, ContextRequest, DynamicContext, ErrorCode, EventDurability, EventEnvelope,
    RunSnapshot, RuntimeError,
};
use agent_runtime::ContextProvider;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum CloudOperation {
    AppendEvent {
        event: EventEnvelope,
    },
    SaveCheckpoint {
        snapshot: Box<RunSnapshot>,
        expected_version: Option<u64>,
    },
    RegisterArtifact {
        run_id: String,
        artifact: ArtifactRef,
        bytes: Vec<u8>,
    },
    FinalizeRun {
        snapshot: Box<RunSnapshot>,
        terminal_event: EventEnvelope,
        expected_version: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboxEntry {
    pub idempotency_key: String,
    pub user_id: String,
    pub attempts: u32,
    pub not_before_epoch_ms: u64,
    pub operation: CloudOperation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VersionedCheckpoint {
    pub version: u64,
    pub snapshot: RunSnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloudError {
    pub message: String,
    pub retryable: bool,
}

impl std::fmt::Display for CloudError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for CloudError {}

#[async_trait]
pub trait CloudRepository: Send + Sync {
    async fn apply(&self, entry: &OutboxEntry) -> Result<(), CloudError>;
    async fn apply_batch(&self, entries: &[OutboxEntry]) -> Result<(), CloudError> {
        for entry in entries {
            self.apply(entry).await?;
        }
        Ok(())
    }
    async fn load_checkpoint(
        &self,
        user_id: &str,
        run_id: &str,
    ) -> Result<Option<VersionedCheckpoint>, CloudError>;
    async fn load_session_snapshot(
        &self,
        user_id: &str,
        session_id: &str,
    ) -> Result<Option<VersionedCheckpoint>, CloudError>;
    async fn load_memory_context(
        &self,
        user_id: &str,
        session_id: Option<&str>,
        query: &str,
    ) -> Result<DynamicContext, CloudError>;
}

/// Runtime context adapter backed by a host-owned cloud repository. It is
/// composed by the coordinator; `agent-runtime` never depends on this crate.
pub struct CloudMemoryContext<R> {
    repository: Arc<R>,
    user_id: String,
}

impl<R> CloudMemoryContext<R> {
    pub fn new(repository: Arc<R>, user_id: impl Into<String>) -> Self {
        Self {
            repository,
            user_id: user_id.into(),
        }
    }
}

#[async_trait]
impl<R: CloudRepository> ContextProvider for CloudMemoryContext<R> {
    async fn dynamic_context(
        &self,
        request: ContextRequest,
    ) -> Result<DynamicContext, RuntimeError> {
        let query = request
            .conversation
            .iter()
            .rev()
            .find_map(|message| message.content.as_deref())
            .unwrap_or_default();
        self.repository
            .load_memory_context(&self.user_id, request.session_id.as_deref(), query)
            .await
            .map_err(|error| RuntimeError {
                code: ErrorCode::Context,
                message: error.message,
                retryable: error.retryable,
                details: Default::default(),
            })
    }
}

#[async_trait]
pub trait ArtifactUploader: Send + Sync {
    async fn upload(
        &self,
        user_id: &str,
        artifact: &ArtifactRef,
        bytes: Vec<u8>,
    ) -> Result<ArtifactRef, CloudError>;
}

#[async_trait]
pub trait Outbox: Send + Sync {
    async fn enqueue(&self, entry: OutboxEntry) -> Result<(), CloudError>;
    async fn ready(&self, user_id: &str, limit: usize) -> Result<Vec<OutboxEntry>, CloudError>;
    async fn acknowledge(&self, user_id: &str, idempotency_key: &str) -> Result<(), CloudError>;
    async fn retry_later(
        &self,
        user_id: &str,
        idempotency_key: &str,
        attempts: u32,
        not_before_epoch_ms: u64,
    ) -> Result<(), CloudError>;
    async fn dead_letter(
        &self,
        user_id: &str,
        idempotency_key: &str,
        reason: &str,
    ) -> Result<(), CloudError>;
}

#[derive(Default)]
pub struct InMemoryOutbox {
    entries: Mutex<VecDeque<OutboxEntry>>,
}

#[async_trait]
impl Outbox for InMemoryOutbox {
    async fn enqueue(&self, entry: OutboxEntry) -> Result<(), CloudError> {
        let mut entries = self.entries.lock().await;
        if !entries.iter().any(|candidate| {
            candidate.user_id == entry.user_id && candidate.idempotency_key == entry.idempotency_key
        }) {
            entries.push_back(entry);
        }
        Ok(())
    }

    async fn ready(&self, user_id: &str, limit: usize) -> Result<Vec<OutboxEntry>, CloudError> {
        let now = epoch_ms();
        Ok(self
            .entries
            .lock()
            .await
            .iter()
            .filter(|entry| entry.user_id == user_id && entry.not_before_epoch_ms <= now)
            .take(limit)
            .cloned()
            .collect())
    }

    async fn acknowledge(&self, user_id: &str, idempotency_key: &str) -> Result<(), CloudError> {
        self.entries
            .lock()
            .await
            .retain(|entry| entry.user_id != user_id || entry.idempotency_key != idempotency_key);
        Ok(())
    }

    async fn retry_later(
        &self,
        user_id: &str,
        idempotency_key: &str,
        attempts: u32,
        not_before_epoch_ms: u64,
    ) -> Result<(), CloudError> {
        if let Some(entry) = self
            .entries
            .lock()
            .await
            .iter_mut()
            .find(|entry| entry.user_id == user_id && entry.idempotency_key == idempotency_key)
        {
            entry.attempts = attempts;
            entry.not_before_epoch_ms = not_before_epoch_ms;
        }
        Ok(())
    }

    async fn dead_letter(
        &self,
        user_id: &str,
        idempotency_key: &str,
        _reason: &str,
    ) -> Result<(), CloudError> {
        self.acknowledge(user_id, idempotency_key).await
    }
}

/// Crash-durable JSON outbox stored in a host-chosen application data path.
pub struct FileOutbox {
    path: PathBuf,
    entries: Mutex<VecDeque<OutboxEntry>>,
}

impl FileOutbox {
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, CloudError> {
        let path = path.into();
        let entries = if path.exists() {
            serde_json::from_slice(&std::fs::read(&path).map_err(local_error)?)
                .map_err(local_error)?
        } else {
            VecDeque::new()
        };
        Ok(Self {
            path,
            entries: Mutex::new(entries),
        })
    }

    async fn persist(&self, entries: VecDeque<OutboxEntry>) -> Result<(), CloudError> {
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || persist_entries(&path, &entries))
            .await
            .map_err(|error| local_error(format!("outbox persistence task failed: {error}")))?
    }
}

fn persist_entries(path: &PathBuf, entries: &VecDeque<OutboxEntry>) -> Result<(), CloudError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(local_error)?;
    }
    let temporary = path.with_extension("tmp");
    use std::io::Write;
    let mut file = std::fs::File::create(&temporary).map_err(local_error)?;
    file.write_all(&serde_json::to_vec(entries).map_err(local_error)?)
        .map_err(local_error)?;
    file.sync_all().map_err(local_error)?;
    std::fs::rename(temporary, path).map_err(local_error)?;
    if let Some(parent) = path.parent() {
        std::fs::File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(local_error)?;
    }
    Ok(())
}

#[async_trait]
impl Outbox for FileOutbox {
    async fn enqueue(&self, entry: OutboxEntry) -> Result<(), CloudError> {
        let mut entries = self.entries.lock().await;
        if !entries.iter().any(|candidate| {
            candidate.user_id == entry.user_id && candidate.idempotency_key == entry.idempotency_key
        }) {
            entries.push_back(entry);
        }
        self.persist(entries.clone()).await
    }

    async fn ready(&self, user_id: &str, limit: usize) -> Result<Vec<OutboxEntry>, CloudError> {
        let now = epoch_ms();
        Ok(self
            .entries
            .lock()
            .await
            .iter()
            .filter(|entry| entry.user_id == user_id && entry.not_before_epoch_ms <= now)
            .take(limit)
            .cloned()
            .collect())
    }

    async fn acknowledge(&self, user_id: &str, idempotency_key: &str) -> Result<(), CloudError> {
        let mut entries = self.entries.lock().await;
        entries
            .retain(|entry| entry.user_id != user_id || entry.idempotency_key != idempotency_key);
        self.persist(entries.clone()).await
    }

    async fn retry_later(
        &self,
        user_id: &str,
        idempotency_key: &str,
        attempts: u32,
        not_before_epoch_ms: u64,
    ) -> Result<(), CloudError> {
        let mut entries = self.entries.lock().await;
        if let Some(entry) = entries
            .iter_mut()
            .find(|entry| entry.user_id == user_id && entry.idempotency_key == idempotency_key)
        {
            entry.attempts = attempts;
            entry.not_before_epoch_ms = not_before_epoch_ms;
        }
        self.persist(entries.clone()).await
    }

    async fn dead_letter(
        &self,
        user_id: &str,
        idempotency_key: &str,
        reason: &str,
    ) -> Result<(), CloudError> {
        let mut entries = self.entries.lock().await;
        let index = entries
            .iter()
            .position(|entry| entry.user_id == user_id && entry.idempotency_key == idempotency_key);
        if let Some(entry) = index.and_then(|index| entries.get(index)).cloned() {
            let dead_path = self.path.with_extension("dead-letter.jsonl");
            let line = serde_json::to_string(&(entry, reason)).map_err(local_error)?;
            tokio::task::spawn_blocking(move || -> Result<(), CloudError> {
                use std::io::Write;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dead_path)
                    .map_err(local_error)?;
                writeln!(file, "{line}").map_err(local_error)?;
                file.sync_all().map_err(local_error)
            })
            .await
            .map_err(|error| local_error(format!("dead-letter task failed: {error}")))??;
            if let Some(index) = index {
                entries.remove(index);
            }
        }
        self.persist(entries.clone()).await
    }
}

pub struct CloudCoordinator<R, O> {
    repository: Arc<R>,
    outbox: Arc<O>,
    retry_base: Duration,
}

impl<R: CloudRepository, O: Outbox> CloudCoordinator<R, O> {
    pub fn new(repository: Arc<R>, outbox: Arc<O>) -> Self {
        Self {
            repository,
            outbox,
            retry_base: Duration::from_secs(1),
        }
    }

    pub async fn consume_event(
        &self,
        user_id: &str,
        event: EventEnvelope,
    ) -> Result<bool, CloudError> {
        if event.event.durability() == EventDurability::Transient {
            return Ok(false);
        }
        self.enqueue(
            user_id,
            format!("event:{}:{}", event.run_id, event.sequence),
            CloudOperation::AppendEvent { event },
        )
        .await?;
        Ok(true)
    }

    pub async fn save_checkpoint(
        &self,
        user_id: &str,
        snapshot: RunSnapshot,
        expected_version: Option<u64>,
    ) -> Result<(), CloudError> {
        let key = format!("checkpoint:{}:{}", snapshot.run_id, snapshot.sequence);
        self.enqueue(
            user_id,
            key,
            CloudOperation::SaveCheckpoint {
                snapshot: Box::new(snapshot),
                expected_version,
            },
        )
        .await
    }

    pub async fn register_artifact(
        &self,
        user_id: &str,
        run_id: &str,
        artifact: ArtifactRef,
        bytes: Vec<u8>,
    ) -> Result<(), CloudError> {
        let key = format!(
            "artifact:{run_id}:{}",
            artifact.sha256.as_deref().unwrap_or(&artifact.locator)
        );
        self.enqueue(
            user_id,
            key,
            CloudOperation::RegisterArtifact {
                run_id: run_id.to_owned(),
                artifact,
                bytes,
            },
        )
        .await
    }

    pub async fn finalize_run(
        &self,
        user_id: &str,
        snapshot: RunSnapshot,
        terminal_event: EventEnvelope,
        expected_version: Option<u64>,
    ) -> Result<(), CloudError> {
        let key = format!("finalize:{}:{}", snapshot.run_id, snapshot.sequence);
        self.enqueue(
            user_id,
            key,
            CloudOperation::FinalizeRun {
                snapshot: Box::new(snapshot),
                terminal_event,
                expected_version,
            },
        )
        .await
    }

    pub async fn flush(&self, user_id: &str, batch_size: usize) -> Result<usize, CloudError> {
        let entries = self.outbox.ready(user_id, batch_size).await?;
        if entries.is_empty() {
            return Ok(0);
        }
        match self.repository.apply_batch(&entries).await {
            Ok(()) => {
                for entry in &entries {
                    self.outbox
                        .acknowledge(user_id, &entry.idempotency_key)
                        .await?;
                }
                Ok(entries.len())
            }
            Err(error) if error.retryable => {
                for entry in entries {
                    let attempts = entry.attempts.saturating_add(1);
                    let exponent = attempts.min(16);
                    let delay = self
                        .retry_base
                        .saturating_mul(2u32.saturating_pow(exponent));
                    self.outbox
                        .retry_later(
                            user_id,
                            &entry.idempotency_key,
                            attempts,
                            epoch_ms().saturating_add(delay.as_millis() as u64),
                        )
                        .await?;
                }
                Ok(0)
            }
            Err(error) => {
                for entry in &entries {
                    self.outbox
                        .dead_letter(user_id, &entry.idempotency_key, &error.message)
                        .await?;
                }
                Err(error)
            }
        }
    }

    /// Flush every currently-ready operation before the host backgrounds or
    /// exits. Retry-delayed entries remain durably queued for the next launch.
    pub async fn drain_ready(&self, user_id: &str, batch_size: usize) -> Result<usize, CloudError> {
        let mut total = 0;
        loop {
            let flushed = self.flush(user_id, batch_size).await?;
            total += flushed;
            if flushed == 0 {
                return Ok(total);
            }
        }
    }

    async fn enqueue(
        &self,
        user_id: &str,
        idempotency_key: String,
        operation: CloudOperation,
    ) -> Result<(), CloudError> {
        self.outbox
            .enqueue(OutboxEntry {
                idempotency_key,
                user_id: user_id.to_owned(),
                attempts: 0,
                not_before_epoch_ms: 0,
                operation,
            })
            .await
    }
}

#[derive(Clone)]
pub struct SupabaseRestRepository {
    client: reqwest::Client,
    base_url: String,
    project_key: String,
    access_token: String,
}

impl SupabaseRestRepository {
    pub fn new(
        base_url: impl Into<String>,
        project_key: impl Into<String>,
        user_access_token: impl Into<String>,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            project_key: project_key.into(),
            access_token: user_access_token.into(),
        }
    }

    async fn rpc<T: Serialize + ?Sized>(
        &self,
        name: &str,
        idempotency_key: Option<&str>,
        body: &T,
    ) -> Result<reqwest::Response, CloudError> {
        let mut request = self
            .client
            .post(format!("{}/rest/v1/rpc/{name}", self.base_url))
            .header("apikey", &self.project_key)
            .bearer_auth(&self.access_token)
            .json(body);
        if let Some(key) = idempotency_key {
            request = request.header("Idempotency-Key", key);
        }
        request.send().await.map_err(http_error)
    }

    async fn load(
        &self,
        rpc: &str,
        body: serde_json::Value,
    ) -> Result<Option<VersionedCheckpoint>, CloudError> {
        let response = self.rpc(rpc, None, &body).await?;
        if !response.status().is_success() {
            return Err(status_error(response.status()));
        }
        response
            .json::<Option<VersionedCheckpoint>>()
            .await
            .map_err(http_error)
    }
}

#[async_trait]
impl CloudRepository for SupabaseRestRepository {
    async fn apply(&self, entry: &OutboxEntry) -> Result<(), CloudError> {
        if let CloudOperation::RegisterArtifact {
            run_id,
            artifact,
            bytes,
        } = &entry.operation
        {
            let uploaded = self.upload(&entry.user_id, artifact, bytes.clone()).await?;
            let registered = OutboxEntry {
                operation: CloudOperation::RegisterArtifact {
                    run_id: run_id.clone(),
                    artifact: uploaded,
                    bytes: Vec::new(),
                },
                ..entry.clone()
            };
            let response = self
                .rpc(
                    "register_runtime_artifact",
                    Some(&entry.idempotency_key),
                    &registered,
                )
                .await?;
            return if response.status().is_success() {
                Ok(())
            } else {
                Err(status_error(response.status()))
            };
        }
        let rpc = match entry.operation {
            CloudOperation::AppendEvent { .. } => "append_runtime_event",
            CloudOperation::SaveCheckpoint { .. } => "save_runtime_checkpoint",
            CloudOperation::RegisterArtifact { .. } => "register_runtime_artifact",
            CloudOperation::FinalizeRun { .. } => "finalize_runtime_run",
        };
        let response = self.rpc(rpc, Some(&entry.idempotency_key), entry).await?;
        if response.status().is_success() {
            Ok(())
        } else {
            Err(status_error(response.status()))
        }
    }

    async fn apply_batch(&self, entries: &[OutboxEntry]) -> Result<(), CloudError> {
        if entries
            .iter()
            .any(|entry| matches!(entry.operation, CloudOperation::RegisterArtifact { .. }))
        {
            for entry in entries {
                self.apply(entry).await?;
            }
            return Ok(());
        }
        let response = self.rpc("apply_runtime_operations", None, entries).await?;
        if response.status().is_success() {
            Ok(())
        } else {
            Err(status_error(response.status()))
        }
    }

    async fn load_checkpoint(
        &self,
        user_id: &str,
        run_id: &str,
    ) -> Result<Option<VersionedCheckpoint>, CloudError> {
        self.load(
            "load_runtime_checkpoint",
            serde_json::json!({ "p_user_id": user_id, "p_run_id": run_id }),
        )
        .await
    }

    async fn load_session_snapshot(
        &self,
        user_id: &str,
        session_id: &str,
    ) -> Result<Option<VersionedCheckpoint>, CloudError> {
        self.load(
            "load_runtime_session_snapshot",
            serde_json::json!({ "p_user_id": user_id, "p_session_id": session_id }),
        )
        .await
    }

    async fn load_memory_context(
        &self,
        user_id: &str,
        session_id: Option<&str>,
        query: &str,
    ) -> Result<DynamicContext, CloudError> {
        let response = self
            .rpc(
                "load_runtime_memory_context",
                None,
                &serde_json::json!({
                    "p_user_id": user_id,
                    "p_session_id": session_id,
                    "p_query": query,
                }),
            )
            .await?;
        if !response.status().is_success() {
            return Err(status_error(response.status()));
        }
        response.json().await.map_err(http_error)
    }
}

#[async_trait]
impl ArtifactUploader for SupabaseRestRepository {
    async fn upload(
        &self,
        user_id: &str,
        artifact: &ArtifactRef,
        bytes: Vec<u8>,
    ) -> Result<ArtifactRef, CloudError> {
        let object_name = artifact.sha256.clone().ok_or_else(|| CloudError {
            message: "artifact upload requires sha256 for idempotency".into(),
            retryable: false,
        })?;
        let actual_hash = sha256_hex(&bytes);
        if !object_name.eq_ignore_ascii_case(&actual_hash) {
            return Err(CloudError {
                message: format!(
                    "artifact sha256 mismatch: declared {object_name}, computed {actual_hash}"
                ),
                retryable: false,
            });
        }
        if artifact
            .size_bytes
            .is_some_and(|declared| declared != bytes.len() as u64)
        {
            return Err(CloudError {
                message: "artifact size does not match declared size_bytes".into(),
                retryable: false,
            });
        }
        let object_path = format!("{}/{}", safe_segment(user_id), safe_segment(&object_name));
        let response = self
            .client
            .post(format!(
                "{}/storage/v1/object/runtime-artifacts/{object_path}",
                self.base_url
            ))
            .header("apikey", &self.project_key)
            .bearer_auth(&self.access_token)
            .header("x-upsert", "false")
            .body(bytes)
            .send()
            .await
            .map_err(http_error)?;
        if !response.status().is_success() && response.status() != reqwest::StatusCode::CONFLICT {
            return Err(status_error(response.status()));
        }
        let mut uploaded = artifact.clone();
        uploaded.locator = format!("supabase://runtime-artifacts/{object_path}");
        Ok(uploaded)
    }
}

fn safe_segment(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => (byte as char).to_string(),
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    const INITIAL: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const ROUND: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    let mut padded = bytes.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    let mut state = INITIAL;
    for block in padded.chunks_exact(64) {
        let mut words = [0u32; 64];
        for (index, chunk) in block.chunks_exact(4).enumerate() {
            words[index] = u32::from_be_bytes(chunk.try_into().expect("four-byte SHA word"));
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }
        let mut work = state;
        for index in 0..64 {
            let sum1 =
                work[4].rotate_right(6) ^ work[4].rotate_right(11) ^ work[4].rotate_right(25);
            let choice = (work[4] & work[5]) ^ (!work[4] & work[6]);
            let temporary1 = work[7]
                .wrapping_add(sum1)
                .wrapping_add(choice)
                .wrapping_add(ROUND[index])
                .wrapping_add(words[index]);
            let sum0 =
                work[0].rotate_right(2) ^ work[0].rotate_right(13) ^ work[0].rotate_right(22);
            let majority = (work[0] & work[1]) ^ (work[0] & work[2]) ^ (work[1] & work[2]);
            let temporary2 = sum0.wrapping_add(majority);
            work = [
                temporary1.wrapping_add(temporary2),
                work[0],
                work[1],
                work[2],
                work[3].wrapping_add(temporary1),
                work[4],
                work[5],
                work[6],
            ];
        }
        for index in 0..8 {
            state[index] = state[index].wrapping_add(work[index]);
        }
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn http_error(error: impl std::fmt::Display) -> CloudError {
    CloudError {
        message: error.to_string(),
        retryable: true,
    }
}

fn local_error(error: impl std::fmt::Display) -> CloudError {
    CloudError {
        message: error.to_string(),
        retryable: false,
    }
}

fn status_error(status: reqwest::StatusCode) -> CloudError {
    CloudError {
        message: format!("Supabase returned HTTP {status}"),
        retryable: status.is_server_error() || status.as_u16() == 429,
    }
}

#[cfg(test)]
mod tests {
    use super::{safe_segment, sha256_hex};

    #[test]
    fn storage_segments_cannot_escape_the_user_prefix() {
        assert_eq!(safe_segment("../other/user"), "%2E%2E%2Fother%2Fuser");
        assert_eq!(safe_segment("safe-user_1"), "safe-user_1");
    }

    #[test]
    fn artifact_hash_uses_standard_sha256() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
