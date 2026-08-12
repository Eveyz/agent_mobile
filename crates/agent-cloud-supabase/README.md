# Supabase adapter

This optional host adapter consumes durable `RuntimeEvent` values and
`RunSnapshot` checkpoints. It never runs inside `agent-runtime`.

The REST implementation expects host-owned RPCs named:

- `apply_runtime_operations` for an atomic batch of idempotent outbox entries;
- `append_runtime_event` for a single `(run_id, sequence)` event;
- `save_runtime_checkpoint` with optimistic `expected_version`;
- `register_runtime_artifact`;
- `finalize_runtime_run` for terminal event + checkpoint atomic commit;
- `load_runtime_checkpoint` and `load_runtime_session_snapshot`.
- `load_runtime_memory_context` for optional host-injected dynamic context.

The database must enforce uniqueness for `(user_id, run_id, sequence)` and
`(user_id, idempotency_key)`. `InMemoryOutbox` is deterministic test storage;
`FileOutbox` is the crash-durable host-path implementation. Call
`drain_ready` before background/exit; retry-delayed entries remain isolated by
`user_id` for the next launch.

Artifact bytes travel inside the durable operation and are uploaded through
the separate `ArtifactUploader` seam before their opaque locator is registered.
The REST adapter separates the Supabase project key from the signed-in user's
access token so RLS receives the correct identity; never pass a service-role
secret to a mobile client.
