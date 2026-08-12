# Architecture

The host owns product coordination and persistence. The runtime receives an
initial history or checkpoint and produces structured events and a complete
snapshot; it never writes either one.

```mermaid
flowchart TB
    Host["Flutter / Server / Other Host"] --> Coordinator["Host Coordinator"]
    Coordinator --> Runtime["agent-runtime"]
    Runtime --> Protocol["agent-protocol"]
    Runtime --> Provider["ModelTransport Adapter"]
    Runtime --> Tools["ToolHost Adapter"]
    Runtime --> Context["ContextProvider Adapter"]
    Coordinator --> Persistence["Optional Persistence Adapter"]
```

## Stable seams

- `ModelTransport` turns a typed request into a cancellable event stream.
- `ToolHost` supplies a catalog, opaque scheduling hints, and structured tool
  outcomes. Runtime policy sees only host-declared generic capabilities.
- `ContextProvider` supplies dynamic product context without teaching the
  runtime about memory, skills, devices, or workspaces.
- `RuntimeEvent` carries transient streaming updates and durable recovery
  points. `RunSnapshot` is the host-persistable checkpoint.

`AgentRuntime` owns immutable baseline dependencies; each worker has a private
dependency selection so model recovery/switching never mutates other runs.
Each `RunHandle` exposes only an
event subscription, commands, cancellation, identity, and snapshot access.
Dropping the last handle cancels its worker.

Tool batches run in the host-selected sequential or parallel mode. Parallel
execution is limited by opaque read/write keys returned by `ToolHost`; the
runtime never interprets paths, commands, or device resources. Pending
approval, clarification, and completed tool outcomes are checkpointed so a
restart can resume without repeating tool side effects.

Snapshots also carry the active typed model settings, opaque reasoning state,
catalog-bound approved-run policy state, pending steering, active-turn marker,
and monotonic sequence. A host that enables model switching supplies
`ModelTransportFactory`, allowing resume to rebuild the selected provider
without the runtime knowing its wire format. `resume_checkpoint` continues an
interrupted turn without appending a duplicate user message; `resume` appends
an explicit new host input.

## Persistence boundary

A coordinator should persist durable events by `(run_id, sequence)` and save a
snapshot when it sees `CheckpointUpdated`. Token deltas and other transient
progress must never wait for network or disk writes. A terminal event is
emitted only after the final checkpoint.

`agent-cloud-supabase` provides an optional crash-durable file outbox and a
REST composition layer. Its project key and user access token are separate so
mobile clients preserve RLS identity; service-role credentials never belong in
a client. Terminal event and checkpoint finalization share one idempotent
operation.
