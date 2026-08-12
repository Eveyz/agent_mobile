# Agent Runtime Extraction Plan

Last updated: 2026-08-12

## Objective

Extract an embeddable pure Rust agent runtime from the legacy Agverse product.
The runtime owns agent execution but not UI, accounts, session persistence,
artifact storage, provider configuration, or device-specific tools.

## Governing sequence

1. Freeze and test the legacy behavior.
2. Establish `agent-protocol` as the serializable boundary.
3. Make the run loop depend on `ModelTransport`, `ToolHost`, and
   `ContextProvider`.
4. Emit events and snapshots instead of persisting from the main loop.
5. Delete legacy product modules only after they become leaf dependencies.
6. Slim dependencies and add mobile cross-compilation checks.
7. Add Supabase and Flutter only as outer adapters after runtime stabilization.

## Active slice

- [x] Record the legacy source with the `legacy-baseline` tag.
- [x] Establish formatting, lint, and test CI.
- [ ] Add public main-loop contract coverage.
- [x] Extract serializable protocol data with legacy re-exports.
- [x] Add the stable runtime command/event/state protocol.
- [x] Introduce typed public errors.
- [x] Introduce opaque `ArtifactRef`.
- [x] Define `ModelTransport` and route Run streaming, compaction, retry, and
  model switching through the injected seam via a legacy adapter.
- [x] Extract provider HTTP and SSE implementations into
  `agent-provider-openai`.
- [x] Move API-key environment resolution to the provider adapter; runtime
  requests and settings remain typed values.
- [x] Define `ToolHost` and route runtime tool catalog/invocation through it.
- [x] Standardize structured tool outcomes and generic capability metadata.
- [x] Start runtime runs with an empty tool host; legacy product surfaces opt in
  to their default tool registry.
- [x] Remove shell/path/host analysis and execution hooks from runtime tool
  orchestration.
- [x] Define `ContextProvider` and collapse product context into a single
  `dynamic_context` segment.
- [x] Remove Run's direct memory/skill refresh path and todo-based Final gate.

## Required checks

Every green commit must pass:

```text
cargo fmt --check
cargo clippy --workspace
cargo test --workspace
```

The pre-extraction baseline had two known environment constraints in the Codex
sandbox: tests that bind local sockets or perform restricted filesystem calls
fail with `Operation not permitted`. Those tests must be run with the required
system permissions rather than weakened or skipped.
