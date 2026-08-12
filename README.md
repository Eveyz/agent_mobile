# Agent Runtime

A provider-neutral, pure Rust agent runtime that can be embedded in iOS,
Android, desktop, or server hosts.

This repository is an extraction from the former Agverse product codebase,
not its next product release. The source point before extraction is preserved
by the `legacy-baseline` Git tag.

## What belongs here

- ReAct execution and model streaming
- Context assembly, token budgeting, and rolling compaction
- Tool scheduling, policy, approval, and structured outcomes
- Cancellation, steering, retry, and human input commands
- Ordered structured events and snapshot/resume

Product UI, accounts, session databases, artifact storage, device tools,
Supabase, Tauri, Flutter, shell/process access, MCP, skills, workflows, and
subagents are host adapters or product concerns and are not part of the main
loop.

## Workspace

| Crate | Responsibility |
| --- | --- |
| `agent-protocol` | Stable serializable cross-module and binding types |
| `agent-runtime` | Provider-neutral main loop and injected seams |
| `agent-provider-openai` | OpenAI-compatible HTTP/SSE transport |
| `agent-runtime-testkit` | Scripted model, fake tools/context, contract assertions |
| `agent-cloud-supabase` | Optional host-side durable events/checkpoints/artifacts/outbox |
| `agent-flutter-binding` | Stable C ABI and JSON boundary for Dart FFI |

The runtime has no default model, tools, filesystem, database, process, or
environment configuration. A host supplies `ModelTransport`, `ToolHost`,
`ContextProvider`, `ToolPolicy`, and typed `RuntimeConfig`; optional model
switch/recovery uses an injected `ModelTransportFactory`.

```rust,no_run
use agent_runtime::{AgentRuntime, RuntimeConfig};

# fn example(model: impl agent_runtime::ModelTransport + 'static,
#            config: RuntimeConfig) -> Result<(), agent_protocol::RuntimeError> {
let runtime = AgentRuntime::builder()
    .model(model)
    .config(config)
    .build()?;
# Ok(()) }
```

See [architecture](docs/architecture.md) and [migration](docs/migration.md).

## Quality gate

```bash
cargo fmt --check
cargo clippy --workspace --all-targets
cargo test --workspace
```

`agent-runtime` is additionally guarded against provider, filesystem,
environment, process, database, and product dependencies.

Run a complete offline example with:

```bash
cargo run -p agent-runtime-testkit --example mock_chat
```

The provider-only network example uses `OPENAI_API_KEY` plus optional
`OPENAI_BASE_URL` and `OPENAI_MODEL`:

```bash
cargo run -p agent-provider-openai --example openai_chat
```
