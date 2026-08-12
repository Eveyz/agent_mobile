# Flutter binding boundary

This crate exports a stable C ABI for Dart FFI. It exposes only UTF-8 JSON,
opaque binding handles, and opaque run IDs for:

- `initialize`
- `start` / `resume`
- `command`
- `next_event`
- `snapshot`
- `close_run`
- `shutdown`

`agent_flutter_initialize` accepts OpenAI-compatible BYOK endpoint/model JSON;
all returned strings must be released with `agent_flutter_string_free`.
Consumers that receive `event_sequence_gap` recover from `snapshot`.

The higher-level Rust facade remains injectable for custom model/tool/context
composition. Generated Dart wrappers and product lifecycle code stay outside
this repository.
