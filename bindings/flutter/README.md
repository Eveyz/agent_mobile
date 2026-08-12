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
Slow consumers receive a typed `{ "stream": "gap" }` payload containing
`skipped` and the recovery `snapshot`; consuming token deltas never blocks the
runtime. Normal items are `{ "stream": "event", "envelope": ... }`.
Pass JSON `null` as `input_json` to `agent_flutter_resume` when continuing an
interrupted checkpoint without appending a new user message.

The higher-level Rust facade remains injectable for custom model/tool/context
composition. Generated Dart wrappers and product lifecycle code stay outside
this repository.
