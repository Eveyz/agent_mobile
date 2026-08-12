# Migration

The extraction was performed seam-first:

1. Freeze the legacy baseline and establish contract tests.
2. Move stable serializable types into `agent-protocol`.
3. Inject model, tool, and context boundaries into the main loop.
4. Replace session and event-log writes with events and snapshots.
5. Move the provider wire implementation to `agent-provider-openai`.
6. Remove the legacy product, coding tools, persistence, and background
   surfaces once they became leaves.
7. Add mobile cross-compilation, dependency-purity gates, and offline examples.
8. Compose optional Supabase/outbox and Flutter C-ABI adapters outside the
   runtime.

The removed sources remain available at the `legacy-baseline` tag. New product
features should compose the runtime from outside:

- persistence consumes durable events and snapshots;
- artifact storage resolves opaque `ArtifactRef` locators;
- device, shell, MCP, and remote tools implement `ToolHost`;
- memory, profile, and skills implement `ContextProvider`;
- Flutter or other bindings translate only `agent-protocol` types.

Do not add product-specific fallback behavior to `agent-runtime`. If a feature
requires I/O or knows what platform is running, it belongs in a host adapter.
