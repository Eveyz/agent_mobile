#!/usr/bin/env bash
set -euo pipefail

runtime_source="crates/agent-runtime/src"
forbidden_source='std::fs|std::process|tokio::process|std::env|current_dir|home_dir|rusqlite|dirs::|supabase|tauri|flutter'
if rg -n -i "$forbidden_source" "$runtime_source" --glob '*.rs'; then
  echo "agent-runtime contains a forbidden platform/product reference" >&2
  exit 1
fi

forbidden_deps='(^|[[:space:]])(reqwest|rusqlite|tantivy|fastembed|dirs)([[:space:]]|$)'
if cargo tree -p agent-runtime -e normal --prefix none | rg -n "$forbidden_deps"; then
  echo "agent-runtime dependency tree contains a forbidden dependency" >&2
  exit 1
fi
