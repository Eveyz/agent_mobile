#![allow(deprecated)]
use crate::permission::{
    ApprovalChoice, ApprovalScope, PermissionDecision, PermissionPolicy, ToolPermissionPattern,
    WhitelistEntry,
};
use crate::runtime::ApprovalResolver;
use crate::runtime::input::{
    ClarificationAnswers, InputResolver, format_answers_for_model, parse_ask_user_args,
    validate_answers,
};
use crate::runtime::tool_scheduler::{DepGraph, SchedNode};
use crate::types::{AgentEvent, ToolCall, ToolExecutionMode};
use agent_protocol::{
    ToolDefinition, ToolInvocationContext, ToolOutcome, ToolOutcomeKind, ToolProgress,
};
use agent_runtime::ToolHost;
use futures::stream::{FuturesUnordered, StreamExt};
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

pub struct ToolOrchestrator<'a> {
    pub tool_host: &'a dyn ToolHost,
    pub tool_definitions: &'a [ToolDefinition],
    pub permission_policy: &'a mut PermissionPolicy,
    pub tool_execution_mode: ToolExecutionMode,
    pub cancel_token: CancellationToken,
    /// Distinguishes whole-Run cancellation from a turn-only steer.
    /// Callers without that distinction retain generic abort wording.
    pub lifetime_cancel: Option<CancellationToken>,
    /// Per-Run approval resolver. If `None`, falls back to the global map
    /// (for backward compat with the old Agent path).
    pub approval_resolver: Option<ApprovalResolver>,
    /// Per-Run clarification resolver for `ask_user`.
    pub input_resolver: Option<InputResolver>,
    pub session_id: Option<String>,
    pub prompt_id: Option<String>,
    pub run_id: Option<String>,
    pub working_dir: Option<String>,
}

impl<'a> ToolOrchestrator<'a> {
    fn cancellation_message(&self) -> &'static str {
        match self.lifetime_cancel.as_ref() {
            Some(token) if token.is_cancelled() => "Aborted",
            Some(_) => "Interrupted by user steer",
            None => "Aborted",
        }
    }

    #[tracing::instrument(skip_all, fields(tool_count = calls.len()))]
    pub async fn execute_tools<F>(&mut self, calls: &[ToolCall], on_event: &F) -> Vec<ToolOutcome>
    where
        F: Fn(AgentEvent, &str) + Send + Sync,
    {
        // If ask_user is in this batch, run it alone as a pre-work gate.
        // Other tools in the same model response are deferred with a clear
        // message so the agent re-issues them after clarification.
        if let Some(ask_idx) = calls.iter().position(|c| c.function.name == "ask_user") {
            let mut results = vec![
                tool_error_outcome(
                    "Deferred: ask_user must complete before other tools. \
                 Re-issue this tool on the next turn after clarification.",
                );
                calls.len()
            ];
            let ask_call = &calls[ask_idx];
            let args: Value =
                serde_json::from_str(&ask_call.function.arguments).unwrap_or_default();
            results[ask_idx] = self.execute_ask_user(ask_call, args, on_event).await;
            return results;
        }

        // Resolve execution mode (per-tool override wins)
        let mode = self.tool_execution_mode;

        // Always preflight sequentially for permission/approval.
        // This is the critical "before any tool body runs" window — UI should
        // already show tool_started once preflight finishes for that call.
        let preflight_t0 = Instant::now();
        tracing::info!(
            tool_count = calls.len(),
            tools = ?calls.iter().map(|c| &c.function.name).collect::<Vec<_>>(),
            "LATENCY: preflight begin"
        );
        let mut allowed: Vec<(usize, ToolCall, Value)> = Vec::new();
        // `None` = not yet completed. Must not use empty String as the sentinel:
        // successful tools (e.g. `mkdir`) often return "" and would be
        // misclassified as aborted.
        let mut results: Vec<Option<ToolOutcome>> = vec![None; calls.len()];
        let mut first_tool_started_logged = false;

        for (i, call) in calls.iter().enumerate() {
            let tool_preflight_t0 = Instant::now();
            let args: Value = serde_json::from_str(&call.function.arguments).unwrap_or_default();

            // Permission checks are deliberately provider/tool agnostic. The
            // runtime passes the opaque argument document to policy and never
            // interprets shell commands, filesystem paths, or network hosts.
            let perm_t0 = Instant::now();
            let capabilities = self
                .tool_definitions
                .iter()
                .find(|definition| definition.function.name == call.function.name)
                .map(|definition| definition.capabilities.as_slice())
                .unwrap_or_default();
            let decision = self.permission_policy.check_tool(
                &call.function.name,
                &call.function.arguments,
                capabilities,
            );
            let perm_check_ms = perm_t0.elapsed().as_millis() as u64;

            // debug: check itself is sync/cheap; keep for profiling, not prod noise.
            tracing::debug!(
                tool = %call.function.name,
                call_id = %call.id,
                decision = ?decision,
                check_ms = perm_check_ms,
                has_resolver = self.approval_resolver.is_some(),
                "LATENCY: permission check"
            );

            match decision {
                PermissionDecision::Deny(reason) => {
                    results[i] = Some(tool_error_outcome(format!("Permission denied: {reason}")));
                    continue;
                }
                PermissionDecision::Ask(_reason, prompt) => {
                    // Create oneshot channel for approval
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    let using_resolver = self.approval_resolver.is_some();
                    let approval_wait_t0 = Instant::now();
                    tracing::info!(
                        pid = %prompt.prompt_id,
                        tool = %prompt.tool_name,
                        call_id = %call.id,
                        has_resolver = using_resolver,
                        "LATENCY: approval wait begin"
                    );
                    if let Some(ref resolver) = self.approval_resolver {
                        resolver.insert(prompt.prompt_id.clone(), tx);
                    } else {
                        // Fallback: global map (old Agent path)
                        let pending_arc = crate::permission::pending_subagent_approvals();
                        let mut pending = pending_arc.lock();
                        pending.insert(
                            scoped_approval_key(self.run_id.as_deref(), &prompt.prompt_id),
                            tx,
                        );
                    }

                    // Emit approval event
                    on_event(
                        AgentEvent::ApprovalRequired {
                            prompt_id: prompt.prompt_id.clone(),
                            tool_name: prompt.tool_name.clone(),
                            tool_input: prompt.tool_input.clone(),
                            danger_level: format!("{:?}", prompt.danger_level),
                            explanation: prompt.explanation.clone(),
                        },
                        &call.id,
                    );

                    // Wait for user response, but also listen for cancellation so
                    // that an agent stuck on `ApprovalRequired` can be stopped
                    // instead of blocking forever.
                    let outcome: Result<ApprovalChoice, ()> = tokio::select! {
                        choice = rx => choice.map_err(|_| ()),
                        _ = self.cancel_token.cancelled() => Err(()),
                    };

                    tracing::info!(
                        tool = %call.function.name,
                        call_id = %call.id,
                        resolved = outcome.is_ok(),
                        wait_ms = approval_wait_t0.elapsed().as_millis() as u64,
                        "LATENCY: approval wait done"
                    );

                    match outcome {
                        Ok(choice) => {
                            on_event(
                                AgentEvent::ApprovalResolved {
                                    prompt_id: prompt.prompt_id.clone(),
                                    choice: format!("{choice:?}"),
                                },
                                &call.id,
                            );
                            match &choice {
                                ApprovalChoice::Deny | ApprovalChoice::DenyPersistent => {
                                    results[i] = Some(tool_error_outcome(format!(
                                        "Permission denied by user: tool '{}' was not approved",
                                        call.function.name
                                    )));

                                    // Add to blacklist if persistent deny
                                    if matches!(choice, ApprovalChoice::DenyPersistent) {
                                        self.permission_policy.add_rule(
                                            crate::permission::ConfigRule {
                                                pattern: scoped_pattern(&call.function.name),
                                                level: crate::permission::ApprovalLevel::Deny,
                                            },
                                        );
                                    }
                                    continue;
                                }
                                ApprovalChoice::AllowOnce => {
                                    // One-time allow — just proceed
                                }
                                ApprovalChoice::AllowSession => {
                                    // Add to session whitelist
                                    self.permission_policy.whitelist_mut().add(
                                        WhitelistEntry::new(
                                            scoped_pattern(&call.function.name),
                                            ApprovalScope::Session,
                                        ),
                                    );
                                }
                                ApprovalChoice::AllowFor(duration) => {
                                    let secs = duration.as_secs();
                                    let dur_str = if secs >= 3600 {
                                        format!("{}h", secs / 3600)
                                    } else if secs >= 60 {
                                        format!("{}m", secs / 60)
                                    } else {
                                        format!("{}s", secs)
                                    };
                                    self.permission_policy.whitelist_mut().add(
                                        WhitelistEntry::new(
                                            scoped_pattern(&call.function.name),
                                            ApprovalScope::Duration(dur_str),
                                        ),
                                    );
                                }
                                ApprovalChoice::AllowPersistent => {
                                    self.permission_policy.whitelist_mut().add(
                                        WhitelistEntry::new(
                                            scoped_pattern(&call.function.name),
                                            ApprovalScope::Persistent,
                                        ),
                                    );
                                }
                            }
                            // Clean up pending approval
                            if let Some(ref resolver) = self.approval_resolver {
                                resolver.remove(&prompt.prompt_id);
                            } else {
                                let pending_arc = crate::permission::pending_subagent_approvals();
                                let mut pending = pending_arc.lock();
                                pending.remove(&scoped_approval_key(
                                    self.run_id.as_deref(),
                                    &prompt.prompt_id,
                                ));
                            }
                        }
                        Err(_) => {
                            // Channel closed or run cancelled → deny and stop.
                            if let Some(ref resolver) = self.approval_resolver {
                                resolver.remove(&prompt.prompt_id);
                            } else {
                                let pending_arc = crate::permission::pending_subagent_approvals();
                                let mut pending = pending_arc.lock();
                                pending.remove(&scoped_approval_key(
                                    self.run_id.as_deref(),
                                    &prompt.prompt_id,
                                ));
                            }
                            if self.cancel_token.is_cancelled() {
                                results[i] =
                                    Some(tool_cancelled_outcome(self.cancellation_message()));
                            } else {
                                results[i] = Some(tool_error_outcome(format!(
                                    "Approval cancelled for tool '{}'",
                                    call.function.name
                                )));
                            }
                            continue;
                        }
                    }
                }
                PermissionDecision::Allow => {
                    // Allowed, no action needed
                }
            }

            let modified_args = args;
            let preflight_tool_ms = tool_preflight_t0.elapsed().as_millis() as u64;
            // First tool_started in the batch is the UI inflection point —
            // keep at info so prod can see "preflight → visible tool".
            if !first_tool_started_logged {
                first_tool_started_logged = true;
                tracing::info!(
                    tool = %call.function.name,
                    call_id = %call.id,
                    batch_index = i,
                    perm_ms = perm_check_ms,
                    preflight_tool_ms,
                    since_preflight_ms = preflight_t0.elapsed().as_millis() as u64,
                    args_chars = call.function.arguments.len(),
                    "LATENCY: first tool_started emit"
                );
            } else {
                tracing::debug!(
                    tool = %call.function.name,
                    call_id = %call.id,
                    batch_index = i,
                    perm_ms = perm_check_ms,
                    preflight_tool_ms,
                    args_chars = call.function.arguments.len(),
                    "LATENCY: tool_started emit"
                );
            }
            on_event(
                AgentEvent::ToolExecutionStart {
                    tool_call_id: call.id.clone(),
                    tool_name: call.function.name.clone(),
                    args: modified_args.clone(),
                },
                &call.id,
            );
            allowed.push((i, call.clone(), modified_args));
        }

        tracing::info!(
            allowed = allowed.len(),
            denied_or_skipped = calls.len().saturating_sub(allowed.len()),
            preflight_ms = preflight_t0.elapsed().as_millis() as u64,
            "LATENCY: preflight done"
        );

        if allowed.is_empty() {
            return finalize_tool_results(results);
        }

        // ── Execution stage: DAG-scheduled. ────────────────────────────────
        // We don't blindly parallelize (calls may mutate the same file) nor
        // blindly serialize (independent calls waste wall-clock). We build a
        // dependency graph keyed on the resources each call touches and run
        // topologically: calls with no outstanding predecessors run
        // concurrently on a FuturesUnordered, and each completion releases its
        // dependents. Sequential mode collapses to a linear chain.
        let mut nodes = Vec::with_capacity(allowed.len());
        for (idx, call, args) in &allowed {
            let context = self.invocation_context(&call.id);
            let hint = self
                .tool_host
                .scheduling_hint(call, &context)
                .await
                .unwrap_or_default();
            nodes.push(SchedNode {
                idx: *idx,
                tool_name: call.function.name.clone(),
                tool_call_id: call.id.clone(),
                args: args.clone(),
                writes: hint.writes,
                reads: hint.reads,
            });
        }
        let graph = DepGraph::build(&nodes, mode);

        let ready_count = graph.indegree.iter().filter(|&&d| d == 0).count();
        tracing::info!(
            allowed = nodes.len(),
            ready_now = ready_count,
            mode = ?mode,
            "LATENCY: tool bodies begin"
        );

        // Each in-flight future returns (node_idx, output), so completions map
        // straight back to the graph without a separate slot table.
        let mut indegree = graph.indegree.clone();
        let dependents = graph.dependents.clone();
        let mut in_flight: FuturesUnordered<_> = FuturesUnordered::new();

        // Seed: launch every node with indegree 0.
        for (node_idx, node) in nodes.iter().enumerate() {
            if self.cancel_token.is_cancelled() {
                results[node.idx] = Some(tool_cancelled_outcome(self.cancellation_message()));
                indegree[node_idx] = usize::MAX; // mark so we never launch
            } else if indegree[node_idx] == 0 {
                in_flight.push(self.run_node(node_idx, node, on_event));
            }
        }

        loop {
            if in_flight.is_empty() {
                break;
            }
            let (done_node_idx, output) = tokio::select! {
                Some((idx, res)) = in_flight.next() => (idx, res),
                _ = self.cancel_token.cancelled() => {
                    // On cancel, stop launching; remaining in-flight will be
                    // drained/aborted below.
                    break;
                }
            };
            results[nodes[done_node_idx].idx] = Some(output);

            // Release dependents whose predecessors are all done.
            for &dep in &dependents[done_node_idx] {
                if indegree[dep] > 0 && indegree[dep] != usize::MAX {
                    indegree[dep] -= 1;
                }
                if indegree[dep] == 0 && !self.cancel_token.is_cancelled() {
                    in_flight.push(self.run_node(dep, &nodes[dep], on_event));
                }
            }
        }

        // Anything still unfinished (cancelled mid-flight) is aborted.
        // Use `is_none()` — empty `Some("")` is a valid successful result.
        for node in nodes.iter() {
            if results[node.idx].is_none() {
                results[node.idx] = Some(tool_cancelled_outcome(self.cancellation_message()));
            }
        }

        finalize_tool_results(results)
    }

    /// Block on `ask_user`: emit InputRequested, await InputResolver.
    async fn execute_ask_user<F>(&self, call: &ToolCall, args: Value, on_event: &F) -> ToolOutcome
    where
        F: Fn(AgentEvent, &str) + Send + Sync,
    {
        let request = match parse_ask_user_args(&args) {
            Ok(r) => r,
            Err(e) => return tool_error_outcome(format!("Error: {e}")),
        };

        let Some(ref resolver) = self.input_resolver else {
            return tool_error_outcome(
                "Error: ask_user requires a live input channel (not available in this context). \
                 Ask clarifying questions in your next assistant message instead.",
            );
        };

        on_event(
            AgentEvent::ToolExecutionStart {
                tool_call_id: call.id.clone(),
                tool_name: call.function.name.clone(),
                args: args.clone(),
            },
            &call.id,
        );

        let (tx, rx) = tokio::sync::oneshot::channel::<ClarificationAnswers>();
        resolver.insert(request.prompt_id.clone(), tx);

        let ask_wait_t0 = Instant::now();
        tracing::info!(
            call_id = %call.id,
            prompt_id = %request.prompt_id,
            question_count = request.questions.len(),
            "LATENCY: ask_user wait begin"
        );

        on_event(
            AgentEvent::InputRequested {
                prompt_id: request.prompt_id.clone(),
                title: request.title.clone(),
                questions: request.questions.clone(),
            },
            &call.id,
        );

        let outcome: Result<ClarificationAnswers, ()> = tokio::select! {
            answers = rx => answers.map_err(|_| ()),
            _ = self.cancel_token.cancelled() => Err(()),
        };

        tracing::info!(
            call_id = %call.id,
            prompt_id = %request.prompt_id,
            resolved = outcome.is_ok(),
            wait_ms = ask_wait_t0.elapsed().as_millis() as u64,
            "LATENCY: ask_user wait done"
        );

        resolver.remove(&request.prompt_id);

        match outcome {
            Ok(answers) => match validate_answers(&request, &answers) {
                Ok(cleaned) => tool_success_outcome(format_answers_for_model(&request, &cleaned)),
                Err(e) => tool_error_outcome(format!("Error: invalid clarification answers: {e}")),
            },
            Err(_) => {
                if self.cancel_token.is_cancelled() {
                    tool_cancelled_outcome(self.cancellation_message())
                } else {
                    tool_error_outcome(
                        "Error: clarification cancelled — no answers received from the user.",
                    )
                }
            }
        }
    }

    /// Run one scheduled node to completion, respecting cancellation. Returns
    /// `(node_idx, output)` so the scheduler can fan completions back to the
    /// right slot without a separate index map.
    async fn run_node<F>(
        &self,
        node_idx: usize,
        node: &SchedNode,
        on_event: &F,
    ) -> (usize, ToolOutcome)
    where
        F: Fn(AgentEvent, &str) + Send + Sync,
    {
        let cancel = self.cancel_token.clone();
        let out = tokio::select! {
            biased;
            _ = self.cancel_token.cancelled() => tool_cancelled_outcome(self.cancellation_message()),
            res = self.execute_single_tool(
                &node.tool_name,
                &node.tool_call_id,
                node.args.clone(),
                cancel,
                on_event,
            ) => res,
        };
        (node_idx, out)
    }

    #[tracing::instrument(skip_all, fields(tool = %tool_name, id = %tool_call_id))]
    async fn execute_single_tool<F>(
        &self,
        tool_name: &str,
        tool_call_id: &str,
        args: serde_json::Value,
        cancel_token: CancellationToken,
        on_event: &F,
    ) -> ToolOutcome
    where
        F: Fn(AgentEvent, &str) + Send + Sync,
    {
        let body_t0 = Instant::now();
        tracing::debug!(
            tool = %tool_name,
            call_id = %tool_call_id,
            "LATENCY: tool body begin"
        );

        // Create event channel for tools that emit structured events (e.g. subagent) and streaming updates.
        let (progress_tx, mut progress_rx) = tokio::sync::mpsc::unbounded_channel();
        let progress_cancel = cancel_token.clone();
        let progress: Arc<dyn Fn(ToolProgress) + Send + Sync> = Arc::new(move |progress| {
            if !progress_cancel.is_cancelled() {
                let _ = progress_tx.send(progress);
            }
        });
        let call = ToolCall {
            id: tool_call_id.to_string(),
            call_type: "function".into(),
            function: crate::types::FunctionCall {
                name: tool_name.to_string(),
                arguments: args.to_string(),
            },
        };
        let context = self.invocation_context(tool_call_id);
        let tool_fut = self.tool_host.invoke_with_progress(call, context, progress);
        let progress_call_id = tool_call_id.to_string();
        let progress_tool_name = tool_name.to_string();
        let drain_fut = async {
            while let Some(progress) = progress_rx.recv().await {
                if let Some(content) = progress.content {
                    on_event(
                        AgentEvent::ToolExecutionUpdate {
                            tool_call_id: progress_call_id.clone(),
                            tool_name: progress_tool_name.clone(),
                            partial_result: content,
                        },
                        &progress_call_id,
                    );
                }
            }
        };

        let result = tokio::select! {
            res = async { tokio::join!(tool_fut, drain_fut) } => res.0,
            _ = cancel_token.cancelled() => {
                Err(agent_protocol::RuntimeError {
                    code: agent_protocol::ErrorCode::Cancelled,
                    message: "tool execution was cancelled by the user".into(),
                    retryable: false,
                    details: Default::default(),
                })
            }
        };

        let body_ms = body_t0.elapsed().as_millis() as u64;
        match result {
            Ok(outcome) => {
                tracing::debug!(
                    tool = %tool_name,
                    call_id = %tool_call_id,
                    body_ms,
                    ok = true,
                    "LATENCY: tool body done"
                );
                outcome
            }
            Err(e) => {
                tracing::debug!(
                    tool = %tool_name,
                    call_id = %tool_call_id,
                    body_ms,
                    ok = false,
                    "LATENCY: tool body done"
                );
                tool_error_outcome(format!("Error executing tool '{tool_name}': {e}"))
            }
        }
    }

    fn invocation_context(&self, tool_call_id: &str) -> ToolInvocationContext {
        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert("_parent_call_id".into(), Value::String(tool_call_id.into()));
        if let Some(prompt_id) = &self.prompt_id {
            metadata.insert("_prompt_id".into(), Value::String(prompt_id.clone()));
        }
        if let Some(working_dir) = &self.working_dir {
            metadata.insert("_working_dir".into(), Value::String(working_dir.clone()));
        }
        ToolInvocationContext {
            run_id: self.run_id.clone(),
            session_id: self.session_id.clone(),
            metadata,
        }
    }
}

/// Convert optional result slots to concrete strings. Remaining `None` slots
/// (should not happen after the unfinished-abort pass) become a generic abort.
fn finalize_tool_results(results: Vec<Option<ToolOutcome>>) -> Vec<ToolOutcome> {
    results
        .into_iter()
        .map(|result| result.unwrap_or_else(|| tool_cancelled_outcome("Aborted")))
        .collect()
}

fn tool_success_outcome(content: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        kind: ToolOutcomeKind::Success,
        content: content.into(),
        artifacts: Vec::new(),
        metadata: Default::default(),
    }
}

fn tool_error_outcome(content: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        kind: ToolOutcomeKind::Error,
        content: content.into(),
        artifacts: Vec::new(),
        metadata: Default::default(),
    }
}

fn tool_cancelled_outcome(content: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        kind: ToolOutcomeKind::Cancelled,
        content: content.into(),
        artifacts: Vec::new(),
        metadata: Default::default(),
    }
}

fn scoped_pattern(tool_name: &str) -> ToolPermissionPattern {
    ToolPermissionPattern::simple(tool_name)
}

fn scoped_approval_key(run_id: Option<&str>, prompt_id: &str) -> String {
    match run_id {
        Some(run_id) => format!("{run_id}:{prompt_id}"),
        None => prompt_id.to_string(),
    }
}

#[cfg(test)]
mod scope_tests {
    use super::*;

    #[test]
    fn scopes_subagent_approval_waiters_to_the_parent_run() {
        assert_eq!(
            scoped_approval_key(Some("run-a"), "prompt-1"),
            "run-a:prompt-1"
        );
        assert_ne!(
            scoped_approval_key(Some("run-a"), "prompt-1"),
            scoped_approval_key(Some("run-b"), "prompt-1")
        );
    }
}

#[cfg(test)]
mod empty_success_tests {
    use super::*;
    use crate::permission::{PermissionMode, PermissionPolicy};
    use crate::tools::{Tool, ToolRegistry};
    use crate::types::{FunctionCall, ToolCall, ToolExecutionMode};
    use async_trait::async_trait;
    use serde_json::{Value, json};

    fn legacy_host(registry: &ToolRegistry) -> crate::tool_host::BorrowedLegacyToolHost<'_> {
        crate::tool_host::BorrowedLegacyToolHost::new(registry)
    }

    /// Tool that succeeds with an empty string — same shape as `mkdir` / `true`.
    struct SilentOkTool;
    struct SlowTool;

    #[async_trait]
    impl Tool for SilentOkTool {
        fn name(&self) -> &str {
            "silent_ok"
        }

        fn description(&self) -> &str {
            "returns empty success"
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object", "properties": {}})
        }

        async fn execute(&self, _args: Value) -> anyhow::Result<String> {
            Ok(String::new())
        }
    }

    #[async_trait]
    impl Tool for SlowTool {
        fn name(&self) -> &str {
            "slow"
        }

        fn description(&self) -> &str {
            "waits until cancelled"
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object", "properties": {}})
        }

        async fn execute(&self, _args: Value) -> anyhow::Result<String> {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            Ok("finished".to_string())
        }
    }

    #[tokio::test]
    async fn empty_successful_tool_result_is_not_marked_aborted() {
        let mut registry = ToolRegistry::new();
        registry.register(Box::new(SilentOkTool));

        let mut policy = PermissionPolicy::with_builtin_defaults().with_mode(PermissionMode::Yolo);
        let host = legacy_host(&registry);
        let definitions = registry.tool_definitions();
        let mut orchestrator = ToolOrchestrator {
            tool_host: &host,
            tool_definitions: &definitions,
            permission_policy: &mut policy,
            tool_execution_mode: ToolExecutionMode::Parallel,
            cancel_token: CancellationToken::new(),
            lifetime_cancel: None,
            approval_resolver: None,
            input_resolver: None,
            session_id: None,
            prompt_id: None,
            run_id: None,
            working_dir: None,
        };

        let calls = vec![ToolCall {
            id: "call-1".into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "silent_ok".into(),
                arguments: "{}".into(),
            },
        }];

        let results = orchestrator.execute_tools(&calls, &|_, _| {}).await;
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].content, "",
            "empty success must stay empty, not become Aborted"
        );
        assert!(
            matches!(results[0].kind, ToolOutcomeKind::Success),
            "empty success must not be treated as an error"
        );
    }

    #[tokio::test]
    async fn cancelled_unfinished_tool_is_still_aborted() {
        let mut registry = ToolRegistry::new();
        registry.register(Box::new(SilentOkTool));

        let cancel = CancellationToken::new();
        cancel.cancel();

        let mut policy = PermissionPolicy::with_builtin_defaults().with_mode(PermissionMode::Yolo);
        let host = legacy_host(&registry);
        let definitions = registry.tool_definitions();
        let mut orchestrator = ToolOrchestrator {
            tool_host: &host,
            tool_definitions: &definitions,
            permission_policy: &mut policy,
            tool_execution_mode: ToolExecutionMode::Parallel,
            cancel_token: cancel,
            lifetime_cancel: None,
            approval_resolver: None,
            input_resolver: None,
            session_id: None,
            prompt_id: None,
            run_id: None,
            working_dir: None,
        };

        let calls = vec![ToolCall {
            id: "call-1".into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "silent_ok".into(),
                arguments: "{}".into(),
            },
        }];

        let results = orchestrator.execute_tools(&calls, &|_, _| {}).await;
        assert_eq!(results[0].content, "Aborted");
        assert_eq!(results[0].kind, ToolOutcomeKind::Cancelled);
    }

    #[tokio::test]
    async fn in_flight_generic_cancel_is_not_mislabeled_as_a_steer() {
        let mut registry = ToolRegistry::new();
        registry.register(Box::new(SlowTool));

        let cancel = CancellationToken::new();
        let cancel_soon = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            cancel_soon.cancel();
        });

        let mut policy = PermissionPolicy::with_builtin_defaults().with_mode(PermissionMode::Yolo);
        let host = legacy_host(&registry);
        let definitions = registry.tool_definitions();
        let mut orchestrator = ToolOrchestrator {
            tool_host: &host,
            tool_definitions: &definitions,
            permission_policy: &mut policy,
            tool_execution_mode: ToolExecutionMode::Parallel,
            cancel_token: cancel,
            lifetime_cancel: None,
            approval_resolver: None,
            input_resolver: None,
            session_id: None,
            prompt_id: None,
            run_id: None,
            working_dir: None,
        };
        let calls = vec![ToolCall {
            id: "call-slow".into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: "slow".into(),
                arguments: "{}".into(),
            },
        }];

        let results = orchestrator.execute_tools(&calls, &|_, _| {}).await;

        assert_eq!(results[0].content, "Aborted");
        assert_eq!(results[0].kind, ToolOutcomeKind::Cancelled);
    }
}
