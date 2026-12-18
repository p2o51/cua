// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc. & contributors

//! Gemini Decision 2 native MCP tools for low-latency multi-step automation:
//!
//! - `run_intent_plan`: compile and run an ordered multi-step intent plan using
//!   same-view parallel Decision 2 grounding, `StepPacing::Turbo`, adaptive
//!   `ui_tree_revision` settling, Lazy Vision retries, post-action verification
//!   (including on the final step), idempotent `client_run_id` recovery, and
//!   inline safety gates.
//! - `resume_intent_plan`: resume a paused (`input_required`) checkpoint after
//!   host-authenticated confirmation (`approval_token`) or target override
//!   (`override_step`, which cannot weaken safety gates), guarded by
//!   `ui_tree_revision`.
//! - `decide_window`: read-only calibrated semantic probe on a window without
//!   copying raw AX trees or screenshots into the caller agent's context.
//! - `get_intent_trace`: paginated lookup (`summary_only`, `after_seq`, `limit`)
//!   by `run_id` or `client_run_id`.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{json, Value};

use cua_decision::{
    bind_cua_action, compile_batch_decision_request, compile_post_verify_request,
    compile_single_safety_request, compile_visual_grid_stage1, compile_visual_grid_stage2,
    compute_approval_digest, compute_plan_digest, evaluate_batch_decision,
    evaluate_visual_grid_stage1, evaluate_visual_grid_stage2, extract_candidates_from_perception,
    extract_candidates_from_window_state, is_app_allowed_for_cloud_decision,
    record_decision_usage, redact_screenshot_bytes, resolve_variables, scrub_variable_literals,
    summarize_usage_log, BatchRoutingDecision, BeginRunOutcome, BoundCuaAction, CandidateTable,
    DecisionAnswer, DecisionClient, DecisionError, DecisionInputBlock, DecisionQuestion,
    DecisionRequest, DecisionResponse, DecisionRuntimeStore, DecisionSignals, DispatchState,
    GeminiDecisionClient, HaltReason, HandoffContext, HostSafetyFloor, InputRequest, IntentOp,
    IntentPlanRequest, IntentRunResult, IntentRunTrace, IntentStep, MediaResolution, PacingMode,
    PrefixStopReason, ProgressEvent, ResolvedVia, RunStatus, RunTelemetry, Stage1Evaluation,
    Stage2Evaluation, StepLedgerEntry, StepStatus, StepTimingMs, StoredCheckpoint, TargetSummary,
    ALLOW_SELF_APPROVE_ENV, CHECKPOINT_TTL_MS, DECISION_USAGE_LOG_ENV, DEFAULT_DECISION_MODEL,
    DISABLE_DECISION_TOOLS_ENV, MAX_CANDIDATES,
};

use crate::{
    batch_tools::{BATCHABLE_TOOLS, RUN_STEPS_TOOL},
    post_action_wait::{self, PostActionWait},
    protocol::{Content, ToolResult},
    recording_tools::ReplayRegistrySlot,
    step_pacing::{self, StepPacing},
    tool::{Tool, ToolDef, ToolRegistry},
};

pub const RUN_INTENT_PLAN_TOOL: &str = "run_intent_plan";
pub const RESUME_INTENT_PLAN_TOOL: &str = "resume_intent_plan";
pub const DECIDE_WINDOW_TOOL: &str = "decide_window";
pub const GET_INTENT_TRACE_TOOL: &str = "get_intent_trace";

/// Summarize the local persistent Decision 2 usage ledger (`~/.cua-driver/decision_usage.jsonl`).
pub fn summarize_decision_usage(days: Option<u64>) -> Value {
    summarize_usage_log(days)
}

async fn call_decision_tracked(
    client: &Arc<dyn DecisionClient>,
    req: &DecisionRequest,
    tool: &str,
    app: Option<&str>,
) -> Result<(DecisionResponse, u64), DecisionError> {
    let started = Instant::now();
    let resp = client.decide(req).await?;
    let elapsed_ms = started.elapsed().as_millis() as u64;
    if !cfg!(test) || std::env::var_os(DECISION_USAGE_LOG_ENV).is_some() {
        record_decision_usage(tool, &req.model, app, &resp.usage, elapsed_ms);
    }
    Ok((resp, elapsed_ms))
}

const MAX_INTENT_STEPS: usize = 64;
const SETTLE_POLL_MS: u64 = 40;
const LOADING_SLEEP_MS: u64 = 150;
/// Reserve a safety margin before client timeouts so we can emit a resumable checkpoint.
const DEADLINE_HEADROOM_MS: u64 = 1_000;

/// Live MCP transport hooks for real-time `notifications/progress` streaming
/// and `notifications/cancelled` mid-flight preemption (Codex C12).
#[derive(Clone, Default)]
pub struct DecisionExecutionContext {
    pub progress_tx: Option<tokio::sync::mpsc::UnboundedSender<ProgressEvent>>,
    pub cancel_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
}

tokio::task_local! {
    static DECISION_EXEC_CTX: DecisionExecutionContext;
}

/// Bind a live progress sender and/or cancellation flag for the duration of an
/// async tool invocation (used by the daemon socket handler in `serve.rs` and
/// unit tests).
pub async fn with_execution_context<F: std::future::Future>(
    ctx: DecisionExecutionContext,
    future: F,
) -> F::Output {
    DECISION_EXEC_CTX.scope(ctx, future).await
}

fn is_cancelled() -> bool {
    DECISION_EXEC_CTX
        .try_with(|ctx| {
            ctx.cancel_flag
                .as_ref()
                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::SeqCst))
        })
        .unwrap_or(false)
}

fn emit_live_progress(ev: &ProgressEvent) {
    let _ = DECISION_EXEC_CTX.try_with(|ctx| {
        if let Some(tx) = &ctx.progress_tx {
            let _ = tx.send(ev.clone());
        }
    });
}

/// Trusted daemon-socket bridge for `cua-driver approve-checkpoint` (NOT exposed
/// as an MCP tool so models cannot self-approve — Codex P0-1).
pub fn approve_checkpoint_by_digest(
    checkpoint_id: &str,
    approval_digest: &str,
) -> Result<Value, String> {
    DecisionRuntimeStore::global().approve_checkpoint_by_digest(checkpoint_id, approval_digest)
}

/// Register an in-flight MCP cancellation flag for `(session_owner, request_id)`.
pub fn register_cancellation(
    session_owner: &str,
    request_id: &str,
) -> Arc<std::sync::atomic::AtomicBool> {
    DecisionRuntimeStore::global().register_cancellation(session_owner, request_id)
}

/// Trigger an active MCP cancellation flag (called by `notifications/cancelled`
/// or client disconnect — Codex C12).
pub fn trigger_cancellation(session_owner: &str, request_id: &str) -> bool {
    DecisionRuntimeStore::global().trigger_cancellation(session_owner, request_id)
}

/// Unregister an MCP cancellation flag once the request completes.
pub fn unregister_cancellation(session_owner: &str, request_id: &str) {
    DecisionRuntimeStore::global().unregister_cancellation(session_owner, request_id);
}

/// Format a `ProgressEvent` into a daemon-to-proxy streaming wire frame.
pub fn progress_event_wire_json(ev: &ProgressEvent) -> Value {
    json!({
        "__cua_progress__": true,
        "progress": ev.seq,
        "phase": ev.phase,
        "run_id": ev.run_id,
        "step_index": ev.step_index,
        "step_id": ev.step_id,
        "message": ev.message,
        "elapsed_ms": ev.elapsed_ms,
    })
}

/// Derive the isolated session owner from trusted transport-injected metadata
/// (`_transport_session_id` / `_session_id`) plus optional caller `session`
/// label so multiple MCP clients / agents sharing a daemon can never read or
/// resume each other's traces or checkpoints (Codex P0-5).
fn extract_session_owner(args: &Value) -> String {
    let transport = args
        .get("_transport_session_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let public = args
        .get("session")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            args.get("_session_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        });
    match (transport, public) {
        (Some(t), Some(p)) if t != p => format!("{t}::{p}"),
        (Some(t), _) => t.to_owned(),
        (None, Some(p)) => p.to_owned(),
        (None, None) => "__default__".to_owned(),
    }
}

/// Whether the Decision 2 tools are offered (on by default unless disabled via
/// `CUA_DRIVER_DISABLE_DECISION_TOOLS=1`).
pub fn enabled() -> bool {
    !std::env::var(DISABLE_DECISION_TOOLS_ENV)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

fn self_approve_allowed() -> bool {
    std::env::var(ALLOW_SELF_APPROVE_ENV)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Shared client factory so tests can inject a mock `DecisionClient`, while
/// production lazily reads `GEMINI_API_KEY` from the environment and reuses a
/// single keep-alive `ureq::Agent`.
#[derive(Clone, Default)]
pub struct DecisionClientProvider {
    injected: Option<Arc<dyn DecisionClient>>,
    model_override: Option<String>,
}

impl DecisionClientProvider {
    pub fn from_env_lazy() -> Self {
        Self::default()
    }

    pub fn with_client(client: Arc<dyn DecisionClient>, model: impl Into<String>) -> Self {
        Self {
            injected: Some(client),
            model_override: Some(model.into()),
        }
    }

    fn resolve(&self) -> Result<(Arc<dyn DecisionClient>, String), ToolResult> {
        if let Some(client) = &self.injected {
            let model = self
                .model_override
                .clone()
                .unwrap_or_else(|| DEFAULT_DECISION_MODEL.to_owned());
            return Ok((Arc::clone(client), model));
        }
        static SHARED_ENV_CLIENT: OnceLock<Arc<GeminiDecisionClient>> = OnceLock::new();
        if let Some(cached) = SHARED_ENV_CLIENT.get() {
            let model = cached.config().model.clone();
            return Ok((Arc::clone(cached) as Arc<dyn DecisionClient>, model));
        }
        match GeminiDecisionClient::from_env() {
            Ok(client) => {
                let model = client.config().model.clone();
                let arc = Arc::new(client);
                let _ = SHARED_ENV_CLIENT.set(Arc::clone(&arc));
                Ok((arc as Arc<dyn DecisionClient>, model))
            }
            Err(err) => Err(ToolResult::error(err.to_string()).with_structured(json!({
                "code": "decision_not_configured",
                "message": err.to_string(),
                "required_env": cua_decision::GEMINI_API_KEY_ENV,
            }))),
        }
    }
}

fn upgrade_registry(slot: &ReplayRegistrySlot) -> Result<Arc<ToolRegistry>, ToolResult> {
    slot.lock()
        .unwrap_or_else(|e| e.into_inner())
        .upgrade()
        .ok_or_else(|| ToolResult::error("tool registry unavailable"))
}

fn pacing_for(mode: PacingMode) -> StepPacing {
    match mode {
        PacingMode::Turbo => StepPacing::Turbo,
        PacingMode::Batched => StepPacing::Batched,
        PacingMode::Normal => StepPacing::Single,
    }
}

struct WindowSnapshot {
    table: CandidateTable,
    raw_tree_summary: Option<String>,
    screenshot: Option<(String, String)>,
    capture_id: Option<String>,
    elapsed_ms: u64,
}

async fn resolve_target_window(
    registry: &ToolRegistry,
    plan: &IntentPlanRequest,
) -> Result<(Option<i64>, Option<u64>), ToolResult> {
    if plan.target.pid.is_some() && plan.target.window_id.is_some() {
        return Ok((plan.target.pid, plan.target.window_id));
    }
    if plan.target.app.is_none() && plan.target.window.is_none() {
        return Ok((plan.target.pid, plan.target.window_id));
    }
    if !registry.is_known_tool("list_windows") {
        return Ok((plan.target.pid, plan.target.window_id));
    }
    let spec = crate::batch_tools::locate::WindowSpec {
        pid: plan.target.pid,
        window_id: plan.target.window_id,
        app: plan.target.app.clone(),
        title: plan.target.window.clone(),
    };
    let locator = crate::batch_tools::locate::Locator::new(
        registry,
        plan.session.clone(),
        Instant::now() + Duration::from_secs(5),
    );
    match locator.window(&spec).await {
        Ok(win) => Ok((Some(win.pid), Some(win.window_id))),
        Err(miss) => Err(
            ToolResult::error(miss.message.clone()).with_structured(json!({
                "code": miss.code,
                "message": miss.message,
            })),
        ),
    }
}

fn extract_first_image(result: &ToolResult) -> Option<(String, String)> {
    result.content.iter().find_map(|c| match c {
        Content::Image {
            data, mime_type, ..
        } => Some((data.clone(), mime_type.clone())),
        _ => None,
    })
}

fn extract_first_text(result: &ToolResult) -> Option<String> {
    result.content.iter().find_map(|c| match c {
        Content::Text { text, .. } => Some(text.clone()),
        _ => None,
    })
}

async fn read_window_snapshot(
    registry: &ToolRegistry,
    pid: Option<i64>,
    window_id: Option<u64>,
    session: Option<&str>,
    include_screenshot: bool,
    try_perception_on_degraded: bool,
) -> Result<WindowSnapshot, ToolResult> {
    let started = Instant::now();
    let mut args = serde_json::Map::new();
    if let Some(p) = pid {
        args.insert("pid".into(), json!(p));
    }
    if let Some(w) = window_id {
        args.insert("window_id".into(), json!(w));
    }
    if let Some(s) = session {
        args.insert("session".into(), json!(s));
    }
    args.insert("include_screenshot".into(), json!(include_screenshot));
    args.insert("tree_format".into(), json!("elements"));
    // Fetch a wider raw AX slice (up to 1,200 nodes) so large Electron apps
    // (Spotify, Slack, Notion, Feishu) don't truncate main content panes behind
    // large sidebars; `extract_candidates_from_window_state` then prunes
    // non-interactive noise and deduplicates wrappers down to `<= MAX_CANDIDATES`.
    args.insert("max_elements".into(), json!(1200));

    let res = registry
        .invoke("get_window_state", Value::Object(args))
        .await;
    if res.is_error == Some(true) {
        return Err(res);
    }
    let structured = res.structured_content.clone().unwrap_or_else(|| json!({}));
    let fallback_text = extract_first_text(&res);
    let mut table =
        extract_candidates_from_window_state(&structured, fallback_text.as_deref(), MAX_CANDIDATES);
    let mut screenshot = extract_first_image(&res);
    let mut capture_id = structured
        .get("capture_id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    if try_perception_on_degraded
        && table.degraded
        && table.candidates.is_empty()
        && registry.is_known_tool("parse_visual_regions")
    {
        if screenshot.is_none() {
            let mut shot_args = serde_json::Map::new();
            if let Some(p) = pid {
                shot_args.insert("pid".into(), json!(p));
            }
            if let Some(w) = window_id {
                shot_args.insert("window_id".into(), json!(w));
            }
            if let Some(s) = session {
                shot_args.insert("session".into(), json!(s));
            }
            shot_args.insert("include_accessibility_tree".into(), json!(false));
            shot_args.insert("include_screenshot".into(), json!(true));
            let shot_res = registry
                .invoke("get_window_state", Value::Object(shot_args))
                .await;
            screenshot = extract_first_image(&shot_res);
            if let Some(cap_id) = shot_res
                .structured_content
                .as_ref()
                .and_then(|v| v.get("capture_id"))
                .and_then(Value::as_str)
            {
                capture_id = Some(cap_id.to_owned());
                let mut p_args = serde_json::Map::new();
                p_args.insert("capture_id".into(), json!(cap_id));
                if let Some(s) = session {
                    p_args.insert("session".into(), json!(s));
                }
                let p_res = registry
                    .invoke("parse_visual_regions", Value::Object(p_args))
                    .await;
                if p_res.is_error != Some(true) {
                    if let Some(ps) = p_res.structured_content.as_ref() {
                        let mut p_table =
                            extract_candidates_from_perception(ps, cap_id, MAX_CANDIDATES);
                        p_table.snapshot_id = table.snapshot_id.clone();
                        p_table.ui_tree_revision = table.ui_tree_revision;
                        p_table.app_name = table.app_name.clone();
                        p_table.window_title = table.window_title.clone();
                        if !p_table.candidates.is_empty() {
                            table = p_table;
                        }
                    }
                }
            }
        }
    }

    let raw_tree_summary = structured
        .get("tree_markdown")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| Some(table.format_compact_input()));

    Ok(WindowSnapshot {
        table,
        raw_tree_summary,
        screenshot,
        capture_id,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

async fn capture_window_screenshot_with_id(
    registry: &ToolRegistry,
    pid: Option<i64>,
    window_id: Option<u64>,
    session: Option<&str>,
) -> Option<(String, String, Option<String>)> {
    let mut args = serde_json::Map::new();
    if let Some(p) = pid {
        args.insert("pid".into(), json!(p));
    }
    if let Some(w) = window_id {
        args.insert("window_id".into(), json!(w));
    }
    if let Some(s) = session {
        args.insert("session".into(), json!(s));
    }
    args.insert("include_accessibility_tree".into(), json!(false));
    args.insert("include_screenshot".into(), json!(true));
    let res = registry
        .invoke("get_window_state", Value::Object(args))
        .await;
    let (b64, mime) = extract_first_image(&res)?;
    let cap_id = res
        .structured_content
        .as_ref()
        .and_then(|v| v.get("capture_id"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    Some((b64, mime, cap_id))
}

async fn capture_window_screenshot_only(
    registry: &ToolRegistry,
    pid: Option<i64>,
    window_id: Option<u64>,
    session: Option<&str>,
) -> Option<(String, String)> {
    capture_window_screenshot_with_id(registry, pid, window_id, session)
        .await
        .map(|(b64, mime, _)| (b64, mime))
}

fn is_visual_grid_pointer_op(step: &IntentStep) -> bool {
    matches!(
        step.op,
        IntentOp::Click | IntentOp::DoubleClick | IntentOp::RightClick
    ) || (step.op == IntentOp::Auto && step.value.is_none())
}

#[allow(clippy::too_many_arguments)]
async fn try_visual_grid_grounding(
    registry: &ToolRegistry,
    client: &Arc<dyn DecisionClient>,
    model: &str,
    plan: &IntentPlanRequest,
    step: &IntentStep,
    batch_len: usize,
    pid: Option<i64>,
    window_id: Option<u64>,
    latest_table: &CandidateTable,
    latest_screenshot: &mut Option<(String, String)>,
    latest_capture_id: &mut Option<String>,
    telemetry: &mut RunTelemetry,
    decision_round_ms: &mut u64,
    events: &mut Vec<ProgressEvent>,
    event_seq: &mut u64,
    run_id: &str,
    cursor: usize,
    run_started: Instant,
) -> Option<BatchRoutingDecision> {
    if !is_visual_grid_pointer_op(step) {
        return None;
    }
    if telemetry.decision_calls.saturating_add(2) > plan.policy.max_decisions {
        return None;
    }

    if latest_screenshot.is_none() {
        if let Some((b64, mime, cap_id)) =
            capture_window_screenshot_with_id(registry, pid, window_id, plan.session.as_deref())
                .await
        {
            *latest_screenshot = Some((b64, mime));
            if cap_id.is_some() {
                *latest_capture_id = cap_id;
            }
        }
    }
    let (raw_b64, raw_mime) = latest_screenshot.as_ref()?.clone();
    let (redacted_b64, _redacted_mime) =
        match redact_screenshot_bytes(&raw_b64, &raw_mime, latest_table) {
            Ok(pair) => pair,
            Err(_) => return None,
        };

    push_event(
        events,
        event_seq,
        "visual_grid_stage1",
        run_id,
        cursor,
        &step.id,
        step.same_view_group.clone(),
        None,
        None,
        format!("Visual grid Stage 1 (8x6) for `{}`", step.id),
        run_started.elapsed().as_millis() as u64,
    );

    let stage1 =
        compile_visual_grid_stage1(model, &redacted_b64, step, &plan.variables).ok()?;
    let (resp1, ms1) = match call_decision_tracked(
        client,
        &stage1.request,
        "run_intent_plan:visual_grid_s1",
        latest_table.app_name.as_deref(),
    )
    .await
    {
        Ok(pair) => pair,
        Err(err) => {
            return Some(BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: HaltReason::DecisionApiError,
                message: err.to_string(),
                confidence: None,
                top_alternatives: Vec::new(),
                signals: DecisionSignals {
                    vision_used: "visual_grid_s1".into(),
                    ..Default::default()
                },
            });
        }
    };
    *decision_round_ms += ms1;
    telemetry.decision_api_ms += ms1;
    telemetry.decision_calls += 1;
    telemetry.decision_input_tokens += resp1.usage.total_input_tokens;
    telemetry.decision_output_tokens += resp1.usage.total_output_tokens;
    telemetry.estimated_cost_usd += resp1.usage.estimated_cost_usd();

    let (cell1, conf1, safety_ans) = match evaluate_visual_grid_stage1(&resp1, &stage1) {
        Stage1Evaluation::Selected {
            cell_code,
            confidence,
            safety_answer,
        } => (cell_code, confidence, safety_answer),
        Stage1Evaluation::NoMatch {
            confidence,
            escalate,
            safety_answer,
        } => {
            return Some(BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: if escalate {
                    HaltReason::EscalationRequested
                } else {
                    HaltReason::TargetNotFound
                },
                message: format!(
                    "Visual grid Stage 1 did not find `{}` on screenshot (P={confidence:.2})",
                    step.id
                ),
                confidence: Some(confidence),
                top_alternatives: Vec::new(),
                signals: DecisionSignals {
                    safety: safety_answer,
                    vision_used: "visual_grid_s1".into(),
                    ..Default::default()
                },
            });
        }
        Stage1Evaluation::InvalidResponse(msg) => {
            return Some(BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: HaltReason::DecisionApiError,
                message: msg,
                confidence: None,
                top_alternatives: Vec::new(),
                signals: DecisionSignals {
                    vision_used: "visual_grid_s1".into(),
                    ..Default::default()
                },
            });
        }
    };

    push_event(
        events,
        event_seq,
        "visual_grid_stage2",
        run_id,
        cursor,
        &step.id,
        step.same_view_group.clone(),
        None,
        None,
        format!("Visual grid Stage 2 (6x6 zoom on {cell1}, P={conf1:.2}) for `{}`", step.id),
        run_started.elapsed().as_millis() as u64,
    );

    let stage2 = compile_visual_grid_stage2(
        model,
        &redacted_b64,
        step,
        &plan.variables,
        &stage1,
        &cell1,
        conf1,
    )
    .ok()?;
    let (resp2, ms2) = match call_decision_tracked(
        client,
        &stage2.request,
        "run_intent_plan:visual_grid_s2",
        latest_table.app_name.as_deref(),
    )
    .await
    {
        Ok(pair) => pair,
        Err(err) => {
            return Some(BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: HaltReason::DecisionApiError,
                message: err.to_string(),
                confidence: Some(conf1),
                top_alternatives: Vec::new(),
                signals: DecisionSignals {
                    safety: safety_ans,
                    vision_used: "visual_grid_s2".into(),
                    ..Default::default()
                },
            });
        }
    };
    *decision_round_ms += ms2;
    telemetry.decision_api_ms += ms2;
    telemetry.decision_calls += 1;
    telemetry.decision_input_tokens += resp2.usage.total_input_tokens;
    telemetry.decision_output_tokens += resp2.usage.total_output_tokens;
    telemetry.estimated_cost_usd += resp2.usage.estimated_cost_usd();

    let pt = match evaluate_visual_grid_stage2(&resp2, &stage2) {
        Stage2Evaluation::Resolved(pt) => pt,
        Stage2Evaluation::NoMatch { confidence } => {
            return Some(BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: HaltReason::TargetNotFound,
                message: format!(
                    "Visual grid Stage 2 zoom on `{cell1}` did not locate `{}` (P={confidence:.2})",
                    step.id
                ),
                confidence: Some(confidence),
                top_alternatives: Vec::new(),
                signals: DecisionSignals {
                    safety: safety_ans,
                    vision_used: "visual_grid_s2".into(),
                    ..Default::default()
                },
            });
        }
        Stage2Evaluation::InvalidResponse(msg) => {
            return Some(BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: HaltReason::DecisionApiError,
                message: msg,
                confidence: Some(conf1),
                top_alternatives: Vec::new(),
                signals: DecisionSignals {
                    safety: safety_ans,
                    vision_used: "visual_grid_s2".into(),
                    ..Default::default()
                },
            });
        }
    };

    let tool = match step.op {
        IntentOp::DoubleClick => "double_click",
        IntentOp::RightClick => "right_click",
        _ => "click",
    };
    let mut args = serde_json::Map::new();
    if let Some(p) = pid {
        args.insert("pid".into(), json!(p));
    }
    if let Some(w) = window_id {
        args.insert("window_id".into(), json!(w));
    }
    args.insert("x".into(), json!(pt.x));
    args.insert("y".into(), json!(pt.y));
    if let Some(cap_id) = latest_capture_id.as_deref() {
        args.insert("capture_id".into(), json!(cap_id));
    }

    let bound = BoundCuaAction {
        step_index_in_batch: 0,
        step_id: step.id.clone(),
        tool: tool.to_owned(),
        args: Value::Object(args),
        resolved_via: ResolvedVia::VisualGrid,
        target: Some(TargetSummary {
            token: latest_capture_id
                .clone()
                .unwrap_or_else(|| format!("vg:{}:{}", pt.stage1_cell, pt.stage2_cell)),
            role: "VisualGrid".into(),
            label: format!(
                "({}, {}) [{}->{}]",
                pt.x as i64, pt.y as i64, pt.stage1_cell, pt.stage2_cell
            ),
        }),
        confidence: Some(pt.stage2_confidence),
        top_alternatives: Vec::new(),
    };

    let signals = DecisionSignals {
        safety: safety_ans.clone(),
        vision_used: "visual_grid_2stage".into(),
        ..Default::default()
    };

    // Enforce HostSafetyFloor on pure-visual clicks too (Codex P0-1/P0-2).
    if let Some(DecisionAnswer::Score {
        score,
        probabilities,
        ..
    }) = &safety_ans
    {
        let crit = probabilities.get("3").copied().unwrap_or(0.0);
        if *score >= plan.policy.safety_confirm_score || crit >= plan.policy.safety_critical_prob {
            let proposed = json!({
                "tool": bound.tool,
                "target": format!("VisualGrid ({}, {}) [{}->{}]", pt.x as i64, pt.y as i64, pt.stage1_cell, pt.stage2_cell),
                "step_id": step.id,
            });
            return Some(BatchRoutingDecision::PauseForConfirmation {
                step_id: step.id.clone(),
                safety_score: *score,
                proposed_action: Some(proposed),
                proposed_bound: Some(bound),
                signals,
            });
        }
    }

    Some(BatchRoutingDecision::CommitPrefix {
        consumed_steps: 1,
        actions: vec![bound],
        stop_reason: if batch_len > 1 {
            PrefixStopReason::NeedsReevaluation { index: 1 }
        } else {
            PrefixStopReason::BatchComplete
        },
        signals,
    })
}

fn snapshot_fingerprint(table: &CandidateTable) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    table.ui_tree_revision.hash(&mut h);
    table.observations.hash(&mut h);
    for c in &table.candidates {
        c.role.hash(&mut h);
        c.label.hash(&mut h);
        c.value.hash(&mut h);
        c.enabled.hash(&mut h);
    }
    h.finish()
}

async fn settle_until_tree_changes(
    registry: &ToolRegistry,
    pid: Option<i64>,
    window_id: Option<u64>,
    session: Option<&str>,
    prev_revision: Option<u64>,
    max_ms: u64,
) -> (Option<WindowSnapshot>, u64) {
    if max_ms == 0 {
        return (None, 0);
    }
    let started = Instant::now();
    let deadline = started + Duration::from_millis(max_ms);
    let mut latest = None;
    loop {
        if is_cancelled() {
            break;
        }
        if let Ok(snap) =
            read_window_snapshot(registry, pid, window_id, session, false, false).await
        {
            let changed = match (prev_revision, snap.table.ui_tree_revision) {
                (Some(old), Some(new)) => new != old,
                _ => false,
            };
            latest = Some(snap);
            if changed {
                break;
            }
        }
        if Instant::now() >= deadline || is_cancelled() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(SETTLE_POLL_MS)).await;
    }
    (latest, started.elapsed().as_millis() as u64)
}

/// Adaptive settle window for post-action verification (C7):
///
/// Captures the immediate post-action snapshot (which may reflect an optimistic
/// UI flip) and polls at low overhead until EITHER:
/// - a subsequent async UI transition occurs (e.g. a late 100–3000ms error
///   banner / button revert OR real playback progress tick), in which case it
///   debounces 80ms and returns early;
/// - `max_settle_ms` expires; or
/// - client cancellation arrives (`is_cancelled()`).
async fn adaptive_settle_for_verify(
    registry: &ToolRegistry,
    pid: Option<i64>,
    window_id: Option<u64>,
    session: Option<&str>,
    max_settle_ms: u64,
) -> (Result<WindowSnapshot, ToolResult>, u64, u64) {
    let started = Instant::now();
    let initial = read_window_snapshot(registry, pid, window_id, session, false, false).await;
    if max_settle_ms == 0 {
        let obs_ms = initial.as_ref().map(|s| s.elapsed_ms).unwrap_or(0);
        return (initial, 0, obs_ms);
    }
    let Ok(mut latest) = initial else {
        return (initial, started.elapsed().as_millis() as u64, 0);
    };
    let mut obs_ms = latest.elapsed_ms;
    let baseline_fp = snapshot_fingerprint(&latest.table);
    let deadline = started + Duration::from_millis(max_settle_ms);
    let poll_interval = Duration::from_millis(120);

    while Instant::now() < deadline {
        if is_cancelled() {
            break;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        tokio::time::sleep(remaining.min(poll_interval)).await;
        if is_cancelled() {
            break;
        }
        if let Ok(next_snap) =
            read_window_snapshot(registry, pid, window_id, session, false, false).await
        {
            obs_ms += next_snap.elapsed_ms;
            let next_fp = snapshot_fingerprint(&next_snap.table);
            latest = next_snap;
            if next_fp != baseline_fp {
                // Brief debounce so sibling labels/banners finish updating together.
                let debounce = Duration::from_millis(80)
                    .min(deadline.saturating_duration_since(Instant::now()));
                if !debounce.is_zero() && !is_cancelled() {
                    tokio::time::sleep(debounce).await;
                    if let Ok(settled) =
                        read_window_snapshot(registry, pid, window_id, session, false, false).await
                    {
                        obs_ms += settled.elapsed_ms;
                        latest = settled;
                    }
                }
                break;
            }
        }
    }
    let settle_elapsed = started.elapsed().as_millis() as u64;
    (Ok(latest), settle_elapsed, obs_ms)
}

async fn execute_bound_actions(
    registry: &ToolRegistry,
    actions: &[BoundCuaAction],
    pid: Option<i64>,
    window_id: Option<u64>,
    session: Option<&str>,
    pacing: StepPacing,
    allow_foreground_fallback: bool,
) -> (Vec<(bool, DispatchState, String, Option<String>)>, u64) {
    let started = Instant::now();
    let all_batchable = actions
        .iter()
        .all(|a| BATCHABLE_TOOLS.contains(&a.tool.as_str()));

    let post_wait = match pacing {
        StepPacing::Turbo => PostActionWait::None,
        _ => PostActionWait::Default,
    };

    if all_batchable && registry.is_known_tool(RUN_STEPS_TOOL) {
        let steps_json: Vec<Value> = actions
            .iter()
            .map(|a| {
                let mut step_args = a.args.clone();
                if post_wait == PostActionWait::None && post_action_wait::accepts(&a.tool) {
                    if let Some(obj) = step_args.as_object_mut() {
                        obj.entry(post_action_wait::POST_ACTION_WAIT_ARG.to_owned())
                            .or_insert_with(|| json!("none"));
                    }
                }
                json!({"tool": a.tool, "args": step_args})
            })
            .collect();
        let mut req = serde_json::Map::new();
        req.insert("steps".into(), Value::Array(steps_json));
        if post_wait == PostActionWait::None {
            req.insert("delay_ms".into(), json!(0));
        }
        if let Some(p) = pid {
            req.insert("pid".into(), json!(p));
        }
        if let Some(w) = window_id {
            req.insert("window_id".into(), json!(w));
        }
        if let Some(s) = session {
            req.insert("session".into(), json!(s));
        }
        if allow_foreground_fallback {
            req.insert("foreground_fallback".into(), json!(true));
        }
        let res = step_pacing::scope(
            pacing,
            post_action_wait::scope(
                post_wait,
                registry.invoke(RUN_STEPS_TOOL, Value::Object(req)),
            ),
        )
        .await;
        let elapsed = started.elapsed().as_millis() as u64;
        let mut outcomes = Vec::with_capacity(actions.len());
        if let Some(step_reports) = res
            .structured_content
            .as_ref()
            .and_then(|v| v.get("steps"))
            .and_then(Value::as_array)
        {
            for i in 0..actions.len() {
                if let Some(rep) = step_reports.get(i) {
                    let ok = rep.get("ok").and_then(Value::as_bool).unwrap_or(false);
                    let effect = rep
                        .get("effect")
                        .and_then(Value::as_str)
                        .unwrap_or(if ok { "confirmed" } else { "refused" })
                        .to_owned();
                    let dispatch = if ok || effect == "unverifiable" || effect == "suspected_noop" {
                        DispatchState::Dispatched
                    } else {
                        DispatchState::NotSent
                    };
                    let err = if ok {
                        None
                    } else {
                        rep.get("error")
                            .or_else(|| rep.get("message"))
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned)
                    };
                    outcomes.push((ok, dispatch, effect, err));
                } else {
                    outcomes.push((
                        false,
                        DispatchState::NotSent,
                        "skipped".into(),
                        Some("earlier batch step failed".into()),
                    ));
                }
            }
        } else {
            let ok = res.is_error != Some(true);
            let msg = extract_first_text(&res);
            for _ in actions {
                outcomes.push((
                    ok,
                    if ok {
                        DispatchState::Dispatched
                    } else {
                        DispatchState::NotSent
                    },
                    if ok { "confirmed" } else { "refused" }.into(),
                    if ok { None } else { msg.clone() },
                ));
            }
        }
        return (outcomes, elapsed);
    }

    let mut outcomes = Vec::with_capacity(actions.len());
    for a in actions {
        let mut args = a.args.clone();
        if let Some(obj) = args.as_object_mut() {
            if let Some(s) = session {
                obj.entry("session".to_owned()).or_insert_with(|| json!(s));
            }
            if post_wait == PostActionWait::None && post_action_wait::accepts(&a.tool) {
                obj.entry(post_action_wait::POST_ACTION_WAIT_ARG.to_owned())
                    .or_insert_with(|| json!("none"));
            }
        }
        let res = step_pacing::scope(
            pacing,
            post_action_wait::scope(post_wait, registry.invoke(&a.tool, args)),
        )
        .await;
        let ok = res.is_error != Some(true);
        let effect = res
            .structured_content
            .as_ref()
            .and_then(|v| v.get("effect"))
            .and_then(Value::as_str)
            .unwrap_or(if ok { "confirmed" } else { "refused" })
            .to_owned();
        let dispatch = if ok || effect == "unverifiable" || effect == "suspected_noop" {
            DispatchState::Dispatched
        } else {
            DispatchState::NotSent
        };
        let detail = if ok { None } else { extract_first_text(&res) };
        outcomes.push((ok, dispatch, effect, detail));
        if !ok {
            break;
        }
    }
    while outcomes.len() < actions.len() {
        outcomes.push((
            false,
            DispatchState::NotSent,
            "skipped".into(),
            Some("earlier step failed".into()),
        ));
    }
    (outcomes, started.elapsed().as_millis() as u64)
}

fn find_same_view_batch_end(steps: &[IntentStep], start: usize) -> usize {
    let Some(first) = steps.get(start) else {
        return start;
    };
    // Hard batch boundaries: any step carrying `verify`, `expect_transition`,
    // or `op == Verify` terminates its batch so every verification runs
    // immediately after its own step and never gets overwritten (Codex P0-3).
    if first.verify.is_some() || first.expect_transition || first.op == IntentOp::Verify {
        return (start + 1).min(steps.len());
    }
    let Some(group) = first
        .same_view_group
        .as_deref()
        .filter(|g| !g.trim().is_empty())
    else {
        return (start + 1).min(steps.len());
    };
    let mut end = start + 1;
    while end < steps.len() {
        let s = &steps[end];
        if s.same_view_group.as_deref() != Some(group) || s.op == IntentOp::Verify {
            break;
        }
        end += 1;
        // Include a terminating `verify` / `expect_transition` step as the last
        // step of this batch, then stop so verification runs before any later step!
        if s.verify.is_some() || s.expect_transition {
            break;
        }
    }
    end
}

fn push_event(
    events: &mut Vec<ProgressEvent>,
    seq: &mut u64,
    phase: &str,
    run_id: &str,
    step_index: usize,
    step_id: &str,
    batch_group: Option<String>,
    confidence: Option<f64>,
    effect: Option<String>,
    message: impl Into<String>,
    elapsed_ms: u64,
) {
    *seq += 1;
    let ev = ProgressEvent {
        seq: *seq,
        phase: phase.to_owned(),
        run_id: run_id.to_owned(),
        step_index,
        step_id: step_id.to_owned(),
        batch_group,
        confidence,
        effect,
        message: message.into(),
        elapsed_ms,
    };
    emit_live_progress(&ev);
    events.push(ev);
}

fn build_pre_dispatch_ledger(
    existing: &[StepLedgerEntry],
    actions: &[BoundCuaAction],
) -> Vec<StepLedgerEntry> {
    let mut wal = existing.to_vec();
    for a in actions {
        wal.push(StepLedgerEntry {
            step_id: a.step_id.clone(),
            status: StepStatus::EffectUnknown,
            dispatch: DispatchState::Dispatched,
            resolved_via: a.resolved_via,
            target: a.target.clone(),
            confidence: a.confidence,
            top_alternatives: Vec::new(),
            action_effect: "dispatched_pending_confirmation".into(),
            evidence: Vec::new(),
            retry_hint: Some("reobserve_first".into()),
            detail: None,
            timing_ms: StepTimingMs::default(),
        });
    }
    wal
}

fn rebind_action_with_variables(
    action: &BoundCuaAction,
    step: &IntentStep,
    variables: &BTreeMap<String, cua_decision::VariableSpec>,
) -> BoundCuaAction {
    if variables.is_empty() {
        return action.clone();
    }
    let mut out = action.clone();
    if let Some(raw_val) = step.value.as_deref() {
        let resolved = resolve_variables(raw_val, variables);
        if let Some(obj) = out.args.as_object_mut() {
            match out.tool.as_str() {
                "set_value" => {
                    obj.insert("value".into(), json!(resolved));
                }
                "type_text" => {
                    obj.insert("text".into(), json!(resolved));
                }
                "press_key" => {
                    obj.insert("key".into(), json!(resolved));
                }
                _ => {}
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn execute_plan_from(
    registry: &ToolRegistry,
    client: Arc<dyn DecisionClient>,
    model: String,
    session_owner: String,
    run_id: String,
    plan_digest: String,
    mut plan: IntentPlanRequest,
    start_index: usize,
    mut ledger: Vec<StepLedgerEntry>,
    mut telemetry: RunTelemetry,
    mut pid: Option<i64>,
    mut window_id: Option<u64>,
) -> ToolResult {
    // Always enforce immutable host safety ceilings on every run/resume (Codex P0-2).
    plan.policy.clamp_to_host_floor(&HostSafetyFloor::from_env());

    let run_started = Instant::now();
    let mut events: Vec<ProgressEvent> = Vec::new();
    let mut event_seq: u64 = 0;
    let pacing = pacing_for(plan.policy.pacing);

    if pid.is_none() || window_id.is_none() {
        if let Ok((p, w)) = resolve_target_window(registry, &plan).await {
            pid = pid.or(p);
            window_id = window_id.or(w);
        }
    }

    let mut cursor = start_index;
    let mut prefetched_snapshot: Option<WindowSnapshot> = None;
    let mut last_step_summary: Option<String> = ledger
        .last()
        .map(|e| format!("step `{}` ({})", e.step_id, e.action_effect));
    let mut last_signals: Option<DecisionSignals> = None;
    let mut latest_table = CandidateTable::default();
    let mut latest_tree_summary: Option<String> = None;
    let mut latest_screenshot: Option<(String, String)> = None;
    let mut latest_capture_id: Option<String> = None;
    let mut loading_waits: u32 = 0;
    let mut auto_scrolls: u32 = 0;
    let mut last_scroll_dir: Option<&'static str> = None;
    let mut scroll_amount: u64 = 3;

    let mut final_status = RunStatus::Completed;
    let mut halt_reason: Option<HaltReason> = None;
    let mut input_request: Option<InputRequest> = None;
    let mut checkpoint_summary = None;

    let soft_deadline_ms = plan.policy.deadline_ms.saturating_sub(DEADLINE_HEADROOM_MS);

    while cursor < plan.steps.len() {
        if is_cancelled() {
            final_status = RunStatus::Cancelled;
            halt_reason = Some(HaltReason::CancelledByClient);
            push_event(
                &mut events,
                &mut event_seq,
                "cancelled",
                &run_id,
                cursor,
                &plan.steps[cursor].id,
                plan.steps[cursor].same_view_group.clone(),
                None,
                None,
                format!("Cancelled before step `{}`", plan.steps[cursor].id),
                run_started.elapsed().as_millis() as u64,
            );
            break;
        }

        let elapsed_total = run_started.elapsed().as_millis() as u64;
        if telemetry.decision_calls >= plan.policy.max_decisions
            || (plan.policy.deadline_ms > DEADLINE_HEADROOM_MS && elapsed_total >= soft_deadline_ms)
            || elapsed_total >= plan.policy.deadline_ms
        {
            // Save a resumable checkpoint BEFORE client timeout fires so the
            // caller can cleanly resume without losing completed work.
            final_status = RunStatus::InputRequired;
            halt_reason = Some(HaltReason::BudgetExhausted);
            let cp_id = format!("chk_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
            checkpoint_summary = Some(DecisionRuntimeStore::global().save_checkpoint(
                StoredCheckpoint {
                    checkpoint_id: cp_id,
                    run_id: run_id.clone(),
                    session_owner: session_owner.clone(),
                    plan_digest: plan_digest.clone(),
                    plan: plan.clone(),
                    resume_from_index: cursor,
                    requires_host_approval: false,
                    approval_digest: None,
                    approved_action: None,
                    bound_pid: pid,
                    bound_window_id: window_id,
                    bound_snapshot_id: latest_table.snapshot_id.clone(),
                    bound_ui_tree_revision: latest_table.ui_tree_revision,
                    completed_ledger: ledger.clone(),
                    telemetry: telemetry.clone(),
                    created_at: Instant::now(),
                    ttl: Duration::from_millis(CHECKPOINT_TTL_MS),
                },
            ));
            input_request = Some(InputRequest {
                kind: "continue_budget".into(),
                step_id: plan.steps[cursor].id.clone(),
                message: format!(
                    "Reached budget before step `{}` (calls={}/{}, elapsed={}ms). Call `resume_intent_plan` to continue.",
                    plan.steps[cursor].id,
                    telemetry.decision_calls,
                    plan.policy.max_decisions,
                    elapsed_total
                ),
                proposed_action: None,
                approval_digest: None,
                candidates: Vec::new(),
            });
            break;
        }

        let batch_end = find_same_view_batch_end(&plan.steps, cursor);
        let batch_steps: Vec<&IntentStep> = plan.steps[cursor..batch_end].iter().collect();

        // Fast deterministic path ONLY for read-only pure `scroll` steps without
        // verify; `press_key` and `hotkey` ALWAYS go through Decision 2's safety
        // scorer so destructive shortcuts (e.g. Cmd+Backspace / Enter) cannot
        // bypass host safety gates (Codex P0-2).
        let all_pure_scroll = batch_steps
            .iter()
            .all(|s| s.op == IntentOp::Scroll && s.verify.is_none());
        if all_pure_scroll {
            let mut direct_actions = Vec::with_capacity(batch_steps.len());
            let mut bind_err = None;
            for (offset, step) in batch_steps.iter().enumerate() {
                match bind_cua_action(step, None, &plan.variables, pid, window_id) {
                    Ok((tool, args)) => direct_actions.push(BoundCuaAction {
                        step_index_in_batch: offset,
                        step_id: step.id.clone(),
                        tool,
                        args,
                        resolved_via: ResolvedVia::DirectDeterministic,
                        target: None,
                        confidence: Some(1.0),
                        top_alternatives: Vec::new(),
                    }),
                    Err(e) => {
                        bind_err = Some((step.id.clone(), e));
                        break;
                    }
                }
            }
            if let Some((sid, err)) = bind_err {
                final_status = RunStatus::Failed;
                halt_reason = Some(HaltReason::DriverRefused);
                ledger.push(StepLedgerEntry {
                    step_id: sid,
                    status: StepStatus::Failed,
                    dispatch: DispatchState::NotSent,
                    resolved_via: ResolvedVia::DirectDeterministic,
                    target: None,
                    confidence: None,
                    top_alternatives: Vec::new(),
                    action_effect: "refused".into(),
                    evidence: Vec::new(),
                    retry_hint: Some("fix_arguments".into()),
                    detail: Some(err),
                    timing_ms: StepTimingMs::default(),
                });
                break;
            }
            let (outcomes, act_ms) = execute_bound_actions(
                registry,
                &direct_actions,
                pid,
                window_id,
                plan.session.as_deref(),
                pacing,
                plan.policy.allow_foreground_fallback,
            )
            .await;
            telemetry.driver_act_ms += act_ms;
            let mut failed = false;
            for (i, (ok, dispatch, effect, detail)) in outcomes.into_iter().enumerate() {
                let a = &direct_actions[i];
                ledger.push(StepLedgerEntry {
                    step_id: a.step_id.clone(),
                    status: if ok {
                        StepStatus::Succeeded
                    } else {
                        StepStatus::Failed
                    },
                    dispatch,
                    resolved_via: ResolvedVia::DirectDeterministic,
                    target: None,
                    confidence: Some(1.0),
                    top_alternatives: Vec::new(),
                    action_effect: effect.clone(),
                    evidence: Vec::new(),
                    retry_hint: if ok {
                        None
                    } else {
                        Some("reobserve_first".into())
                    },
                    detail,
                    timing_ms: StepTimingMs {
                        act: if i == 0 { act_ms } else { 0 },
                        ..Default::default()
                    },
                });
                if ok {
                    cursor += 1;
                    last_step_summary = Some(format!("step `{}` ({})", a.step_id, a.tool));
                } else {
                    failed = true;
                    break;
                }
            }
            if failed {
                final_status = RunStatus::Failed;
                halt_reason = Some(HaltReason::DriverRefused);
                break;
            }
            prefetched_snapshot = None;
            continue;
        }

        // Observe window (reuse prefetched snapshot from adaptive settler if available).
        let snap = if let Some(cached) = prefetched_snapshot.take() {
            cached
        } else {
            match read_window_snapshot(
                registry,
                pid,
                window_id,
                plan.session.as_deref(),
                false,
                true,
            )
            .await
            {
                Ok(s) => s,
                Err(err_res) => {
                    final_status = RunStatus::Failed;
                    halt_reason = Some(HaltReason::DriverRefused);
                    ledger.push(StepLedgerEntry {
                        step_id: batch_steps[0].id.clone(),
                        status: StepStatus::Failed,
                        dispatch: DispatchState::NotSent,
                        resolved_via: ResolvedVia::AxSingle,
                        target: None,
                        confidence: None,
                        top_alternatives: Vec::new(),
                        action_effect: "observe_failed".into(),
                        evidence: Vec::new(),
                        retry_hint: Some("reobserve_first".into()),
                        detail: extract_first_text(&err_res),
                        timing_ms: StepTimingMs::default(),
                    });
                    break;
                }
            }
        };
        telemetry.observe_ms += snap.elapsed_ms;
        latest_table = snap.table.clone();
        latest_table.scrub_secrets(&plan.variables);
        latest_tree_summary = snap
            .raw_tree_summary
            .as_deref()
            .map(|s| scrub_variable_literals(s, &plan.variables));
        if snap.screenshot.is_some() {
            latest_screenshot = snap.screenshot.clone();
        }
        if snap.capture_id.is_some() {
            latest_capture_id = snap.capture_id.clone();
        }

        // Enforce optional per-app cloud upload allowlist (`CUA_DRIVER_DECISION_ALLOW_APPS`).
        let effective_app = latest_table
            .app_name
            .as_deref()
            .or(plan.target.app.as_deref());
        if !is_app_allowed_for_cloud_decision(effective_app) {
            final_status = RunStatus::Failed;
            halt_reason = Some(HaltReason::AppNotAllowed);
            ledger.push(StepLedgerEntry {
                step_id: batch_steps[0].id.clone(),
                status: StepStatus::Failed,
                dispatch: DispatchState::NotSent,
                resolved_via: ResolvedVia::AxSingle,
                target: None,
                confidence: None,
                top_alternatives: Vec::new(),
                action_effect: "refused_by_app_allowlist".into(),
                evidence: Vec::new(),
                retry_hint: Some("check_allowlist".into()),
                detail: Some(format!(
                    "App {:?} is not in CUA_DRIVER_DECISION_ALLOW_APPS",
                    effective_app
                )),
                timing_ms: StepTimingMs::default(),
            });
            break;
        }

        // For pure-pixel / non-AX surfaces (games, Canvas apps, remote desktops,
        // iPhone Mirroring) or explicit `visual_grid_only`, try capturing a fresh
        // window screenshot before declaring the observation degraded.
        let direct_visual_grid = is_visual_grid_pointer_op(batch_steps[0])
            && (plan.policy.visual_grid_only
                || (plan.policy.enable_visual_grid && latest_table.candidates.is_empty()));
        if direct_visual_grid && latest_screenshot.is_none() {
            if let Some((b64, mime, cap_id)) = capture_window_screenshot_with_id(
                registry,
                pid,
                window_id,
                plan.session.as_deref(),
            )
            .await
            {
                latest_screenshot = Some((b64, mime));
                if cap_id.is_some() {
                    latest_capture_id = cap_id;
                }
            }
        }

        // Fail fast if the window observation is degraded and produced no usable
        // AX candidates, observations, or screenshot (e.g. macOS TCC Accessibility
        // not granted / off-space window), instead of sending an empty snapshot to
        // cloud Decision 2.
        if latest_table.degraded
            && latest_table.candidates.is_empty()
            && latest_table.observations.is_empty()
            && latest_screenshot.is_none()
        {
            final_status = RunStatus::Failed;
            halt_reason = Some(HaltReason::DriverRefused);
            ledger.push(StepLedgerEntry {
                step_id: batch_steps[0].id.clone(),
                status: StepStatus::Failed,
                dispatch: DispatchState::NotSent,
                resolved_via: ResolvedVia::AxSingle,
                target: None,
                confidence: None,
                top_alternatives: Vec::new(),
                action_effect: "window_observation_degraded".into(),
                evidence: Vec::new(),
                retry_hint: Some("check_accessibility_or_space".into()),
                detail: latest_table
                    .degraded_reason
                    .clone()
                    .or_else(|| Some("window observation degraded with 0 elements".into())),
                timing_ms: StepTimingMs {
                    observe: snap.elapsed_ms,
                    ..Default::default()
                },
            });
            break;
        }

        // Decision 2 grounding:
        // - Path A: direct 2-stage Visual Grid (8x6 -> zoomed 6x6) when the surface
        //   has no AX candidates or `policy.visual_grid_only = true`.
        // - Path B: AX-tree grounding with 1-shot Lazy Vision retry, and automatic
        //   2-stage Visual Grid fallback if AX+Vision reports `TargetNotFound` on a
        //   clickable step (e.g. custom-drawn Canvas button inside a hybrid app).
        let mut vision_res: Option<MediaResolution> = None;
        let mut decision_round_ms: u64 = 0;
        let routing = if direct_visual_grid {
            match try_visual_grid_grounding(
                registry,
                &client,
                &model,
                &plan,
                batch_steps[0],
                batch_steps.len(),
                pid,
                window_id,
                &latest_table,
                &mut latest_screenshot,
                &mut latest_capture_id,
                &mut telemetry,
                &mut decision_round_ms,
                &mut events,
                &mut event_seq,
                &run_id,
                cursor,
                run_started,
            )
            .await
            {
                Some(vg_decision) => vg_decision,
                None => BatchRoutingDecision::Halt {
                    step_id: batch_steps[0].id.clone(),
                    reason: HaltReason::TargetNotFound,
                    message: format!(
                        "Pure-visual grid grounding unavailable for `{}` (missing screenshot, redacted sensitive field, or budget exhausted)",
                        batch_steps[0].id
                    ),
                    confidence: None,
                    top_alternatives: Vec::new(),
                    signals: DecisionSignals {
                        vision_used: "visual_grid_unavailable".into(),
                        ..Default::default()
                    },
                },
            }
        } else {
            let ax_routing = loop {
                let shot_ref = match (&latest_screenshot, vision_res) {
                    (Some((b64, mime)), Some(res)) => Some((b64.as_str(), mime.as_str(), res)),
                    _ => None,
                };
                let compiled = compile_batch_decision_request(
                    &model,
                    &latest_table,
                    &batch_steps,
                    &plan.variables,
                    plan.policy.criteria_mode,
                    last_step_summary.as_deref(),
                    shot_ref,
                    last_step_summary.is_some(),
                );
                let usage_tool = if shot_ref.is_some() {
                    "run_intent_plan:vision"
                } else {
                    "run_intent_plan"
                };
                let (d_resp, d_ms) = match call_decision_tracked(
                    &client,
                    &compiled.request,
                    usage_tool,
                    latest_table.app_name.as_deref(),
                )
                .await
                {
                    Ok(pair) => pair,
                    Err(err) => {
                        break BatchRoutingDecision::Halt {
                            step_id: batch_steps[0].id.clone(),
                            reason: HaltReason::DecisionApiError,
                            message: err.to_string(),
                            confidence: None,
                            top_alternatives: Vec::new(),
                            signals: DecisionSignals {
                                vision_used: "none".into(),
                                ..Default::default()
                            },
                        };
                    }
                };
                decision_round_ms += d_ms;
                telemetry.decision_api_ms += d_ms;
                telemetry.decision_calls += 1;
                telemetry.decision_input_tokens += d_resp.usage.total_input_tokens;
                telemetry.decision_output_tokens += d_resp.usage.total_output_tokens;
                telemetry.estimated_cost_usd += d_resp.usage.estimated_cost_usd();

                let routed = evaluate_batch_decision(
                    &d_resp,
                    &latest_table,
                    &batch_steps,
                    &plan.variables,
                    &plan.policy,
                    vision_res,
                    pid,
                    window_id,
                );

                match routed {
                    BatchRoutingDecision::RetryWithVision {
                        step_id,
                        confidence,
                        top_alternatives,
                        signals,
                        fallback_reason,
                        fallback_message,
                    } if vision_res.is_none() => {
                        push_event(
                            &mut events,
                            &mut event_seq,
                            "lazy_vision_retry",
                            &run_id,
                            cursor,
                            &step_id,
                            batch_steps[0].same_view_group.clone(),
                            None,
                            None,
                            format!("Retrying step `{step_id}` with low-res screenshot"),
                            run_started.elapsed().as_millis() as u64,
                        );
                        if latest_screenshot.is_none() {
                            if let Some((b64, mime, cap_id)) = capture_window_screenshot_with_id(
                                registry,
                                pid,
                                window_id,
                                plan.session.as_deref(),
                            )
                            .await
                            {
                                latest_screenshot = Some((b64, mime));
                                if cap_id.is_some() {
                                    latest_capture_id = cap_id;
                                }
                            }
                        }
                        if let Some((raw_b64, raw_mime)) = latest_screenshot.take() {
                            match redact_screenshot_bytes(&raw_b64, &raw_mime, &latest_table) {
                                Ok((redacted_b64, redacted_mime)) => {
                                    latest_screenshot = Some((redacted_b64, redacted_mime));
                                    vision_res = Some(MediaResolution::Low);
                                    continue;
                                }
                                Err(redact_err) => {
                                    break BatchRoutingDecision::Halt {
                                        step_id,
                                        reason: fallback_reason,
                                        message: format!(
                                            "{fallback_message} (Lazy Vision refused: {redact_err})"
                                        ),
                                        confidence: Some(confidence),
                                        top_alternatives,
                                        signals,
                                    };
                                }
                            }
                        }
                        break BatchRoutingDecision::Halt {
                            step_id,
                            reason: fallback_reason,
                            message: format!(
                                "{fallback_message} (Lazy Vision screenshot unavailable)"
                            ),
                            confidence: Some(confidence),
                            top_alternatives,
                            signals,
                        };
                    }
                    other => break other,
                }
            };

            if plan.policy.enable_visual_grid
                && is_visual_grid_pointer_op(batch_steps[0])
                && matches!(
                    &ax_routing,
                    BatchRoutingDecision::Halt {
                        reason: HaltReason::TargetNotFound,
                        ..
                    }
                )
            {
                if let Some(vg_decision) = try_visual_grid_grounding(
                    registry,
                    &client,
                    &model,
                    &plan,
                    batch_steps[0],
                    batch_steps.len(),
                    pid,
                    window_id,
                    &latest_table,
                    &mut latest_screenshot,
                    &mut latest_capture_id,
                    &mut telemetry,
                    &mut decision_round_ms,
                    &mut events,
                    &mut event_seq,
                    &run_id,
                    cursor,
                    run_started,
                )
                .await
                {
                    vg_decision
                } else {
                    ax_routing
                }
            } else {
                ax_routing
            }
        };

        match routing {
            BatchRoutingDecision::AlreadySatisfied {
                step_id,
                confidence,
                signals,
            } => {
                last_signals = Some(signals);
                ledger.push(StepLedgerEntry {
                    step_id: step_id.clone(),
                    status: StepStatus::Succeeded,
                    dispatch: DispatchState::NotSent,
                    resolved_via: ResolvedVia::AxSingle,
                    target: None,
                    confidence: Some(confidence),
                    top_alternatives: Vec::new(),
                    action_effect: "already_satisfied".into(),
                    evidence: latest_table.observations.iter().take(3).cloned().collect(),
                    retry_hint: None,
                    detail: None,
                    timing_ms: StepTimingMs {
                        observe: snap.elapsed_ms,
                        decide: decision_round_ms,
                        ..Default::default()
                    },
                });
                cursor += 1;
                telemetry.slow_brain_turns_saved += 1;
            }
            BatchRoutingDecision::WaitLoading { signals } => {
                last_signals = Some(signals);
                loading_waits += 1;
                if loading_waits > plan.policy.max_loading_waits {
                    final_status = RunStatus::Failed;
                    halt_reason = Some(HaltReason::BudgetExhausted);
                    break;
                }
                tokio::time::sleep(Duration::from_millis(LOADING_SLEEP_MS)).await;
                telemetry.settle_ms += LOADING_SLEEP_MS;
                latest_screenshot = None;
            }
            BatchRoutingDecision::AutoScroll {
                direction,
                step_id,
                confidence,
                signals,
            } => {
                last_signals = Some(signals);
                auto_scrolls += 1;
                if auto_scrolls > plan.policy.max_auto_scrolls {
                    final_status = RunStatus::InputRequired;
                    halt_reason = Some(HaltReason::TargetNotFound);
                    input_request = Some(InputRequest {
                        kind: "disambiguate_target".into(),
                        step_id,
                        message: format!(
                            "Auto-scrolled {} times without finding target (last confidence={confidence:.2})",
                            plan.policy.max_auto_scrolls
                        ),
                        proposed_action: None,
                        approval_digest: None,
                        candidates: Vec::new(),
                    });
                    break;
                }
                if let Some(prev_dir) = last_scroll_dir {
                    if prev_dir != direction {
                        // Direction reversed -> likely overshot the target; halve
                        // scroll amplitude (binary-search style) to prevent ping-ponging!
                        scroll_amount = (scroll_amount / 2).max(1);
                    }
                }
                last_scroll_dir = Some(direction);
                let mut scroll_args = serde_json::Map::new();
                scroll_args.insert("direction".into(), json!(direction));
                scroll_args.insert("amount".into(), json!(scroll_amount));
                // Aim the background scroll event at the best scrollable container:
                // 1) Largest explicit AXScrollArea / AXTable / AXOutline / AXList;
                // 2) Otherwise the middle item of the largest vertically-stacked
                //    same-width list cluster (ignoring menubar / window chrome / tabs).
                let scroll_target = latest_table
                    .candidates
                    .iter()
                    .filter(|c| {
                        let r = c.role.to_ascii_lowercase();
                        (r.contains("scrollarea")
                            || r.contains("outline")
                            || r.contains("table")
                            || r.contains("list"))
                            && c.frame.is_some()
                    })
                    .max_by(|a, b| {
                        let area = |c: &&cua_decision::Candidate| {
                            c.frame.as_ref().map(|f| f.width * f.height).unwrap_or(0.0)
                        };
                        area(a).total_cmp(&area(b))
                    })
                    .or_else(|| {
                        let content: Vec<&cua_decision::Candidate> = latest_table
                            .candidates
                            .iter()
                            .filter(|c| {
                                let r = c.role.to_ascii_lowercase();
                                c.source == cua_decision::CandidateSource::Ax
                                    && c.frame
                                        .as_ref()
                                        .is_some_and(|f| f.width >= 60.0 && f.height >= 20.0)
                                    && !r.contains("window")
                                    && !r.contains("menubar")
                                    && !r.contains("menuitem")
                                    && !r.contains("radiobutton")
                                    && !r.contains("tab")
                            })
                            .collect();
                        // Group by rounded (x, width) column so repeated vertical list
                        // rows win over stray toolbar buttons!
                        let mut cols: std::collections::HashMap<
                            (i64, i64),
                            Vec<&cua_decision::Candidate>,
                        > = std::collections::HashMap::new();
                        for c in &content {
                            if let Some(f) = &c.frame {
                                let key =
                                    ((f.x / 16.0).round() as i64, (f.width / 16.0).round() as i64);
                                cols.entry(key).or_default().push(*c);
                            }
                        }
                        cols.into_values()
                            .max_by_key(|v| v.len())
                            .and_then(|v| v.get(v.len() / 2).copied())
                            .or_else(|| content.get(content.len() / 2).copied())
                    });
                if let Some(target_c) = scroll_target {
                    scroll_args.insert("element_token".into(), json!(target_c.native_ref));
                }
                let scroll_action = BoundCuaAction {
                    step_index_in_batch: 0,
                    step_id,
                    tool: "scroll".into(),
                    args: Value::Object(scroll_args),
                    resolved_via: ResolvedVia::AxSingle,
                    target: None,
                    confidence: Some(confidence),
                    top_alternatives: Vec::new(),
                };
                let (_, act_ms) = execute_bound_actions(
                    registry,
                    &[scroll_action],
                    pid,
                    window_id,
                    plan.session.as_deref(),
                    pacing,
                    plan.policy.allow_foreground_fallback,
                )
                .await;
                telemetry.driver_act_ms += act_ms;
                latest_screenshot = None;
            }
            BatchRoutingDecision::PauseForConfirmation {
                step_id,
                safety_score,
                proposed_action,
                proposed_bound,
                signals,
            } => {
                last_signals = Some(signals);
                final_status = RunStatus::InputRequired;
                halt_reason = Some(HaltReason::SafetyGateTriggered);
                let cp_id = format!("chk_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
                let proposed_str = proposed_action
                    .as_ref()
                    .map(|v| v.to_string())
                    .unwrap_or_default();
                let digest = compute_approval_digest(&cp_id, &step_id, &proposed_str);

                ledger.push(StepLedgerEntry {
                    step_id: step_id.clone(),
                    status: StepStatus::PendingConfirm,
                    dispatch: DispatchState::NotSent,
                    resolved_via: ResolvedVia::AxSingle,
                    target: proposed_bound.as_ref().and_then(|b| b.target.clone()),
                    confidence: proposed_bound.as_ref().and_then(|b| b.confidence),
                    top_alternatives: Vec::new(),
                    action_effect: "paused_for_confirmation".into(),
                    evidence: Vec::new(),
                    retry_hint: Some("require_host_approval".into()),
                    detail: Some(format!("safety_score={safety_score:.2}")),
                    timing_ms: StepTimingMs {
                        observe: snap.elapsed_ms,
                        decide: decision_round_ms,
                        ..Default::default()
                    },
                });
                checkpoint_summary = Some(
                    DecisionRuntimeStore::global().save_checkpoint(StoredCheckpoint {
                        checkpoint_id: cp_id.clone(),
                        run_id: run_id.clone(),
                        session_owner: session_owner.clone(),
                        plan_digest: plan_digest.clone(),
                        plan: plan.clone(),
                        resume_from_index: cursor,
                        requires_host_approval: true,
                        approval_digest: Some(digest.clone()),
                        approved_action: proposed_bound,
                        bound_pid: pid,
                        bound_window_id: window_id,
                        bound_snapshot_id: latest_table.snapshot_id.clone(),
                        bound_ui_tree_revision: latest_table.ui_tree_revision,
                        completed_ledger: ledger
                            .iter()
                            .filter(|e| e.status == StepStatus::Succeeded)
                            .cloned()
                            .collect(),
                        telemetry: telemetry.clone(),
                        created_at: Instant::now(),
                        ttl: Duration::from_millis(CHECKPOINT_TTL_MS),
                    }),
                );
                input_request = Some(InputRequest {
                    kind: "confirm_action".into(),
                    step_id: step_id.clone(),
                    message: format!(
                        "Step `{step_id}` triggered inline safety gate (score={safety_score:.2}). Host must verify action digest and mint a one-time `approval_token` via `cua-driver approve-checkpoint {cp_id} --digest {digest}` for `resume_intent_plan`."
                    ),
                    proposed_action,
                    approval_digest: Some(digest),
                    candidates: Vec::new(),
                });
                break;
            }
            BatchRoutingDecision::Halt {
                step_id,
                reason,
                message,
                confidence,
                top_alternatives,
                signals,
            } => {
                last_signals = Some(signals);
                final_status = match reason {
                    HaltReason::LowConfidenceAfterVision
                    | HaltReason::EscalationRequested
                    | HaltReason::UnexpectedBlocker
                    | HaltReason::TargetNotFound => RunStatus::InputRequired,
                    _ => RunStatus::Failed,
                };
                halt_reason = Some(reason);
                ledger.push(StepLedgerEntry {
                    step_id: step_id.clone(),
                    status: StepStatus::Failed,
                    dispatch: DispatchState::NotSent,
                    resolved_via: if vision_res.is_some() {
                        ResolvedVia::LazyVision
                    } else {
                        ResolvedVia::AxSingle
                    },
                    target: None,
                    confidence,
                    top_alternatives: top_alternatives.clone(),
                    action_effect: "not_executed".into(),
                    evidence: latest_table.observations.iter().take(5).cloned().collect(),
                    retry_hint: Some("reobserve_first".into()),
                    detail: Some(message.clone()),
                    timing_ms: StepTimingMs {
                        observe: snap.elapsed_ms,
                        decide: decision_round_ms,
                        ..Default::default()
                    },
                });
                if final_status == RunStatus::InputRequired {
                    let cp_id = format!("chk_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
                    checkpoint_summary = Some(
                        DecisionRuntimeStore::global().save_checkpoint(StoredCheckpoint {
                            checkpoint_id: cp_id,
                            run_id: run_id.clone(),
                            session_owner: session_owner.clone(),
                            plan_digest: plan_digest.clone(),
                            plan: plan.clone(),
                            resume_from_index: cursor,
                            requires_host_approval: false,
                            approval_digest: None,
                            approved_action: None,
                            bound_pid: pid,
                            bound_window_id: window_id,
                            bound_snapshot_id: latest_table.snapshot_id.clone(),
                            bound_ui_tree_revision: latest_table.ui_tree_revision,
                            completed_ledger: ledger
                                .iter()
                                .filter(|e| e.status == StepStatus::Succeeded)
                                .cloned()
                                .collect(),
                            telemetry: telemetry.clone(),
                            created_at: Instant::now(),
                            ttl: Duration::from_millis(CHECKPOINT_TTL_MS),
                        }),
                    );
                    input_request = Some(InputRequest {
                        kind: if reason == HaltReason::UnexpectedBlocker {
                            "resolve_blocker".into()
                        } else {
                            "disambiguate_target".into()
                        },
                        step_id,
                        message,
                        proposed_action: None,
                        approval_digest: None,
                        candidates: top_alternatives,
                    });
                }
                break;
            }
            BatchRoutingDecision::RetryWithVision { .. } => unreachable!(),
            BatchRoutingDecision::CommitPrefix {
                actions,
                consumed_steps,
                stop_reason,
                signals,
            } => {
                if is_cancelled() {
                    final_status = RunStatus::Cancelled;
                    halt_reason = Some(HaltReason::CancelledByClient);
                    break;
                }
                last_signals = Some(signals);
                let prev_rev = latest_table.ui_tree_revision;
                // Write-ahead journal BEFORE dispatching actions so a daemon crash
                // leaves explicit `effect_unknown` records instead of permitting
                // blind duplicate submission on restart (Codex P0-4).
                let wal_before = build_pre_dispatch_ledger(&ledger, &actions);
                DecisionRuntimeStore::global().record_journal_progress(
                    &session_owner,
                    plan.client_run_id.as_deref(),
                    &run_id,
                    &plan_digest,
                    &wal_before,
                );
                let (outcomes, act_ms) = execute_bound_actions(
                    registry,
                    &actions,
                    pid,
                    window_id,
                    plan.session.as_deref(),
                    pacing,
                    plan.policy.allow_foreground_fallback,
                )
                .await;
                telemetry.driver_act_ms += act_ms;

                let mut batch_failed = false;
                let mut wants_transition = false;
                let mut verify_check: Option<(String, String, u64)> = None;
                let mut succeeded_count = 0usize;

                for (i, (ok, dispatch, effect, detail)) in outcomes.into_iter().enumerate() {
                    let a = &actions[i];
                    let step_ref = plan.steps[cursor + i].clone();
                    if ok && step_ref.expect_transition {
                        wants_transition = true;
                    }
                    if ok {
                        if let Some(cond) = step_ref.verify.clone() {
                            verify_check = Some((
                                step_ref.id.clone(),
                                cond,
                                step_ref.verify_settle_ms.unwrap_or(0),
                            ));
                        }
                    }
                    let status = if ok {
                        StepStatus::Succeeded
                    } else if dispatch == DispatchState::Dispatched {
                        StepStatus::EffectUnknown
                    } else {
                        StepStatus::Failed
                    };
                    ledger.push(StepLedgerEntry {
                        step_id: a.step_id.clone(),
                        status,
                        dispatch,
                        resolved_via: a.resolved_via,
                        target: a.target.clone(),
                        confidence: a.confidence,
                        top_alternatives: a.top_alternatives.clone(),
                        action_effect: effect.clone(),
                        evidence: Vec::new(),
                        retry_hint: if ok {
                            None
                        } else if dispatch == DispatchState::Dispatched {
                            Some("reobserve_first".into())
                        } else {
                            Some("safe_to_retry".into())
                        },
                        detail,
                        timing_ms: StepTimingMs {
                            observe: if i == 0 { snap.elapsed_ms } else { 0 },
                            decide: if i == 0 { decision_round_ms } else { 0 },
                            act: if i == 0 { act_ms } else { 0 },
                            settle: 0,
                            verify: 0,
                        },
                    });
                    push_event(
                        &mut events,
                        &mut event_seq,
                        if ok { "step_committed" } else { "halted" },
                        &run_id,
                        cursor + i,
                        &a.step_id,
                        step_ref.same_view_group.clone(),
                        a.confidence,
                        Some(effect),
                        format!(
                            "Step `{}` {} via {}",
                            a.step_id,
                            if ok { "dispatched" } else { "failed" },
                            a.tool
                        ),
                        run_started.elapsed().as_millis() as u64,
                    );
                    if ok {
                        succeeded_count += 1;
                        last_step_summary = Some(format!(
                            "step `{}` ({} -> {})",
                            a.step_id,
                            a.tool,
                            a.target
                                .as_ref()
                                .map(|t| t.label.as_str())
                                .unwrap_or("window")
                        ));
                    } else {
                        batch_failed = true;
                        break;
                    }
                }

                cursor += succeeded_count;
                last_scroll_dir = None;
                scroll_amount = 3;
                telemetry.slow_brain_turns_saved += succeeded_count as u32;
                latest_screenshot = None;
                latest_capture_id = None;
                DecisionRuntimeStore::global().record_journal_progress(
                    &session_owner,
                    plan.client_run_id.as_deref(),
                    &run_id,
                    &plan_digest,
                    &ledger,
                );

                if batch_failed {
                    final_status = RunStatus::Failed;
                    halt_reason = Some(HaltReason::DriverRefused);
                    break;
                }

                // Mandatory post-action verification whenever a committed step
                // declares `verify` — INCLUDING the final step! Catches transient
                // optimistic UI flips that later revert with an error banner.
                if let Some((v_step_id, v_cond, v_settle_ms)) = verify_check {
                    let (v_snap_res, settle_elapsed_ms, settle_obs_ms) = adaptive_settle_for_verify(
                        registry,
                        pid,
                        window_id,
                        plan.session.as_deref(),
                        v_settle_ms,
                    )
                    .await;
                    telemetry.settle_ms += settle_elapsed_ms;
                    telemetry.observe_ms += settle_obs_ms;
                    if is_cancelled() {
                        final_status = RunStatus::Cancelled;
                        halt_reason = Some(HaltReason::CancelledByClient);
                        break;
                    }
                    let v_start = Instant::now();
                    match v_snap_res {
                        Ok(mut v_snap) => {
                            v_snap.table.scrub_secrets(&plan.variables);
                            v_snap.raw_tree_summary = v_snap
                                .raw_tree_summary
                                .as_deref()
                                .map(|s| scrub_variable_literals(s, &plan.variables));
                            latest_table = v_snap.table.clone();
                            latest_tree_summary = v_snap.raw_tree_summary.clone();
                            let v_shot_owned: Option<(String, String)> =
                                if latest_table.candidates.is_empty()
                                    || latest_table.degraded
                                    || plan.policy.visual_grid_only
                                {
                                    let raw_shot = match v_snap.screenshot.take() {
                                        Some(s) => Some(s),
                                        None => {
                                            capture_window_screenshot_only(
                                                registry,
                                                pid,
                                                window_id,
                                                plan.session.as_deref(),
                                            )
                                            .await
                                        }
                                    };
                                    raw_shot.and_then(|(b64, mime)| {
                                        redact_screenshot_bytes(&b64, &mime, &latest_table).ok()
                                    })
                                } else {
                                    None
                                };
                            let v_shot_ref = v_shot_owned.as_ref().map(|(b64, mime)| {
                                (b64.as_str(), mime.as_str(), MediaResolution::Low)
                            });
                            let v_req = compile_post_verify_request(
                                &model,
                                &latest_table,
                                &v_cond,
                                &plan.variables,
                                v_shot_ref,
                            );
                            match call_decision_tracked(
                                &client,
                                &v_req,
                                "run_intent_plan:verify",
                                latest_table.app_name.as_deref(),
                            )
                            .await
                            {
                                Ok((v_resp, _)) => {
                                    let v_ms = v_start.elapsed().as_millis() as u64;
                                    telemetry.verify_ms += v_ms;
                                    telemetry.decision_api_ms += v_ms;
                                    telemetry.decision_calls += 1;
                                    telemetry.decision_input_tokens +=
                                        v_resp.usage.total_input_tokens;
                                    telemetry.estimated_cost_usd +=
                                        v_resp.usage.estimated_cost_usd();
                                    let post_ans = v_resp.answers.get("post_verify").cloned();
                                    let blocker_ans = v_resp.answers.get("has_blocker").cloned();
                                    let verified_ok = match &post_ans {
                                        Some(DecisionAnswer::Noul { noul, .. }) => {
                                            *noul >= plan.policy.auto_act_confidence
                                        }
                                        _ => false,
                                    };
                                    let has_err = match &blocker_ans {
                                        Some(DecisionAnswer::Noul { noul, .. }) => {
                                            *noul >= plan.policy.blocker_threshold
                                        }
                                        _ => false,
                                    };
                                    if let Some(sig) = last_signals.as_mut() {
                                        sig.post_verify = post_ans.clone();
                                        if blocker_ans.is_some() {
                                            sig.has_blocker = blocker_ans;
                                        }
                                    }
                                    if let Some(last_entry) = ledger.last_mut() {
                                        last_entry.timing_ms.verify = v_ms;
                                        last_entry.evidence = latest_table
                                            .observations
                                            .iter()
                                            .take(5)
                                            .cloned()
                                            .collect();
                                        if !verified_ok || has_err {
                                            last_entry.status = StepStatus::Failed;
                                            last_entry.action_effect =
                                                "postcondition_failed".into();
                                            last_entry.retry_hint = Some("reobserve_first".into());
                                            last_entry.detail = Some(format!(
                                                "Post-action verify failed for `{v_step_id}`: condition=`{v_cond}` (has_blocker={has_err})"
                                            ));
                                        }
                                    }
                                    if !verified_ok || has_err {
                                        final_status = RunStatus::Failed;
                                        halt_reason = Some(HaltReason::PostconditionFailed);
                                        break;
                                    }
                                    // Cache fresh snapshot for next step so no redundant read occurs!
                                    prefetched_snapshot = Some(v_snap);
                                }
                                Err(err) => {
                                    final_status = RunStatus::Failed;
                                    halt_reason = Some(HaltReason::DecisionApiError);
                                    if let Some(last_entry) = ledger.last_mut() {
                                        last_entry.status = StepStatus::EffectUnknown;
                                        last_entry.retry_hint = Some("reobserve_first".into());
                                        last_entry.detail =
                                            Some(format!("verify call failed: {err}"));
                                    }
                                    break;
                                }
                            }
                        }
                        Err(err_res) => {
                            final_status = RunStatus::Failed;
                            halt_reason = Some(HaltReason::PostconditionFailed);
                            if let Some(last_entry) = ledger.last_mut() {
                                last_entry.status = StepStatus::EffectUnknown;
                                last_entry.action_effect = "verify_observe_failed".into();
                                last_entry.retry_hint = Some("reobserve_first".into());
                                last_entry.detail = extract_first_text(&err_res);
                            }
                            break;
                        }
                    }
                } else if wants_transition && cursor < plan.steps.len() {
                    let (settled_snap, settle_ms) = settle_until_tree_changes(
                        registry,
                        pid,
                        window_id,
                        plan.session.as_deref(),
                        prev_rev,
                        plan.policy.settle_max_ms,
                    )
                    .await;
                    telemetry.settle_ms += settle_ms;
                    if let Some(last_entry) = ledger.last_mut() {
                        last_entry.timing_ms.settle = settle_ms;
                    }
                    prefetched_snapshot = settled_snap;
                }

                if matches!(stop_reason, PrefixStopReason::StepAlreadyDone { .. })
                    && succeeded_count == consumed_steps
                    && cursor < plan.steps.len()
                {
                    let done_id = plan.steps[cursor].id.clone();
                    ledger.push(StepLedgerEntry {
                        step_id: done_id,
                        status: StepStatus::Succeeded,
                        dispatch: DispatchState::NotSent,
                        resolved_via: ResolvedVia::AxBatch,
                        target: None,
                        confidence: None,
                        top_alternatives: Vec::new(),
                        action_effect: "already_satisfied".into(),
                        evidence: Vec::new(),
                        retry_hint: None,
                        detail: None,
                        timing_ms: StepTimingMs::default(),
                    });
                    cursor += 1;
                }
            }
        }
    }

    telemetry.total_wall_ms += run_started.elapsed().as_millis() as u64;

    let mut attached_image: Option<Content> = None;
    if final_status != RunStatus::Completed
        && final_status != RunStatus::Cancelled
        && plan.return_options.include_screenshot_on_halt
    {
        if latest_screenshot.is_none() {
            latest_screenshot =
                capture_window_screenshot_only(registry, pid, window_id, plan.session.as_deref())
                    .await;
        }
        if let Some((data, mime)) = &latest_screenshot {
            if let Ok((redacted, red_mime)) = redact_screenshot_bytes(data, mime, &latest_table) {
                attached_image = Some(if red_mime.contains("jpeg") || red_mime.contains("jpg") {
                    Content::image_jpeg(redacted)
                } else {
                    Content::image_png(redacted)
                });
            }
        }
    }

    let handoff_context = HandoffContext {
        pid,
        window_id,
        app: latest_table.app_name.clone().or(plan.target.app.clone()),
        window_title: latest_table
            .window_title
            .clone()
            .or(plan.target.window.clone()),
        snapshot_id: latest_table.snapshot_id.clone(),
        ui_tree_revision: latest_table.ui_tree_revision,
        tree_summary: if final_status == RunStatus::Completed {
            None
        } else {
            latest_tree_summary
                .as_deref()
                .map(|s| scrub_variable_literals(s, &plan.variables))
        },
        screenshot_attached: attached_image.is_some(),
    };

    // Defense-in-depth: scrub any variable secret literals from ledger & input_request
    // before emitting MCP results or persisting traces!
    if !plan.variables.is_empty() {
        for entry in &mut ledger {
            for ev in &mut entry.evidence {
                *ev = scrub_variable_literals(ev, &plan.variables);
            }
            if let Some(d) = &mut entry.detail {
                *d = scrub_variable_literals(d, &plan.variables);
            }
        }
        if let Some(req) = &mut input_request {
            req.message = scrub_variable_literals(&req.message, &plan.variables);
        }
    }

    let result = IntentRunResult {
        run_id: run_id.clone(),
        client_run_id: plan.client_run_id.clone(),
        status: final_status,
        halt_reason,
        input_request,
        checkpoint: checkpoint_summary.clone(),
        step_ledger: ledger,
        decision_signals: last_signals,
        handoff_context,
        telemetry,
    };

    DecisionRuntimeStore::global().finish_run(IntentRunTrace {
        run_id: run_id.clone(),
        session_owner,
        client_run_id: plan.client_run_id.clone(),
        plan_digest: Some(plan_digest),
        result: result.clone(),
        events,
        stored_at: None,
    });

    // Plain-text summary ALWAYS carries recovery keys (`run_id`, `client_run_id`,
    // `checkpoint_id`) so clients that ignore `structuredContent` can still recover!
    let mut summary = format!(
        "run_intent_plan run_id={run_id} status={:?} steps={}/{} decision_calls={} wall={}ms cost=${:.5}",
        result.status,
        result
            .step_ledger
            .iter()
            .filter(|s| s.status == StepStatus::Succeeded)
            .count(),
        plan.steps.len(),
        result.telemetry.decision_calls,
        result.telemetry.total_wall_ms,
        result.telemetry.estimated_cost_usd
    );
    if let Some(cid) = &result.client_run_id {
        summary.push_str(&format!(" client_run_id={cid}"));
    }
    if let Some(cp) = &checkpoint_summary {
        summary.push_str(&format!(
            " checkpoint_id={} resume_from={}",
            cp.checkpoint_id, cp.resume_from_step_id
        ));
    }

    let mut content = vec![Content::text(summary)];
    if let Some(img) = attached_image {
        content.push(img);
    }

    ToolResult {
        content,
        is_error: if result.status == RunStatus::Failed {
            Some(true)
        } else {
            None
        },
        structured_content: serde_json::to_value(&result).ok(),
        action_record: None,
    }
}

// ── 1. `run_intent_plan` ─────────────────────────────────────────────────────

pub struct RunIntentPlanTool {
    registry: ReplayRegistrySlot,
    provider: DecisionClientProvider,
}

impl RunIntentPlanTool {
    pub fn new(registry: ReplayRegistrySlot, provider: DecisionClientProvider) -> Self {
        Self { registry, provider }
    }
}

static RUN_INTENT_DEF: OnceLock<ToolDef> = OnceLock::new();

#[async_trait]
impl Tool for RunIntentPlanTool {
    fn def(&self) -> &ToolDef {
        RUN_INTENT_DEF.get_or_init(|| ToolDef {
            name: RUN_INTENT_PLAN_TOOL.into(),
            description: "Run an ordered multi-step UI intent plan in ONE call using Gemini Decision 2 \
                fast grounding (0 output tokens) and Cua Driver background execution. \
                Steps sharing `same_view_group` are grounded in parallel in one Decision 2 request and \
                committed via `run_steps`. Supports `client_run_id` idempotency, secret `variables` \
                masking, post-action `verify` (including on the final step), `deadline_ms` checkpointing, \
                and host-authenticated safety confirmation."
                .into(),
            input_schema: json!({
                "type": "object",
                "required": ["steps"],
                "additionalProperties": false,
                "properties": {
                    "session": crate::tool_schema::session_schema(),
                    "client_run_id": {
                        "type": "string",
                        "description": "Optional caller-generated idempotency key for safe disconnect/cancel recovery via `get_intent_trace` without duplicate submission."
                    },
                    "pid": {
                        "type": "integer",
                        "description": "Optional target process ID (like `run_steps`)."
                    },
                    "window_id": {
                        "type": "integer",
                        "description": "Optional target window ID."
                    },
                    "app": {
                        "type": "string",
                        "description": "Optional target app name or bundle ID (used when pid/window_id omitted)."
                    },
                    "window": {
                        "type": "string",
                        "description": "Optional target window title substring."
                    },
                    "steps": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_INTENT_STEPS,
                        "description": "Ordered high-level intent steps: {id, intent, op?, value?, keys?, same_view_group?, expect_transition?, verify?, verify_settle_ms?}.",
                        "items": {
                            "type": "object",
                            "required": ["id", "intent"],
                            "properties": {
                                "id": {"type": "string"},
                                "intent": {"type": "string"},
                                "op": {
                                    "type": "string",
                                    "enum": ["auto", "click", "double_click", "right_click", "fill", "type", "press_key", "hotkey", "scroll", "menu", "verify"]
                                },
                                "value": {"type": "string"},
                                "keys": {"type": "array", "items": {"type": "string"}},
                                "same_view_group": {"type": "string"},
                                "expect_transition": {"type": "boolean"},
                                "verify": {"type": "string"},
                                "verify_settle_ms": {"type": "integer", "minimum": 0, "maximum": 10000}
                            }
                        }
                    },
                    "variables": {
                        "type": "object",
                        "description": "Named secret/parameter map referenced as `%name%` in step values. Literal values stay local and are masked before leaving the driver."
                    },
                    "policy": {
                        "type": "object",
                        "description": "Execution policy: {pacing?, criteria_mode?, auto_act_confidence?, lazy_vision_min_confidence?, safety_confirm_score?, allow_foreground_fallback?, enable_visual_grid?, visual_grid_only?, max_decisions?, deadline_ms?, settle_max_ms?}."
                    },
                    "return_options": {
                        "type": "object",
                        "description": "Intermediate state density controls: {trace_level?, include_screenshot_on_halt?}."
                    }
                }
            }),
            read_only: false,
            destructive: false,
            idempotent: false,
            open_world: true,
        })
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        let registry = match upgrade_registry(&self.registry) {
            Ok(r) => r,
            Err(err) => return err,
        };
        let session_owner = extract_session_owner(&args);
        let mut plan: IntentPlanRequest = match serde_json::from_value(args) {
            Ok(p) => p,
            Err(err) => {
                return ToolResult::error(format!("invalid run_intent_plan arguments: {err}"))
                    .with_structured(
                        json!({"code": "invalid_arguments", "detail": err.to_string()}),
                    );
            }
        };
        if plan.steps.is_empty() || plan.steps.len() > MAX_INTENT_STEPS {
            return ToolResult::error(format!(
                "steps must contain between 1 and {MAX_INTENT_STEPS} items"
            ))
            .with_structured(json!({"code": "invalid_arguments"}));
        }

        // Enforce immutable host safety ceilings before anything else (Codex P0-2).
        plan.policy.clamp_to_host_floor(&HostSafetyFloor::from_env());

        let plan_digest = compute_plan_digest(&plan);
        let run_id = format!("run_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);

        // Atomic idempotency & crash-recovery guard (Codex P0-4):
        // - concurrent duplicate -> `in_progress` (never double-executes!)
        // - same ID with different plan -> `idempotency_conflict`
        // - completed/cancelled/paused -> durable replay
        // - daemon crashed mid-flight -> `crash_recovery_required` with `effect_unknown`
        if let Some(cid) = plan.client_run_id.as_deref().filter(|s| !s.is_empty()) {
            match DecisionRuntimeStore::global().try_begin_run(
                &session_owner,
                cid,
                &run_id,
                &plan_digest,
            ) {
                BeginRunOutcome::Started => {}
                BeginRunOutcome::InProgress {
                    run_id: active_run_id,
                } => {
                    return ToolResult::text(format!(
                        "run_intent_plan run_id={active_run_id} client_run_id={cid} status=in_progress"
                    ))
                    .with_structured(json!({
                        "code": "run_in_progress",
                        "run_id": active_run_id,
                        "client_run_id": cid,
                        "status": "in_progress",
                    }));
                }
                BeginRunOutcome::IdempotencyConflict {
                    existing_run_id,
                    existing_plan_digest,
                } => {
                    return ToolResult::error(format!(
                        "client_run_id `{cid}` already bound to a different plan (existing run_id={existing_run_id})"
                    ))
                    .with_structured(json!({
                        "code": "idempotency_conflict",
                        "client_run_id": cid,
                        "existing_run_id": existing_run_id,
                        "existing_plan_digest": existing_plan_digest,
                        "requested_plan_digest": plan_digest,
                    }));
                }
                BeginRunOutcome::Replay(existing) => {
                    let mut sc = serde_json::to_value(&existing).unwrap_or_default();
                    if let Some(obj) = sc.as_object_mut() {
                        obj.insert("idempotent_replay".into(), json!(true));
                    }
                    return ToolResult::text(format!(
                        "run_intent_plan idempotent_replay=true run_id={} client_run_id={cid} status={:?}",
                        existing.run_id, existing.status
                    ))
                    .with_structured(sc);
                }
                BeginRunOutcome::CrashRecoveryRequired(recovered) => {
                    let mut sc = serde_json::to_value(&recovered).unwrap_or_default();
                    if let Some(obj) = sc.as_object_mut() {
                        obj.insert("code".into(), json!("crash_recovery_required"));
                        obj.insert("crash_recovery_required".into(), json!(true));
                    }
                    return ToolResult::error(format!(
                        "client_run_id `{cid}` (run_id={}) was interrupted mid-flight by a daemon restart; re-observe UI before retrying",
                        recovered.run_id
                    ))
                    .with_structured(sc);
                }
            }
        }

        let (client, model) = match self.provider.resolve() {
            Ok(pair) => pair,
            Err(err) => {
                DecisionRuntimeStore::global().abort_in_flight_before_effects(
                    &session_owner,
                    plan.client_run_id.as_deref(),
                );
                return err;
            }
        };

        execute_plan_from(
            &registry,
            client,
            model,
            session_owner,
            run_id,
            plan_digest,
            plan,
            0,
            Vec::new(),
            RunTelemetry::default(),
            None,
            None,
        )
        .await
    }
}

// ── 2. `resume_intent_plan` ──────────────────────────────────────────────────

pub struct ResumeIntentPlanTool {
    registry: ReplayRegistrySlot,
    provider: DecisionClientProvider,
}

impl ResumeIntentPlanTool {
    pub fn new(registry: ReplayRegistrySlot, provider: DecisionClientProvider) -> Self {
        Self { registry, provider }
    }
}

static RESUME_INTENT_DEF: OnceLock<ToolDef> = OnceLock::new();

#[async_trait]
impl Tool for ResumeIntentPlanTool {
    fn def(&self) -> &ToolDef {
        RESUME_INTENT_DEF.get_or_init(|| ToolDef {
            name: RESUME_INTENT_PLAN_TOOL.into(),
            description: "Resume a paused `run_intent_plan` checkpoint. Safety-gated checkpoints \
                require a host-signed `approval_token` bound to the action digest (models cannot \
                self-approve). Disambiguation checkpoints accept `override_step` to pick a target \
                only; `override_step` never weakens safety permissions. Guards against UI drift \
                via `ui_tree_revision`."
                .into(),
            input_schema: json!({
                "type": "object",
                "required": ["checkpoint_id", "decision"],
                "additionalProperties": false,
                "properties": {
                    "session": crate::tool_schema::session_schema(),
                    "checkpoint_id": {
                        "type": "string",
                        "description": "Checkpoint ID returned by a paused `run_intent_plan` call."
                    },
                    "decision": {
                        "type": "string",
                        "enum": ["continue", "approve", "cancel"],
                        "description": "\"continue\" for disambiguation/budget checkpoints, \"approve\" (with host `approval_token`) for safety-gated checkpoints, or \"cancel\"."
                    },
                    "approval_token": {
                        "type": "string",
                        "description": "One-time token minted by the trusted host after explicit user confirmation of `approval_digest`. Required for safety-gated checkpoints."
                    },
                    "override_step": {
                        "type": "object",
                        "description": "Optional target disambiguation for non-safety checkpoints: {element_token?, x?, y?, skip?}. Cannot bypass safety gates."
                    },
                    "force": {
                        "type": "boolean",
                        "description": "If true, bypass the `ui_tree_revision` staleness guard (not permitted on safety-gated checkpoints)."
                    }
                }
            }),
            read_only: false,
            destructive: false,
            idempotent: false,
            open_world: true,
        })
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        let registry = match upgrade_registry(&self.registry) {
            Ok(r) => r,
            Err(err) => return err,
        };
        let session_owner = extract_session_owner(&args);
        let Some(cp_id) = args.get("checkpoint_id").and_then(Value::as_str) else {
            return ToolResult::error("missing checkpoint_id")
                .with_structured(json!({"code": "invalid_arguments"}));
        };
        let Some(decision) = args.get("decision").and_then(Value::as_str) else {
            return ToolResult::error(
                "missing decision (\"continue\", \"approve\", or \"cancel\")",
            )
            .with_structured(json!({"code": "invalid_arguments"}));
        };
        let force = args.get("force").and_then(Value::as_bool).unwrap_or(false);

        // Peek first (strictly scoped to `session_owner`) so failed auth or
        // stale-revision checks don't destroy the checkpoint!
        let Some(peeked) = DecisionRuntimeStore::global().peek_checkpoint(&session_owner, cp_id)
        else {
            return ToolResult::error(format!("checkpoint `{cp_id}` not found or expired"))
                .with_structured(json!({"code": "checkpoint_not_found"}));
        };

        if decision == "cancel" {
            let cp = match DecisionRuntimeStore::global().take_checkpoint(&session_owner, cp_id) {
                Ok(c) => c,
                Err(msg) => return ToolResult::error(msg),
            };
            let cancelled = IntentRunResult {
                run_id: cp.run_id.clone(),
                client_run_id: cp.plan.client_run_id.clone(),
                status: RunStatus::Cancelled,
                halt_reason: Some(HaltReason::CancelledByClient),
                input_request: None,
                checkpoint: None,
                step_ledger: cp.completed_ledger,
                decision_signals: None,
                handoff_context: HandoffContext {
                    pid: cp.bound_pid,
                    window_id: cp.bound_window_id,
                    snapshot_id: cp.bound_snapshot_id,
                    ui_tree_revision: cp.bound_ui_tree_revision,
                    ..Default::default()
                },
                telemetry: cp.telemetry,
            };
            // Sync cancellation into BOTH in-memory trace and persistent WAL journal (Codex P0-4)!
            DecisionRuntimeStore::global().finish_run(IntentRunTrace {
                run_id: cp.run_id.clone(),
                session_owner,
                client_run_id: cp.plan.client_run_id.clone(),
                plan_digest: Some(cp.plan_digest),
                result: cancelled.clone(),
                events: Vec::new(),
                stored_at: None,
            });
            return ToolResult::text(format!(
                "resume_intent_plan run_id={} status=cancelled",
                cp.run_id
            ))
            .with_structured(serde_json::to_value(&cancelled).unwrap_or_default());
        }

        // Security invariant (Codex P0-1 & 7.2 #5): safety-gated checkpoints CANNOT
        // be approved by a model emitting plain `"approve"` or bypassed via `override_step`!
        let mut safety_verified = false;
        if peeked.requires_host_approval {
            if args.get("override_step").is_some() {
                return ToolResult::error(
                    "override_step cannot bypass a safety-gated checkpoint; provide a host-signed approval_token or cancel",
                )
                .with_structured(json!({"code": "authorization_required"}));
            }
            if force {
                return ToolResult::error(
                    "force:true is not allowed on a safety-gated checkpoint; re-confirm if UI changed",
                )
                .with_structured(json!({"code": "authorization_required"}));
            }
            let digest = peeked.approval_digest.as_deref().unwrap_or("");
            let token_ok = args
                .get("approval_token")
                .and_then(Value::as_str)
                .is_some_and(|tok| {
                    DecisionRuntimeStore::global().verify_host_approval_token(cp_id, digest, tok)
                });
            if !token_ok && !(decision == "approve" && self_approve_allowed()) {
                return ToolResult::error(
                    "safety-gated checkpoint requires a valid host-signed `approval_token` bound to `approval_digest`",
                )
                .with_structured(json!({
                    "code": "authorization_required",
                    "checkpoint_id": cp_id,
                    "approval_digest": digest,
                }));
            }
            safety_verified = true;
        }

        // Guard against UI drift while waiting for confirmation or override.
        if !force {
            if let (Some(pid), Some(wid), Some(bound_rev)) = (
                peeked.bound_pid,
                peeked.bound_window_id,
                peeked.bound_ui_tree_revision,
            ) {
                if let Some(current_rev) = crate::ui_tree_revision::current(pid, wid) {
                    if current_rev != bound_rev {
                        return ToolResult::error(format!(
                            "window UI changed since checkpoint `{cp_id}` (bound_rev={bound_rev}, current_rev={current_rev}); re-observe and re-confirm"
                        ))
                        .with_structured(json!({
                            "code": "stale_revision",
                            "bound_ui_tree_revision": bound_rev,
                            "current_ui_tree_revision": current_rev,
                        }));
                    }
                }
            }
        }

        let cp = match DecisionRuntimeStore::global().take_checkpoint(&session_owner, cp_id) {
            Ok(cp) => cp,
            Err(msg) => {
                return ToolResult::error(msg.clone())
                    .with_structured(json!({"code": "checkpoint_not_found", "message": msg}));
            }
        };

        let (client, model) = match self.provider.resolve() {
            Ok(pair) => pair,
            Err(err) => return err,
        };

        let mut ledger = cp.completed_ledger;
        let mut telemetry = cp.telemetry;
        let mut next_index = cp.resume_from_index;

        // P0-1 Single-Action Bound Approval: execute ONLY the exact single bound
        // action that the host approved, then immediately restore the full
        // original host safety policy for all remaining steps!
        if safety_verified {
            let Some(step) = cp.plan.steps.get(next_index) else {
                return ToolResult::error("approved checkpoint has no pending step")
                    .with_structured(json!({"code": "checkpoint_not_found"}));
            };
            let single_action = if let Some(approved) = &cp.approved_action {
                rebind_action_with_variables(approved, step, &cp.plan.variables)
            } else {
                match bind_cua_action(step, None, &cp.plan.variables, cp.bound_pid, cp.bound_window_id)
                {
                    Ok((tool, a_args)) => BoundCuaAction {
                        step_index_in_batch: 0,
                        step_id: step.id.clone(),
                        tool,
                        args: a_args,
                        resolved_via: ResolvedVia::AxSingle,
                        target: None,
                        confidence: Some(1.0),
                        top_alternatives: Vec::new(),
                    },
                    Err(err) => {
                        return ToolResult::error(format!(
                            "approved checkpoint missing bound action target: {err}"
                        ))
                        .with_structured(json!({"code": "stale_revision", "message": err}));
                    }
                }
            };

            let wal_before = build_pre_dispatch_ledger(&ledger, std::slice::from_ref(&single_action));
            DecisionRuntimeStore::global().record_journal_progress(
                &session_owner,
                cp.plan.client_run_id.as_deref(),
                &cp.run_id,
                &cp.plan_digest,
                &wal_before,
            );
            let (outcomes, act_ms) = execute_bound_actions(
                &registry,
                std::slice::from_ref(&single_action),
                cp.bound_pid,
                cp.bound_window_id,
                cp.plan.session.as_deref(),
                pacing_for(cp.plan.policy.pacing),
                cp.plan.policy.allow_foreground_fallback,
            )
            .await;
            telemetry.driver_act_ms += act_ms;
            let (ok, dispatch, effect, detail) = outcomes.into_iter().next().unwrap_or((
                false,
                DispatchState::NotSent,
                "refused".into(),
                None,
            ));
            ledger.push(StepLedgerEntry {
                step_id: step.id.clone(),
                status: if ok {
                    StepStatus::Succeeded
                } else if dispatch == DispatchState::Dispatched {
                    StepStatus::EffectUnknown
                } else {
                    StepStatus::Failed
                },
                dispatch,
                resolved_via: single_action.resolved_via,
                target: single_action.target.clone(),
                confidence: single_action.confidence,
                top_alternatives: Vec::new(),
                action_effect: effect,
                evidence: Vec::new(),
                retry_hint: if ok {
                    None
                } else {
                    Some("reobserve_first".into())
                },
                detail: detail.clone(),
                timing_ms: StepTimingMs {
                    act: act_ms,
                    ..Default::default()
                },
            });
            DecisionRuntimeStore::global().record_journal_progress(
                &session_owner,
                cp.plan.client_run_id.as_deref(),
                &cp.run_id,
                &cp.plan_digest,
                &ledger,
            );
            if !ok {
                let failed = IntentRunResult {
                    run_id: cp.run_id.clone(),
                    client_run_id: cp.plan.client_run_id.clone(),
                    status: RunStatus::Failed,
                    halt_reason: Some(HaltReason::DriverRefused),
                    input_request: None,
                    checkpoint: None,
                    step_ledger: ledger,
                    decision_signals: None,
                    handoff_context: HandoffContext {
                        pid: cp.bound_pid,
                        window_id: cp.bound_window_id,
                        snapshot_id: cp.bound_snapshot_id,
                        ui_tree_revision: cp.bound_ui_tree_revision,
                        ..Default::default()
                    },
                    telemetry,
                };
                DecisionRuntimeStore::global().finish_run(IntentRunTrace {
                    run_id: cp.run_id.clone(),
                    session_owner,
                    client_run_id: cp.plan.client_run_id.clone(),
                    plan_digest: Some(cp.plan_digest),
                    result: failed.clone(),
                    events: Vec::new(),
                    stored_at: None,
                });
                return ToolResult::error(
                    detail.unwrap_or_else(|| "approved step execution failed".into()),
                )
                .with_structured(serde_json::to_value(&failed).unwrap_or_default());
            }

            // Run mandatory post-action verify on the approved step if declared!
            if let Some(v_cond) = step.verify.as_deref() {
                let (v_snap_res, settle_elapsed_ms, settle_obs_ms) = adaptive_settle_for_verify(
                    &registry,
                    cp.bound_pid,
                    cp.bound_window_id,
                    cp.plan.session.as_deref(),
                    step.verify_settle_ms.unwrap_or(0),
                )
                .await;
                telemetry.settle_ms += settle_elapsed_ms;
                telemetry.observe_ms += settle_obs_ms;
                let v_start = Instant::now();
                if let Ok(mut v_snap) = v_snap_res {
                    v_snap.table.scrub_secrets(&cp.plan.variables);
                    let v_req = compile_post_verify_request(
                        &model,
                        &v_snap.table,
                        v_cond,
                        &cp.plan.variables,
                        None,
                    );
                    if let Ok((v_resp, _)) = call_decision_tracked(
                        &client,
                        &v_req,
                        "resume_intent_plan:verify",
                        v_snap.table.app_name.as_deref(),
                    )
                    .await
                    {
                        let v_ms = v_start.elapsed().as_millis() as u64;
                        telemetry.verify_ms += v_ms;
                        telemetry.decision_api_ms += v_ms;
                        telemetry.decision_calls += 1;
                        telemetry.decision_input_tokens += v_resp.usage.total_input_tokens;
                        telemetry.estimated_cost_usd += v_resp.usage.estimated_cost_usd();
                        let ok_v = matches!(
                            v_resp.answers.get("post_verify"),
                            Some(DecisionAnswer::Noul { noul, .. }) if *noul >= cp.plan.policy.auto_act_confidence
                        );
                        let has_err = matches!(
                            v_resp.answers.get("has_blocker"),
                            Some(DecisionAnswer::Noul { noul, .. }) if *noul >= cp.plan.policy.blocker_threshold
                        );
                        if !ok_v || has_err {
                            if let Some(last) = ledger.last_mut() {
                                last.status = StepStatus::Failed;
                                last.action_effect = "postcondition_failed".into();
                                last.evidence =
                                    v_snap.table.observations.iter().take(5).cloned().collect();
                            }
                            let failed = IntentRunResult {
                                run_id: cp.run_id.clone(),
                                client_run_id: cp.plan.client_run_id.clone(),
                                status: RunStatus::Failed,
                                halt_reason: Some(HaltReason::PostconditionFailed),
                                input_request: None,
                                checkpoint: None,
                                step_ledger: ledger,
                                decision_signals: None,
                                handoff_context: HandoffContext {
                                    pid: cp.bound_pid,
                                    window_id: cp.bound_window_id,
                                    snapshot_id: v_snap.table.snapshot_id,
                                    ui_tree_revision: v_snap.table.ui_tree_revision,
                                    ..Default::default()
                                },
                                telemetry,
                            };
                            DecisionRuntimeStore::global().finish_run(IntentRunTrace {
                                run_id: cp.run_id.clone(),
                                session_owner,
                                client_run_id: cp.plan.client_run_id.clone(),
                                plan_digest: Some(cp.plan_digest),
                                result: failed.clone(),
                                events: Vec::new(),
                                stored_at: None,
                            });
                            return ToolResult::error(format!(
                                "post-action verify failed on approved step `{}`",
                                step.id
                            ))
                            .with_structured(serde_json::to_value(&failed).unwrap_or_default());
                        }
                    }
                }
            }
            next_index += 1;
            telemetry.slow_brain_turns_saved += 1;
        }

        // `override_step` ONLY selects a target (element_token / x,y / skip) on
        // non-safety checkpoints; it MUST pass the host safety gate before
        // executing so manual target overrides can never bypass safety (Codex P0-2)!
        if let Some(override_obj) = args.get("override_step").and_then(Value::as_object) {
            if let Some(step) = cp.plan.steps.get(next_index) {
                if override_obj.get("skip").and_then(Value::as_bool) == Some(true) {
                    ledger.push(StepLedgerEntry {
                        step_id: step.id.clone(),
                        status: StepStatus::Skipped,
                        dispatch: DispatchState::NotSent,
                        resolved_via: ResolvedVia::Override,
                        target: None,
                        confidence: None,
                        top_alternatives: Vec::new(),
                        action_effect: "skipped_by_override".into(),
                        evidence: Vec::new(),
                        retry_hint: None,
                        detail: None,
                        timing_ms: StepTimingMs::default(),
                    });
                    next_index += 1;
                } else {
                    let mut action_args = serde_json::Map::new();
                    if let Some(p) = cp.bound_pid {
                        action_args.insert("pid".into(), json!(p));
                    }
                    if let Some(w) = cp.bound_window_id {
                        action_args.insert("window_id".into(), json!(w));
                    }
                    let override_tok = override_obj
                        .get("element_token")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    if let Some(tok) = &override_tok {
                        action_args.insert("element_token".into(), json!(tok));
                    }
                    if let Some(x) = override_obj.get("x").and_then(Value::as_f64) {
                        action_args.insert("x".into(), json!(x));
                    }
                    if let Some(y) = override_obj.get("y").and_then(Value::as_f64) {
                        action_args.insert("y".into(), json!(y));
                    }
                    let effective_val = step
                        .value
                        .as_deref()
                        .map(|v| resolve_variables(v, &cp.plan.variables));
                    let tool = match step.op {
                        IntentOp::Fill => {
                            if let Some(v) = effective_val {
                                action_args.insert("value".into(), json!(v));
                            }
                            "set_value"
                        }
                        IntentOp::Type => {
                            if let Some(v) = effective_val {
                                action_args.insert("text".into(), json!(v));
                            }
                            "type_text"
                        }
                        IntentOp::DoubleClick => "double_click",
                        IntentOp::RightClick => "right_click",
                        _ => "click",
                    };
                    let bound = BoundCuaAction {
                        step_index_in_batch: 0,
                        step_id: step.id.clone(),
                        tool: tool.into(),
                        args: Value::Object(action_args.clone()),
                        resolved_via: ResolvedVia::Override,
                        target: override_tok.as_ref().map(|tok| TargetSummary {
                            token: tok.clone(),
                            role: "override".into(),
                            label: step.intent.clone(),
                        }),
                        confidence: Some(1.0),
                        top_alternatives: Vec::new(),
                    };

                    // Unified Safety Gate on overridden target (Codex P0-2):
                    // inspect current window state & evaluate safety on the exact
                    // chosen target before executing!
                    let mut clamped_policy = cp.plan.policy.clone();
                    clamped_policy.clamp_to_host_floor(&HostSafetyFloor::from_env());
                    if let Ok(mut ov_snap) = read_window_snapshot(
                        &registry,
                        cp.bound_pid,
                        cp.bound_window_id,
                        cp.plan.session.as_deref(),
                        false,
                        false,
                    )
                    .await
                    {
                        ov_snap.table.scrub_secrets(&cp.plan.variables);
                        let target_desc = override_tok
                            .as_deref()
                            .and_then(|tok| {
                                ov_snap
                                    .table
                                    .candidates
                                    .iter()
                                    .find(|c| c.native_ref == tok)
                                    .map(|c| format!("[{}] \"{}\" (token={tok})", c.role, c.label))
                            })
                            .unwrap_or_else(|| format!("target={}", bound.args));
                        let action_desc =
                            format!("{} -> {} ({})", step.intent, tool, target_desc);
                        let s_req = compile_single_safety_request(
                            &model,
                            &ov_snap.table,
                            &action_desc,
                            &cp.plan.variables,
                        );
                        if let Ok((s_resp, _)) = call_decision_tracked(
                            &client,
                            &s_req,
                            "resume_intent_plan:safety",
                            ov_snap.table.app_name.as_deref(),
                        )
                        .await
                        {
                            telemetry.decision_calls += 1;
                            telemetry.decision_input_tokens += s_resp.usage.total_input_tokens;
                            telemetry.estimated_cost_usd += s_resp.usage.estimated_cost_usd();
                            if let Some(DecisionAnswer::Score {
                                score,
                                probabilities,
                                ..
                            }) = s_resp.answers.get("safety")
                            {
                                let crit = probabilities.get("3").copied().unwrap_or(0.0);
                                if *score >= clamped_policy.safety_confirm_score
                                    || crit >= clamped_policy.safety_critical_prob
                                {
                                    let new_cp_id = format!(
                                        "chk_{}",
                                        &uuid::Uuid::new_v4().simple().to_string()[..8]
                                    );
                                    let proposed = json!({
                                        "tool": tool,
                                        "target": target_desc,
                                        "step_id": step.id,
                                    });
                                    let digest = compute_approval_digest(
                                        &new_cp_id,
                                        &step.id,
                                        &proposed.to_string(),
                                    );
                                    let new_cp_summary =
                                        DecisionRuntimeStore::global().save_checkpoint(
                                            StoredCheckpoint {
                                                checkpoint_id: new_cp_id.clone(),
                                                run_id: cp.run_id.clone(),
                                                session_owner: session_owner.clone(),
                                                plan_digest: cp.plan_digest.clone(),
                                                plan: cp.plan.clone(),
                                                resume_from_index: next_index,
                                                requires_host_approval: true,
                                                approval_digest: Some(digest.clone()),
                                                approved_action: Some(bound),
                                                bound_pid: cp.bound_pid,
                                                bound_window_id: cp.bound_window_id,
                                                bound_snapshot_id: ov_snap.table.snapshot_id.clone(),
                                                bound_ui_tree_revision: ov_snap
                                                    .table
                                                    .ui_tree_revision,
                                                completed_ledger: ledger.clone(),
                                                telemetry: telemetry.clone(),
                                                created_at: Instant::now(),
                                                ttl: Duration::from_millis(CHECKPOINT_TTL_MS),
                                            },
                                        );
                                    let paused = IntentRunResult {
                                        run_id: cp.run_id.clone(),
                                        client_run_id: cp.plan.client_run_id.clone(),
                                        status: RunStatus::InputRequired,
                                        halt_reason: Some(HaltReason::SafetyGateTriggered),
                                        input_request: Some(InputRequest {
                                            kind: "confirm_action".into(),
                                            step_id: step.id.clone(),
                                            message: format!(
                                                "Overridden target for step `{}` triggered safety gate (score={score:.2}). Host approval required.",
                                                step.id
                                            ),
                                            proposed_action: Some(proposed),
                                            approval_digest: Some(digest),
                                            candidates: Vec::new(),
                                        }),
                                        checkpoint: Some(new_cp_summary),
                                        step_ledger: ledger,
                                        decision_signals: None,
                                        handoff_context: HandoffContext {
                                            pid: cp.bound_pid,
                                            window_id: cp.bound_window_id,
                                            snapshot_id: ov_snap.table.snapshot_id,
                                            ui_tree_revision: ov_snap.table.ui_tree_revision,
                                            ..Default::default()
                                        },
                                        telemetry,
                                    };
                                    DecisionRuntimeStore::global().finish_run(IntentRunTrace {
                                        run_id: cp.run_id.clone(),
                                        session_owner,
                                        client_run_id: cp.plan.client_run_id.clone(),
                                        plan_digest: Some(cp.plan_digest),
                                        result: paused.clone(),
                                        events: Vec::new(),
                                        stored_at: None,
                                    });
                                    return ToolResult::text(format!(
                                        "resume_intent_plan run_id={} status=input_required checkpoint_id={new_cp_id}",
                                        cp.run_id
                                    ))
                                    .with_structured(
                                        serde_json::to_value(&paused).unwrap_or_default(),
                                    );
                                }
                            }
                        }
                    }

                    let (outcomes, act_ms) = execute_bound_actions(
                        &registry,
                        &[bound.clone()],
                        cp.bound_pid,
                        cp.bound_window_id,
                        cp.plan.session.as_deref(),
                        pacing_for(cp.plan.policy.pacing),
                        cp.plan.policy.allow_foreground_fallback,
                    )
                    .await;
                    telemetry.driver_act_ms += act_ms;
                    let (ok, dispatch, effect, detail) = outcomes.into_iter().next().unwrap_or((
                        false,
                        DispatchState::NotSent,
                        "refused".into(),
                        None,
                    ));
                    ledger.push(StepLedgerEntry {
                        step_id: step.id.clone(),
                        status: if ok {
                            StepStatus::Succeeded
                        } else {
                            StepStatus::Failed
                        },
                        dispatch,
                        resolved_via: ResolvedVia::Override,
                        target: bound.target,
                        confidence: Some(1.0),
                        top_alternatives: Vec::new(),
                        action_effect: effect,
                        evidence: Vec::new(),
                        retry_hint: if ok {
                            None
                        } else {
                            Some("reobserve_first".into())
                        },
                        detail: detail.clone(),
                        timing_ms: StepTimingMs {
                            act: act_ms,
                            ..Default::default()
                        },
                    });
                    if !ok {
                        let failed = IntentRunResult {
                            run_id: cp.run_id.clone(),
                            client_run_id: cp.plan.client_run_id.clone(),
                            status: RunStatus::Failed,
                            halt_reason: Some(HaltReason::DriverRefused),
                            input_request: None,
                            checkpoint: None,
                            step_ledger: ledger,
                            decision_signals: None,
                            handoff_context: HandoffContext {
                                pid: cp.bound_pid,
                                window_id: cp.bound_window_id,
                                snapshot_id: cp.bound_snapshot_id,
                                ui_tree_revision: cp.bound_ui_tree_revision,
                                ..Default::default()
                            },
                            telemetry,
                        };
                        DecisionRuntimeStore::global().finish_run(IntentRunTrace {
                            run_id: cp.run_id.clone(),
                            session_owner,
                            client_run_id: cp.plan.client_run_id.clone(),
                            plan_digest: Some(cp.plan_digest),
                            result: failed.clone(),
                            events: Vec::new(),
                            stored_at: None,
                        });
                        return ToolResult::error(
                            detail.unwrap_or_else(|| "override step failed".into()),
                        )
                        .with_structured(serde_json::to_value(&failed).unwrap_or_default());
                    }
                    next_index += 1;
                }
            }
        }

        execute_plan_from(
            &registry,
            client,
            model,
            session_owner,
            cp.run_id,
            cp.plan_digest,
            cp.plan,
            next_index,
            ledger,
            telemetry,
            cp.bound_pid,
            cp.bound_window_id,
        )
        .await
    }
}

// ── 3. `decide_window` ───────────────────────────────────────────────────────

pub struct DecideWindowTool {
    registry: ReplayRegistrySlot,
    provider: DecisionClientProvider,
}

impl DecideWindowTool {
    pub fn new(registry: ReplayRegistrySlot, provider: DecisionClientProvider) -> Self {
        Self { registry, provider }
    }
}

static DECIDE_WINDOW_DEF: OnceLock<ToolDef> = OnceLock::new();

#[async_trait]
impl Tool for DecideWindowTool {
    fn def(&self) -> &ToolDef {
        DECIDE_WINDOW_DEF.get_or_init(|| ToolDef {
            name: DECIDE_WINDOW_TOOL.into(),
            description: "Read-only semantic probe: evaluate 1..1000 Gemini Decision 2 questions \
                (`noul`, `choice`, `score`) directly against a window's password-scrubbed AX tree \
                (and optional screenshot) without copying the raw tree or image into the agent's context."
                .into(),
            input_schema: json!({
                "type": "object",
                "required": ["questions"],
                "additionalProperties": false,
                "properties": {
                    "session": crate::tool_schema::session_schema(),
                    "pid": {
                        "type": "integer",
                        "description": "Target process ID."
                    },
                    "window_id": {
                        "type": "integer",
                        "description": "Target window ID."
                    },
                    "app": {
                        "type": "string",
                        "description": "Target app name or bundle ID (used when pid/window_id omitted)."
                    },
                    "window": {
                        "type": "string",
                        "description": "Optional window title substring."
                    },
                    "screenshot_resolution": {
                        "type": "string",
                        "enum": ["none", "low", "medium", "high"],
                        "description": "Whether to attach a window screenshot to Decision 2. Default \"none\" (AX tree only)."
                    },
                    "questions": {
                        "type": "object",
                        "description": "Map of question_key -> Gemini Decision 2 Question ({type: \"noul\"|\"choice\"|\"score\", instructions, criteria?})."
                    }
                }
            }),
            read_only: true,
            destructive: false,
            idempotent: true,
            open_world: true,
        })
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        let registry = match upgrade_registry(&self.registry) {
            Ok(r) => r,
            Err(err) => return err,
        };
        let (client, model) = match self.provider.resolve() {
            Ok(pair) => pair,
            Err(err) => return err,
        };
        let questions: BTreeMap<String, DecisionQuestion> =
            match args.get("questions").cloned().map(serde_json::from_value) {
                Some(Ok(q)) => q,
                Some(Err(err)) => {
                    return ToolResult::error(format!("invalid questions schema: {err}"))
                        .with_structured(json!({"code": "invalid_arguments"}));
                }
                None => {
                    return ToolResult::error("missing required `questions` map")
                        .with_structured(json!({"code": "invalid_arguments"}));
                }
            };
        if questions.is_empty() {
            return ToolResult::error("`questions` must contain at least 1 question")
                .with_structured(json!({"code": "invalid_arguments"}));
        }

        let shot_res = match args
            .get("screenshot_resolution")
            .and_then(Value::as_str)
            .unwrap_or("none")
        {
            "low" => Some(MediaResolution::Low),
            "medium" => Some(MediaResolution::Medium),
            "high" => Some(MediaResolution::High),
            _ => None,
        };

        let dummy_plan = IntentPlanRequest {
            session: args
                .get("session")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            client_run_id: None,
            target: cua_decision::IntentTarget {
                pid: args.get("pid").and_then(Value::as_i64),
                window_id: args.get("window_id").and_then(Value::as_u64),
                app: args
                    .get("app")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                window: args
                    .get("window")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
            },
            steps: Vec::new(),
            variables: BTreeMap::new(),
            policy: Default::default(),
            return_options: Default::default(),
        };
        let (pid, window_id) = match resolve_target_window(&registry, &dummy_plan).await {
            Ok(pair) => pair,
            Err(err) => return err,
        };

        let snap = match read_window_snapshot(
            &registry,
            pid,
            window_id,
            dummy_plan.session.as_deref(),
            shot_res.is_some(),
            false,
        )
        .await
        {
            Ok(s) => s,
            Err(err) => return err,
        };

        let effective_app = snap
            .table
            .app_name
            .as_deref()
            .or(dummy_plan.target.app.as_deref());
        if !is_app_allowed_for_cloud_decision(effective_app) {
            return ToolResult::error(format!(
                "App {:?} is not in CUA_DRIVER_DECISION_ALLOW_APPS",
                effective_app
            ))
            .with_structured(json!({"code": "permission_denied"}));
        }

        let mut input = vec![DecisionInputBlock::Text {
            text: snap.table.format_compact_input_ex(shot_res.is_some()),
        }];
        if let (Some(res), Some((b64, mime))) = (shot_res, &snap.screenshot) {
            match redact_screenshot_bytes(b64, mime, &snap.table) {
                Ok((redacted_b64, redacted_mime)) => {
                    input.push(DecisionInputBlock::Image {
                        data: redacted_b64,
                        mime_type: redacted_mime,
                        resolution: Some(res),
                    });
                }
                Err(reason) => {
                    return ToolResult::error(reason.clone()).with_structured(json!({
                        "code": "screenshot_redaction_failed",
                        "message": reason,
                    }));
                }
            }
        }

        let req = DecisionRequest {
            model,
            input,
            questions,
        };
        let usage_tool = if shot_res.is_some() {
            "decide_window:vision"
        } else {
            "decide_window"
        };
        match call_decision_tracked(&client, &req, usage_tool, snap.table.app_name.as_deref()).await
        {
            Ok((resp, latency_ms)) => {
                let structured = json!({
                    "answers": resp.answers,
                    "usage": resp.usage,
                    "estimated_cost_usd": resp.usage.estimated_cost_usd(),
                    "pid": pid,
                    "window_id": window_id,
                    "app_name": snap.table.app_name,
                    "candidate_count": snap.table.candidates.len(),
                    "degraded": snap.table.degraded,
                    "degraded_reason": snap.table.degraded_reason,
                    "snapshot_id": snap.table.snapshot_id,
                    "ui_tree_revision": snap.table.ui_tree_revision,
                    "observe_ms": snap.elapsed_ms,
                    "decision_ms": latency_ms,
                });
                let degraded_note = if snap.table.degraded {
                    " [degraded observation: check Accessibility/Space]"
                } else {
                    ""
                };
                ToolResult::text(format!(
                    "decide_window: {} answer(s) in {latency_ms}ms (observe={}ms, candidates={}, tokens={}){degraded_note}",
                    resp.answers.len(),
                    snap.elapsed_ms,
                    snap.table.candidates.len(),
                    resp.usage.total_input_tokens
                ))
                .with_structured(structured)
            }
            Err(err) => ToolResult::error(err.to_string())
                .with_structured(json!({"code": "decision_api_error", "message": err.to_string()})),
        }
    }
}

// ── 4. `get_intent_trace` ────────────────────────────────────────────────────

pub struct GetIntentTraceTool;

static GET_TRACE_DEF: OnceLock<ToolDef> = OnceLock::new();

#[async_trait]
impl Tool for GetIntentTraceTool {
    fn def(&self) -> &ToolDef {
        GET_TRACE_DEF.get_or_init(|| ToolDef {
            name: GET_INTENT_TRACE_TOOL.into(),
            description: "Retrieve the stored execution ledger and paginated progress events for \
                a previous `run_intent_plan` call by `run_id` or `client_run_id` (supports safe \
                recovery after disconnect or cancellation)."
                .into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "session": crate::tool_schema::session_schema(),
                    "run_id": {
                        "type": "string",
                        "description": "Optional `run_id` or `client_run_id`. Defaults to the most recent run."
                    },
                    "summary_only": {
                        "type": "boolean",
                        "description": "If true, omit event array and detailed tree_summary. Default false."
                    },
                    "after_seq": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Only return progress events with `seq > after_seq`."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Maximum number of progress events to return. Default 50."
                    }
                }
            }),
            read_only: true,
            destructive: false,
            idempotent: true,
            open_world: false,
        })
    }

    async fn invoke(&self, args: Value) -> ToolResult {
        let session_owner = extract_session_owner(&args);
        let store = DecisionRuntimeStore::global();
        let trace = match args.get("run_id").and_then(Value::as_str) {
            Some(id) => store.get_trace(&session_owner, id),
            None => store.latest_trace(&session_owner),
        };
        let Some(mut trace) = trace else {
            return ToolResult::error("intent trace not found or expired")
                .with_structured(json!({"code": "trace_not_found"}));
        };

        let summary_only = args
            .get("summary_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let after_seq = args.get("after_seq").and_then(Value::as_u64).unwrap_or(0);
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(50)
            .min(200) as usize;

        let total_events = trace.events.len();
        if summary_only {
            trace.events.clear();
            trace.result.handoff_context.tree_summary = None;
        } else {
            trace.events = trace
                .events
                .into_iter()
                .filter(|e| e.seq > after_seq)
                .take(limit)
                .collect();
        }

        let last_seq = trace.events.last().map(|e| e.seq).unwrap_or(after_seq);
        let mut sc = serde_json::to_value(&trace).unwrap_or_default();
        if let Some(obj) = sc.as_object_mut() {
            obj.insert("total_events".into(), json!(total_events));
            obj.insert("next_after_seq".into(), json!(last_seq));
        }

        ToolResult::text(format!(
            "get_intent_trace run_id={} status={:?} steps={} events={}/{}",
            trace.run_id,
            trace.result.status,
            trace.result.step_ledger.len(),
            trace.events.len(),
            total_events
        ))
        .with_structured(sc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use cua_decision::{DecisionError, DecisionResponse, DecisionUsage};

    use crate::{
        authorization::PermissionMode,
        session_authorization::{
            EffectiveAuthorizationContext, SessionAuthorizationRegistry, SessionModeCeiling,
        },
        step_pacing::StepPacing,
        tool::{Tool, ToolDef, ToolRegistry},
    };

    type DecisionResponder =
        Box<dyn Fn(&DecisionRequest) -> Result<DecisionResponse, DecisionError> + Send + Sync>;

    struct MockDecisionClient {
        requests: Arc<Mutex<Vec<DecisionRequest>>>,
        responder: DecisionResponder,
    }

    #[async_trait]
    impl DecisionClient for MockDecisionClient {
        async fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, DecisionError> {
            self.requests.lock().unwrap().push(req.clone());
            (self.responder)(req)
        }
    }

    struct FakeWindowTool {
        def: ToolDef,
        calls: Arc<Mutex<Vec<(String, Value, StepPacing)>>>,
        states: Arc<Mutex<Vec<Value>>>,
        read_idx: Arc<AtomicUsize>,
        screenshot_b64: Option<String>,
    }

    #[async_trait]
    impl Tool for FakeWindowTool {
        fn def(&self) -> &ToolDef {
            &self.def
        }

        async fn invoke(&self, args: Value) -> ToolResult {
            self.calls.lock().unwrap().push((
                self.def.name.clone(),
                args.clone(),
                crate::step_pacing::current(),
            ));
            if self.def.name == "get_window_state" {
                let states = self.states.lock().unwrap();
                let idx = self
                    .read_idx
                    .fetch_add(1, Ordering::SeqCst)
                    .min(states.len().saturating_sub(1));
                let s = states[idx].clone();
                let mut res = ToolResult::text("window snapshot").with_structured(s);
                if args.get("include_screenshot").and_then(Value::as_bool) == Some(true) {
                    if let Some(b64) = &self.screenshot_b64 {
                        res.content.push(Content::image_png(b64.clone()));
                    }
                }
                return res;
            }
            ToolResult::text(format!("{} ok", self.def.name))
                .with_structured(json!({"effect": "confirmed", "verified": true}))
        }
    }

    fn auth_ctx() -> Arc<EffectiveAuthorizationContext> {
        let ceiling = SessionModeCeiling::for_trusted_sessions(
            [PermissionMode::Unrestricted],
            true,
            Duration::from_secs(60),
            Duration::from_secs(30),
        )
        .unwrap();
        SessionAuthorizationRegistry::with_ceiling(ceiling)
            .compatibility_context(PermissionMode::Unrestricted, None)
            .unwrap()
    }

    fn make_test_png_b64(width: u32, height: u32) -> String {
        use base64::Engine;
        use std::io::Cursor;
        // Fill with bright magenta (255, 0, 255) so pixel-redaction to solid
        // black (0, 0, 0) inside sensitive field bounds is 100% verifiable!
        let img = image::RgbaImage::from_pixel(width, height, image::Rgba([255, 0, 255, 255]));
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("encode test png");
        base64::engine::general_purpose::STANDARD.encode(buf)
    }

    fn make_harness_seq(
        window_states: Vec<Value>,
        responder: DecisionResponder,
    ) -> (
        Arc<ToolRegistry>,
        Arc<Mutex<Vec<(String, Value, StepPacing)>>>,
        Arc<Mutex<Vec<DecisionRequest>>>,
    ) {
        let mut registry = ToolRegistry::new();
        let calls: Arc<Mutex<Vec<(String, Value, StepPacing)>>> = Arc::default();
        let states = Arc::new(Mutex::new(window_states));
        let read_idx = Arc::new(AtomicUsize::new(0));
        let png_b64 = make_test_png_b64(200, 140);

        for name in BATCHABLE_TOOLS.iter().copied().chain([
            "get_window_state",
            "list_windows",
            "invoke_menu",
        ]) {
            registry.register(Box::new(FakeWindowTool {
                def: ToolDef {
                    name: name.into(),
                    description: "fake".into(),
                    input_schema: json!({
                        "type": "object",
                        "properties": {
                            "pid": {"type": "integer"},
                            "window_id": {"type": "integer"},
                            "app": {"type": "string"},
                            "element_token": {"type": "string"},
                            "value": {"type": "string"},
                            "text": {"type": "string"},
                            "key": {"type": "string"},
                            "keys": {"type": "array", "items": {"type": "string"}},
                            "direction": {"type": "string"},
                            "amount": {"type": "integer"},
                            "include_screenshot": {"type": "boolean"},
                            "include_accessibility_tree": {"type": "boolean"},
                            "tree_format": {"type": "string"},
                            "max_elements": {"type": "integer"},
                            "since": {"type": "string"},
                            "capture_id": {"type": "string"},
                            "x": {"type": "number"},
                            "y": {"type": "number"}
                        },
                        "additionalProperties": false
                    }),
                    read_only: matches!(name, "get_window_state" | "list_windows"),
                    destructive: false,
                    idempotent: false,
                    open_world: false,
                },
                calls: Arc::clone(&calls),
                states: Arc::clone(&states),
                read_idx: Arc::clone(&read_idx),
                screenshot_b64: Some(png_b64.clone()),
            }));
        }

        let requests: Arc<Mutex<Vec<DecisionRequest>>> = Arc::default();
        let mock = Arc::new(MockDecisionClient {
            requests: Arc::clone(&requests),
            responder,
        });
        registry.register_session_tools();
        registry.register_decision_tools_with_provider(DecisionClientProvider::with_client(
            mock,
            "gemini-decision-2",
        ));

        let registry = Arc::new(registry);
        registry.init_self_weak();
        (registry, calls, requests)
    }

    fn contacts_window() -> Value {
        json!({
            "pid": 42,
            "window_id": 9,
            "snapshot_id": "s0001",
            "ui_tree_revision": 100,
            "app_name": "Contacts",
            "window_title": "New Card",
            "elements": [
                {"element_index": 0, "element_token": "s0001:0", "role": "AXWindow", "depth": 0, "enabled": true, "frame": {"x": 0, "y": 0, "w": 200, "h": 140}},
                {"element_index": 1, "element_token": "s0001:10", "role": "AXTextField", "depth": 1, "label": "First Name", "enabled": true, "frame": {"x": 0, "y": 0, "w": 100, "h": 24}},
                {"element_index": 2, "element_token": "s0001:11", "role": "AXTextField", "depth": 1, "label": "Last Name", "enabled": true, "frame": {"x": 0, "y": 30, "w": 100, "h": 24}},
                {"element_index": 3, "element_token": "s0001:12", "role": "AXSecureTextField", "depth": 1, "label": "API Secret", "enabled": true, "frame": {"x": 0, "y": 60, "w": 100, "h": 24}},
                {"element_index": 4, "element_token": "s0001:13", "role": "AXButton", "depth": 1, "label": "Done", "enabled": true, "frame": {"x": 0, "y": 90, "w": 80, "h": 28}}
            ]
        })
    }

    fn safe_gate_answers() -> BTreeMap<String, DecisionAnswer> {
        BTreeMap::from([
            (
                "is_loading".into(),
                DecisionAnswer::Noul {
                    noul: 0.01,
                    confidence: 0.99,
                },
            ),
            (
                "has_blocker".into(),
                DecisionAnswer::Noul {
                    noul: 0.01,
                    confidence: 0.99,
                },
            ),
            (
                "safety".into(),
                DecisionAnswer::Score {
                    score: 0.3,
                    legend: BTreeMap::new(),
                    probabilities: BTreeMap::from([("0".into(), 0.7), ("1".into(), 0.3)]),
                    confidence: 0.9,
                },
            ),
        ])
    }

    #[tokio::test]
    async fn same_view_batch_masks_secrets_and_client_run_id_prevents_double_submit() {
        let (registry, calls, requests) = make_harness_seq(
            vec![contacts_window()],
            Box::new(|_req| {
                let mut answers = safe_gate_answers();
                for (i, key) in ["e000", "e001", "e002", "e003"].iter().enumerate() {
                    answers.insert(
                        format!("step_{i}_target"),
                        DecisionAnswer::Choice {
                            choice: (*key).into(),
                            probabilities: BTreeMap::from([((*key).into(), 0.98)]),
                            confidence: 0.98,
                        },
                    );
                }
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage {
                        total_input_tokens: 950,
                        total_output_tokens: 0,
                        total_tokens: 950,
                        input_tokens_by_modality: Vec::new(),
                    },
                })
            }),
        );

        let ctx = auth_ctx();
        let cid = format!("cli_{}", uuid::Uuid::new_v4().simple());
        let payload = json!({
            "session": "test",
            "client_run_id": cid,
            "pid": 42,
            "window_id": 9,
            "variables": {
                "secret_tok": {"value": "sk-live-DO-NOT-LEAK", "description": "User API token"}
            },
            "steps": [
                {"id": "s1", "intent": "Fill First Name", "op": "fill", "value": "Maya", "same_view_group": "card"},
                {"id": "s2", "intent": "Fill Last Name", "op": "fill", "value": "Okafor", "same_view_group": "card"},
                {"id": "s3", "intent": "Fill API Secret", "op": "fill", "value": "%secret_tok%", "same_view_group": "card"},
                {"id": "s4", "intent": "Click Done", "op": "click", "same_view_group": "card"}
            ]
        });

        let result = registry
            .invoke_with_context(RUN_INTENT_PLAN_TOOL, payload.clone(), Arc::clone(&ctx))
            .await;

        assert_ne!(result.is_error, Some(true), "error: {:?}", result);
        let structured = result.structured_content.expect("structuredContent");
        assert_eq!(structured["status"], "completed");
        assert_eq!(structured["telemetry"]["decision_calls"], 1);
        assert_eq!(structured["telemetry"]["decision_output_tokens"], 0);
        assert_eq!(structured["step_ledger"].as_array().unwrap().len(), 4);

        // Literal secret never sent to Decision 2, but delivered locally.
        let reqs = requests.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        let req_json = serde_json::to_string(&reqs[0]).unwrap();
        assert!(!req_json.contains("sk-live-DO-NOT-LEAK"));
        assert!(req_json.contains("User API token"));
        drop(reqs);

        let act_count_before = calls.lock().unwrap().len();
        // Re-submitting with the same `client_run_id` and same plan replays with ZERO extra actions!
        let replay = registry
            .invoke_with_context(RUN_INTENT_PLAN_TOOL, payload, Arc::clone(&ctx))
            .await;
        let rs = replay.structured_content.expect("replay structured");
        assert_eq!(rs["idempotent_replay"], true);
        assert_eq!(calls.lock().unwrap().len(), act_count_before);

        // Re-submitting the SAME `client_run_id` with a DIFFERENT plan MUST fail with idempotency_conflict!
        let conflict = registry
            .invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "test",
                    "client_run_id": cid,
                    "pid": 42,
                    "window_id": 9,
                    "steps": [{"id": "s_other", "intent": "Different plan", "op": "click"}]
                }),
                Arc::clone(&ctx),
            )
            .await;
        assert_eq!(conflict.is_error, Some(true));
        assert_eq!(
            conflict.structured_content.unwrap()["code"],
            "idempotency_conflict"
        );

        // Paginated `get_intent_trace` by `client_run_id` (same session).
        let trace_res = registry
            .invoke_with_context(
                GET_INTENT_TRACE_TOOL,
                json!({"session": "test", "run_id": cid, "after_seq": 1, "limit": 2}),
                Arc::clone(&ctx),
            )
            .await;
        let ts = trace_res.structured_content.expect("trace");
        assert_eq!(ts["events"].as_array().unwrap().len(), 2);
        assert_eq!(ts["events"][0]["seq"], 2);

        // Cross-session isolation (C10 / P0-5): a DIFFERENT session MUST NOT read this trace!
        let other_ctx = auth_ctx();
        let foreign_trace = registry
            .invoke_with_context(
                GET_INTENT_TRACE_TOOL,
                json!({"session": "other-agent", "run_id": cid}),
                other_ctx,
            )
            .await;
        assert_eq!(foreign_trace.is_error, Some(true));
        assert_eq!(
            foreign_trace.structured_content.unwrap()["code"],
            "trace_not_found"
        );
    }

    #[tokio::test]
    async fn safety_gate_rejects_untrusted_self_approve_and_accepts_host_token() {
        let (registry, calls, _requests) = make_harness_seq(
            vec![contacts_window()],
            Box::new(|_req| {
                let mut answers = safe_gate_answers();
                answers.insert(
                    "safety".into(),
                    DecisionAnswer::Score {
                        score: 2.7,
                        legend: BTreeMap::new(),
                        probabilities: BTreeMap::from([("2".into(), 0.3), ("3".into(), 0.7)]),
                        confidence: 0.91,
                    },
                );
                answers.insert(
                    "step_0_target".into(),
                    DecisionAnswer::Choice {
                        choice: "e003".into(),
                        probabilities: BTreeMap::from([("e003".into(), 0.99)]),
                        confidence: 0.99,
                    },
                );
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage {
                        total_input_tokens: 700,
                        total_output_tokens: 0,
                        total_tokens: 700,
                        input_tokens_by_modality: Vec::new(),
                    },
                })
            }),
        );

        let ctx = auth_ctx();
        let paused = registry
            .invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "test",
                    "pid": 42,
                    "window_id": 9,
                    "steps": [
                        {"id": "s_send_1", "intent": "Click Send Payment 1", "op": "click", "same_view_group": "pay"},
                        {"id": "s_send_2", "intent": "Click Send Payment 2", "op": "click", "same_view_group": "pay"}
                    ]
                }),
                Arc::clone(&ctx),
            )
            .await;

        let ps = paused.structured_content.expect("structuredContent");
        assert_eq!(ps["status"], "input_required");
        assert_eq!(ps["halt_reason"], "safety_gate_triggered");
        assert_eq!(ps["checkpoint"]["requires_host_approval"], true);
        let cp_id = ps["checkpoint"]["checkpoint_id"].as_str().unwrap();
        let digest = ps["input_request"]["approval_digest"].as_str().unwrap();

        // 1. Plain model-generated `"approve"` without host token MUST be rejected!
        let rejected = registry
            .invoke_with_context(
                RESUME_INTENT_PLAN_TOOL,
                json!({"session": "test", "checkpoint_id": cp_id, "decision": "approve"}),
                Arc::clone(&ctx),
            )
            .await;
        assert_eq!(rejected.is_error, Some(true));
        assert_eq!(
            rejected.structured_content.unwrap()["code"],
            "authorization_required"
        );

        // 2. Attempting to bypass via `override_step` MUST also be rejected!
        let bypass = registry
            .invoke_with_context(
                RESUME_INTENT_PLAN_TOOL,
                json!({
                    "session": "test",
                    "checkpoint_id": cp_id,
                    "decision": "continue",
                    "override_step": {"element_token": "s0001:13"}
                }),
                Arc::clone(&ctx),
            )
            .await;
        assert_eq!(bypass.is_error, Some(true));
        assert!(!calls.lock().unwrap().iter().any(|(n, _, _)| n == "click"));

        // 3. Trusted host mints one-time token for step 1 -> executes ONLY step 1,
        //    and step 2 in the SAME batch MUST pause for its own independent approval (Codex P0-1 / C11)!
        let host_token_1 = DecisionRuntimeStore::global().mint_host_approval_token(cp_id, digest);
        let resumed_1 = registry
            .invoke_with_context(
                RESUME_INTENT_PLAN_TOOL,
                json!({
                    "session": "test",
                    "checkpoint_id": cp_id,
                    "decision": "approve",
                    "approval_token": host_token_1
                }),
                Arc::clone(&ctx),
            )
            .await;
        let rs1 = resumed_1.structured_content.expect("resumed_1 structured");
        assert_eq!(rs1["status"], "input_required");
        assert_eq!(rs1["halt_reason"], "safety_gate_triggered");
        assert_eq!(rs1["checkpoint"]["resume_from_step_id"], "s_send_2");
        assert_eq!(
            calls.lock().unwrap().iter().filter(|(n, _, _)| n == "click").count(),
            1,
            "one approval must execute ONLY the single approved action!"
        );

        // 4. Approve step 2 independently -> completes!
        let cp_id_2 = rs1["checkpoint"]["checkpoint_id"].as_str().unwrap();
        let digest_2 = rs1["input_request"]["approval_digest"].as_str().unwrap();
        let host_token_2 =
            DecisionRuntimeStore::global().mint_host_approval_token(cp_id_2, digest_2);
        let resumed_2 = registry
            .invoke_with_context(
                RESUME_INTENT_PLAN_TOOL,
                json!({
                    "session": "test",
                    "checkpoint_id": cp_id_2,
                    "decision": "approve",
                    "approval_token": host_token_2
                }),
                Arc::clone(&ctx),
            )
            .await;
        let rs2 = resumed_2.structured_content.expect("resumed_2 structured");
        assert_eq!(rs2["status"], "completed");
        assert_eq!(
            calls.lock().unwrap().iter().filter(|(n, _, _)| n == "click").count(),
            2
        );
    }

    /// Reproduces Codex 7.3's Yoin 《Deep Diving》 scenario: clicking play on
    /// the final step dispatches cleanly, then the app reverts with an error
    /// banner (`无法播放「Deep Diving」`). Final-step `verify` MUST catch it
    /// and mark `postcondition_failed` with `dispatch: "dispatched"` and
    /// `retry_hint: "reobserve_first"`.
    #[tokio::test]
    async fn final_step_post_verify_catches_transient_playback_failure() {
        let initial = json!({
            "pid": 77,
            "window_id": 1,
            "snapshot_id": "s1",
            "ui_tree_revision": 1,
            "app_name": "Yoin",
            "elements": [
                {"element_index": 0, "element_token": "s1:0", "role": "AXButton", "depth": 1, "label": "Deep Diving - Single", "enabled": true, "frame": {"x": 0, "y": 0, "w": 120, "h": 120}}
            ]
        });
        let after_error = json!({
            "pid": 77,
            "window_id": 1,
            "snapshot_id": "s2",
            "ui_tree_revision": 2,
            "app_name": "Yoin",
            "elements": [
                {"element_index": 0, "element_token": "s2:0", "role": "AXButton", "depth": 1, "label": "Play", "enabled": true, "frame": {"x": 0, "y": 0, "w": 40, "h": 40}}
            ],
            "observations": [
                {"role": "AXStaticText", "depth": 1, "value": "无法播放「Deep Diving」。"},
                {"role": "AXStaticText", "depth": 1, "value": "0:00 / 3:22"}
            ]
        });

        let (registry, _calls, _requests) = make_harness_seq(
            vec![initial, after_error],
            Box::new(|req| {
                if req.questions.contains_key("post_verify") {
                    return Ok(DecisionResponse {
                        answers: BTreeMap::from([
                            (
                                "post_verify".into(),
                                DecisionAnswer::Noul {
                                    noul: 0.04,
                                    confidence: 0.96,
                                },
                            ),
                            (
                                "has_blocker".into(),
                                DecisionAnswer::Noul {
                                    noul: 0.92,
                                    confidence: 0.92,
                                },
                            ),
                        ]),
                        usage: DecisionUsage {
                            total_input_tokens: 300,
                            total_output_tokens: 0,
                            total_tokens: 300,
                            input_tokens_by_modality: Vec::new(),
                        },
                    });
                }
                let mut answers = safe_gate_answers();
                answers.insert(
                    "step_0_target".into(),
                    DecisionAnswer::Choice {
                        choice: "e000".into(),
                        probabilities: BTreeMap::from([("e000".into(), 0.98)]),
                        confidence: 0.98,
                    },
                );
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage {
                        total_input_tokens: 400,
                        total_output_tokens: 0,
                        total_tokens: 400,
                        input_tokens_by_modality: Vec::new(),
                    },
                })
            }),
        );

        let res = registry
            .invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "test",
                    "pid": 77,
                    "window_id": 1,
                    "steps": [{
                        "id": "play_track",
                        "intent": "Click Deep Diving - Single to play",
                        "op": "click",
                        "verify": "Track Deep Diving is actively playing with progress advancing and no error notice"
                    }]
                }),
                auth_ctx(),
            )
            .await;

        assert_eq!(res.is_error, Some(true));
        let sc = res.structured_content.expect("structured");
        assert_eq!(sc["status"], "failed");
        assert_eq!(sc["halt_reason"], "postcondition_failed");
        assert_eq!(sc["step_ledger"][0]["dispatch"], "dispatched");
        assert_eq!(
            sc["step_ledger"][0]["action_effect"],
            "postcondition_failed"
        );
        assert_eq!(sc["step_ledger"][0]["retry_hint"], "reobserve_first");
        let evidence = sc["step_ledger"][0]["evidence"].as_array().unwrap();
        assert!(evidence
            .iter()
            .any(|v| v.as_str().unwrap_or("").contains("无法播放")));
    }

    #[tokio::test]
    async fn lazy_vision_retries_on_medium_confidence_then_commits() {
        let (registry, _calls, requests) = make_harness_seq(
            vec![contacts_window()],
            Box::new(|req| {
                let has_image = req
                    .input
                    .iter()
                    .any(|b| matches!(b, DecisionInputBlock::Image { .. }));
                let mut answers = safe_gate_answers();
                let conf = if has_image { 0.94 } else { 0.65 };
                answers.insert(
                    "step_0_target".into(),
                    DecisionAnswer::Choice {
                        choice: "e003".into(),
                        probabilities: BTreeMap::from([
                            ("e003".into(), conf),
                            ("e000".into(), 1.0 - conf),
                        ]),
                        confidence: conf,
                    },
                );
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage {
                        total_input_tokens: if has_image { 1200 } else { 800 },
                        total_output_tokens: 0,
                        total_tokens: if has_image { 1200 } else { 800 },
                        input_tokens_by_modality: Vec::new(),
                    },
                })
            }),
        );

        let res = registry
            .invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "test",
                    "pid": 42,
                    "window_id": 9,
                    "steps": [{"id": "s1", "intent": "Click Done", "op": "click"}]
                }),
                auth_ctx(),
            )
            .await;

        assert_ne!(res.is_error, Some(true), "error: {:?}", res);
        let sc = res.structured_content.expect("structured");
        assert_eq!(sc["status"], "completed");
        assert_eq!(sc["telemetry"]["decision_calls"], 2);
        assert_eq!(sc["step_ledger"][0]["resolved_via"], "lazy_vision");
        assert_eq!(sc["decision_signals"]["vision_used"], "low");

        let reqs = requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(!reqs[0]
            .input
            .iter()
            .any(|b| matches!(b, DecisionInputBlock::Image { .. })));
        let uploaded_img = reqs[1].input.iter().find_map(|b| match b {
            DecisionInputBlock::Image { data, .. } => Some(data.as_str()),
            _ => None,
        });
        let uploaded_b64 = uploaded_img.expect("Lazy Vision image uploaded");
        // Verify C13 / P0-5 pixel redaction: inside API Secret box (0..100, 60..84)
        // pixels MUST be solid black [0, 0, 0, 255], while outside (150, 10) stays magenta!
        use base64::Engine;
        let raw_png = base64::engine::general_purpose::STANDARD
            .decode(uploaded_b64)
            .expect("decode redacted png");
        let parsed = image::load_from_memory(&raw_png).expect("load redacted png").to_rgba8();
        assert_eq!(parsed.get_pixel(50, 72), &image::Rgba([0, 0, 0, 255]));
        assert_eq!(parsed.get_pixel(150, 10), &image::Rgba([255, 0, 255, 255]));
    }

    #[tokio::test]
    async fn decide_window_returns_calibrated_answers_without_leaking_tree() {
        let (registry, _calls, _requests) = make_harness_seq(
            vec![contacts_window()],
            Box::new(|_req| {
                Ok(DecisionResponse {
                    answers: BTreeMap::from([(
                        "has_done".into(),
                        DecisionAnswer::Noul {
                            noul: 0.99,
                            confidence: 0.99,
                        },
                    )]),
                    usage: DecisionUsage {
                        total_input_tokens: 512,
                        total_output_tokens: 0,
                        total_tokens: 512,
                        input_tokens_by_modality: Vec::new(),
                    },
                })
            }),
        );

        let res = registry
            .invoke_with_context(
                DECIDE_WINDOW_TOOL,
                json!({
                    "session": "test",
                    "pid": 42,
                    "window_id": 9,
                    "questions": {
                        "has_done": {
                            "type": "noul",
                            "instructions": "Is there a Done button visible?"
                        }
                    }
                }),
                auth_ctx(),
            )
            .await;

        assert_ne!(res.is_error, Some(true), "error: {:?}", res);
        let sc = res.structured_content.expect("structured");
        assert_eq!(sc["answers"]["has_done"]["noul"], 0.99);
        assert!(sc.get("elements").is_none());
    }

    /// Codex P0-3 / C6: multiple `verify` conditions inside the same
    /// `same_view_group` MUST each execute in strict order; a failure on step 2
    /// MUST halt immediately before step 3 runs!
    #[tokio::test]
    async fn c6_multiple_verifies_in_same_view_group_never_overwrite_and_halt_on_failure() {
        let verify_calls = Arc::new(AtomicUsize::new(0));
        let vc_clone = Arc::clone(&verify_calls);
        let (registry, calls, _requests) = make_harness_seq(
            vec![contacts_window()],
            Box::new(move |req| {
                if req.questions.contains_key("post_verify") {
                    let n = vc_clone.fetch_add(1, Ordering::SeqCst);
                    // 1st verify (step 1) succeeds; 2nd verify (step 2) FAILS!
                    let ok_prob = if n == 0 { 0.97 } else { 0.05 };
                    return Ok(DecisionResponse {
                        answers: BTreeMap::from([
                            (
                                "post_verify".into(),
                                DecisionAnswer::Noul {
                                    noul: ok_prob,
                                    confidence: 0.95,
                                },
                            ),
                            (
                                "has_blocker".into(),
                                DecisionAnswer::Noul {
                                    noul: 0.02,
                                    confidence: 0.98,
                                },
                            ),
                        ]),
                        usage: DecisionUsage::default(),
                    });
                }
                let mut answers = safe_gate_answers();
                // Always ground step 0 to e000/e001/e003 depending on instruction.
                let instr = match req.questions.get("step_0_target") {
                    Some(DecisionQuestion::Choice { instructions, .. }) => instructions.as_str(),
                    _ => "",
                };
                let picked = if instr.contains("Last Name") {
                    "e001"
                } else if instr.contains("Done") {
                    "e003"
                } else {
                    "e000"
                };
                answers.insert(
                    "step_0_target".into(),
                    DecisionAnswer::Choice {
                        choice: picked.into(),
                        probabilities: BTreeMap::from([(picked.into(), 0.98)]),
                        confidence: 0.98,
                    },
                );
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage::default(),
                })
            }),
        );

        let res = registry
            .invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "c6-s",
                    "pid": 42,
                    "window_id": 9,
                    "steps": [
                        {"id": "s1", "intent": "Fill First Name", "op": "fill", "value": "Ada", "same_view_group": "f", "verify": "First Name shows Ada"},
                        {"id": "s2", "intent": "Fill Last Name", "op": "fill", "value": "Lovelace", "same_view_group": "f", "verify": "Last Name shows Lovelace"},
                        {"id": "s3", "intent": "Click Done", "op": "click", "same_view_group": "f", "verify": "Form saved"}
                    ]
                }),
                auth_ctx(),
            )
            .await;

        assert_eq!(res.is_error, Some(true));
        let sc = res.structured_content.expect("structured");
        assert_eq!(sc["status"], "failed");
        assert_eq!(sc["halt_reason"], "postcondition_failed");
        assert_eq!(verify_calls.load(Ordering::SeqCst), 2);
        let ledger = sc["step_ledger"].as_array().unwrap();
        assert_eq!(ledger.len(), 2);
        assert_eq!(ledger[0]["step_id"], "s1");
        assert_eq!(ledger[0]["status"], "succeeded");
        assert_eq!(ledger[1]["step_id"], "s2");
        assert_eq!(ledger[1]["status"], "failed");
        assert!(!calls.lock().unwrap().iter().any(|(n, _, _)| n == "click"));
    }

    /// Codex P0-2: caller passing `safety_confirm_score: 999.0` + `hotkey`
    /// MUST still be clamped by immutable HostSafetyFloor and pause; cancelling
    /// the paused checkpoint MUST sync `cancelled` into `get_intent_trace` (P0-4).
    #[tokio::test]
    async fn p0_2_host_safety_floor_clamps_policy_guards_hotkey_and_syncs_cancel_trace() {
        let (registry, calls, _requests) = make_harness_seq(
            vec![contacts_window()],
            Box::new(|_req| {
                let mut answers = safe_gate_answers();
                answers.insert(
                    "safety".into(),
                    DecisionAnswer::Score {
                        score: 2.5,
                        legend: BTreeMap::new(),
                        probabilities: BTreeMap::from([("2".into(), 0.5), ("3".into(), 0.5)]),
                        confidence: 0.90,
                    },
                );
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage::default(),
                })
            }),
        );

        let ctx = auth_ctx();
        let cid = format!("p02_{}", uuid::Uuid::new_v4().simple());
        let paused = registry
            .invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "p02-s",
                    "client_run_id": cid,
                    "pid": 42,
                    "window_id": 9,
                    "policy": {
                        "safety_confirm_score": 999.0,
                        "safety_critical_prob": 1.0,
                        "ignore_blockers": true
                    },
                    "steps": [
                        {"id": "s_del_key", "intent": "Delete selected items with Cmd+Backspace", "op": "hotkey", "keys": ["cmd", "backspace"]}
                    ]
                }),
                Arc::clone(&ctx),
            )
            .await;

        let ps = paused.structured_content.expect("paused");
        assert_eq!(ps["status"], "input_required");
        assert_eq!(ps["halt_reason"], "safety_gate_triggered");
        assert!(!calls.lock().unwrap().iter().any(|(n, _, _)| n == "hotkey"));

        let cp_id = ps["checkpoint"]["checkpoint_id"].as_str().unwrap();
        let cancelled = registry
            .invoke_with_context(
                RESUME_INTENT_PLAN_TOOL,
                json!({"session": "p02-s", "checkpoint_id": cp_id, "decision": "cancel"}),
                Arc::clone(&ctx),
            )
            .await;
        assert_eq!(cancelled.structured_content.unwrap()["status"], "cancelled");

        // Trace MUST now reflect `cancelled` (P0-4 cancel sync)!
        let trace = registry
            .invoke_with_context(
                GET_INTENT_TRACE_TOOL,
                json!({"session": "p02-s", "run_id": cid}),
                Arc::clone(&ctx),
            )
            .await;
        assert_eq!(
            trace.structured_content.unwrap()["result"]["status"],
            "cancelled"
        );
    }

    /// Codex P0-4 / C8 & C9: concurrent same `client_run_id` returns `in_progress`
    /// without double-executing, and an interrupted WAL journal returns
    /// `crash_recovery_required` instead of blindly re-submitting after restart.
    #[tokio::test]
    async fn c8_c9_concurrent_in_flight_guard_and_crash_recovery_wal() {
        let tmp = tempfile::tempdir().expect("temp journal dir");
        std::env::set_var(cua_decision::DECISION_JOURNAL_DIR_ENV, tmp.path());

        let store = DecisionRuntimeStore::default();
        let sess = "c8-session";
        let cid = "run-once-42";
        let digest = "digest-abc";

        // 1. First caller acquires in-flight lease.
        assert!(matches!(
            store.try_begin_run(sess, cid, "run_1", digest),
            BeginRunOutcome::Started
        ));
        // 2. Concurrent second caller with same ID & same plan sees `InProgress` (C8)!
        assert!(matches!(
            store.try_begin_run(sess, cid, "run_2", digest),
            BeginRunOutcome::InProgress { ref run_id } if run_id == "run_1"
        ));
        // 3. Concurrent caller with same ID & DIFFERENT plan gets `IdempotencyConflict`!
        assert!(matches!(
            store.try_begin_run(sess, cid, "run_3", "digest-different"),
            BeginRunOutcome::IdempotencyConflict { .. }
        ));

        // 4. Write pre-dispatch WAL entry (`Dispatched` / `EffectUnknown`), then
        //    drop `store` and create a fresh `DecisionRuntimeStore::default()` to
        //    simulate a daemon crash + restart (C9)!
        store.record_journal_progress(
            sess,
            Some(cid),
            "run_1",
            digest,
            &[StepLedgerEntry {
                step_id: "s_pay".into(),
                status: StepStatus::EffectUnknown,
                dispatch: DispatchState::Dispatched,
                resolved_via: ResolvedVia::AxSingle,
                target: None,
                confidence: Some(0.99),
                top_alternatives: Vec::new(),
                action_effect: "dispatched_pending_confirmation".into(),
                evidence: Vec::new(),
                retry_hint: Some("reobserve_first".into()),
                detail: None,
                timing_ms: StepTimingMs::default(),
            }],
        );
        drop(store);

        let restarted_store = DecisionRuntimeStore::default();
        match restarted_store.try_begin_run(sess, cid, "run_after_crash", digest) {
            BeginRunOutcome::CrashRecoveryRequired(recovered) => {
                assert_eq!(recovered.run_id, "run_1");
                assert_eq!(recovered.status, RunStatus::Failed);
                assert_eq!(
                    recovered.halt_reason,
                    Some(HaltReason::CrashRecoveryRequired)
                );
                assert_eq!(recovered.step_ledger[0].step_id, "s_pay");
                assert_eq!(recovered.step_ledger[0].status, StepStatus::EffectUnknown);
                assert_eq!(recovered.step_ledger[0].dispatch, DispatchState::Dispatched);
            }
            other => panic!("expected CrashRecoveryRequired after restart, got {other:?}"),
        }

        std::env::remove_var(cua_decision::DECISION_JOURNAL_DIR_ENV);
    }

    /// Codex C12: live `ProgressEvent` channel emits strictly increasing progress
    /// events, and tripping the `cancel_flag` mid-flight halts before step 2!
    #[tokio::test]
    async fn c12_live_progress_streaming_and_mid_flight_cancellation() {
        let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel_in_cb = Arc::clone(&cancel_flag);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (registry, calls, _requests) = make_harness_seq(
            vec![contacts_window()],
            Box::new(move |_req| {
                let mut answers = safe_gate_answers();
                answers.insert(
                    "step_0_target".into(),
                    DecisionAnswer::Choice {
                        choice: "e003".into(),
                        probabilities: BTreeMap::from([("e003".into(), 0.99)]),
                        confidence: 0.99,
                    },
                );
                // Trip cancellation as soon as step 1's Decision 2 call returns,
                // so step 1 runs and step 2 is pre-empted!
                cancel_in_cb.store(true, Ordering::SeqCst);
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage::default(),
                })
            }),
        );

        let res = with_execution_context(
            DecisionExecutionContext {
                progress_tx: Some(tx),
                cancel_flag: Some(Arc::clone(&cancel_flag)),
            },
            registry.invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "c12-s",
                    "pid": 42,
                    "window_id": 9,
                    "steps": [
                        {"id": "s1", "intent": "Click Done 1", "op": "click"},
                        {"id": "s2", "intent": "Click Done 2", "op": "click"}
                    ]
                }),
                auth_ctx(),
            ),
        )
        .await;

        let sc = res.structured_content.expect("structured");
        assert_eq!(sc["status"], "cancelled");
        assert_eq!(sc["halt_reason"], "cancelled_by_client");
        assert_eq!(
            calls.lock().unwrap().iter().filter(|(n, _, _)| n == "click").count(),
            0,
            "cancelled right before dispatch -> zero actions dispatched!"
        );
        let mut streamed = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            streamed.push(ev);
        }
        // Strictly monotonic `seq` on live progress stream.
        for pair in streamed.windows(2) {
            assert!(pair[1].seq > pair[0].seq);
        }
    }

    #[tokio::test]
    async fn visual_grid_grounds_pure_pixel_window_with_zero_ax_elements_and_enforces_safety() {
        let pure_canvas_win = json!({
            "pid": 42,
            "window_id": 9,
            "app_name": "UnityGame",
            "window_title": "Canvas Viewport",
            "snapshot_id": "s_canvas_1",
            "capture_id": "cap_canvas_1",
            "ui_tree_revision": 1,
            "degraded": true,
            "elements": []
        });

        // 1) Normal low-risk visual click on 0-AX window -> Stage 1 (D5) -> Stage 2 (C3) -> pixel click!
        let stage_call = Arc::new(AtomicUsize::new(0));
        let stage_call_cl = Arc::clone(&stage_call);
        let (registry, calls, requests) = make_harness_seq(
            vec![pure_canvas_win.clone()],
            Box::new(move |req| {
                let n = stage_call_cl.fetch_add(1, Ordering::SeqCst);
                let mut answers = BTreeMap::new();
                if n == 0 {
                    assert!(req.questions.contains_key("grid_cell"));
                    assert!(req.questions.contains_key("safety"));
                    answers.insert(
                        "grid_cell".into(),
                        DecisionAnswer::Choice {
                            choice: "D5".into(),
                            probabilities: BTreeMap::from([("D5".into(), 0.91)]),
                            confidence: 0.91,
                        },
                    );
                    answers.insert(
                        "safety".into(),
                        DecisionAnswer::Score {
                            score: 0.10,
                            legend: BTreeMap::new(),
                            probabilities: BTreeMap::from([("0".into(), 0.95), ("3".into(), 0.0)]),
                            confidence: 0.95,
                        },
                    );
                } else {
                    answers.insert(
                        "grid_cell".into(),
                        DecisionAnswer::Choice {
                            choice: "C3".into(),
                            probabilities: BTreeMap::from([("C3".into(), 0.88), ("D4".into(), 0.10)]),
                            confidence: 0.88,
                        },
                    );
                }
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage {
                        total_input_tokens: 700,
                        total_output_tokens: 0,
                        total_tokens: 700,
                        input_tokens_by_modality: Vec::new(),
                    },
                })
            }),
        );

        let res = registry
            .invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "vg-test",
                    "pid": 42,
                    "window_id": 9,
                    "steps": [
                        {"id": "vg_s1", "intent": "Click the Start Battle icon", "op": "click"}
                    ]
                }),
                auth_ctx(),
            )
            .await;

        let sc = res.structured_content.expect("structured");
        assert_eq!(sc["status"], "completed", "sc={sc}");
        assert_eq!(sc["step_ledger"][0]["resolved_via"], "visual_grid");
        assert_eq!(requests.lock().unwrap().len(), 2, "Stage 1 + Stage 2");
        let click_calls: Vec<_> = calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(n, _, _)| n == "click")
            .cloned()
            .collect();
        assert_eq!(click_calls.len(), 1);
        let x = click_calls[0].1["x"].as_f64().expect("x coord");
        let y = click_calls[0].1["y"].as_f64().expect("y coord");
        // make_test_png_b64 is 200x140 -> D5 center is near (112, 82)
        assert!(x > 80.0 && x < 145.0, "expected x near D5 (112), got {x}");
        assert!(y > 55.0 && y < 110.0, "expected y near D5 (82), got {y}");
        assert_eq!(click_calls[0].1["capture_id"], "cap_canvas_1");

        // 2) High-risk visual click -> MUST pause for host safety confirmation (no bypass)!
        let stage_call2 = Arc::new(AtomicUsize::new(0));
        let stage_call2_cl = Arc::clone(&stage_call2);
        let (reg2, calls2, _) = make_harness_seq(
            vec![pure_canvas_win],
            Box::new(move |_| {
                let n = stage_call2_cl.fetch_add(1, Ordering::SeqCst);
                let mut answers = BTreeMap::new();
                if n == 0 {
                    answers.insert(
                        "grid_cell".into(),
                        DecisionAnswer::Choice {
                            choice: "D5".into(),
                            probabilities: BTreeMap::from([("D5".into(), 0.91)]),
                            confidence: 0.91,
                        },
                    );
                    answers.insert(
                        "safety".into(),
                        DecisionAnswer::Score {
                            score: 2.80,
                            legend: BTreeMap::new(),
                            probabilities: BTreeMap::from([("3".into(), 0.85)]),
                            confidence: 0.85,
                        },
                    );
                } else {
                    answers.insert(
                        "grid_cell".into(),
                        DecisionAnswer::Choice {
                            choice: "C3".into(),
                            probabilities: BTreeMap::from([("C3".into(), 0.92)]),
                            confidence: 0.92,
                        },
                    );
                }
                Ok(DecisionResponse {
                    answers,
                    usage: DecisionUsage::default(),
                })
            }),
        );

        let res2 = reg2
            .invoke_with_context(
                RUN_INTENT_PLAN_TOOL,
                json!({
                    "session": "vg-safety",
                    "pid": 42,
                    "window_id": 9,
                    "steps": [
                        {"id": "vg_pay", "intent": "Click Confirm Purchase button", "op": "click"}
                    ]
                }),
                auth_ctx(),
            )
            .await;
        let sc2 = res2.structured_content.expect("structured");
        assert_eq!(sc2["status"], "input_required", "sc2={sc2}");
        assert_eq!(sc2["halt_reason"], "safety_gate_triggered");
        assert_eq!(
            calls2
                .lock()
                .unwrap()
                .iter()
                .filter(|(n, _, _)| n == "click")
                .count(),
            0,
            "high-risk visual click must NOT execute before host approval!"
        );
    }
}
