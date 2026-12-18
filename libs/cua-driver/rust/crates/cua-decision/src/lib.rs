// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc. & contributors

//! Gemini Decision 2 fast-path engine for Cua Driver.
//!
//! Aligns Cua Driver's internal accessibility tree, browser CDP refs, and local
//! visual perception regions (`<= 244` candidates + 6 semantic control keys) to
//! the Gemini Decisions API (`POST /v1beta/decisions`, `gemini-decision-2`,
//! 0 output tokens, up to 255 options per `choice` question, up to 1,000
//! parallel questions per request).

pub mod client;
pub mod compiler;
pub mod router;
pub mod store;
pub mod types;
pub mod visual_grid;

pub use client::{DecisionClient, DecisionError, GeminiDecisionClient};
pub use compiler::{
    compile_batch_decision_request, compile_post_verify_request, compile_single_safety_request,
    extract_candidates_from_perception, extract_candidates_from_window_state,
    is_app_allowed_for_cloud_decision, mask_variables_in_text, redact_screenshot_bytes,
    resolve_variables, scrub_variable_literals, CompiledDecisionRequest,
};
pub use router::{
    bind_cua_action, evaluate_batch_decision, BatchRoutingDecision, BoundCuaAction,
    PrefixStopReason,
};
pub use store::{
    append_usage_log, compute_approval_digest, compute_plan_digest, record_decision_usage,
    summarize_usage_log, usage_log_path, BeginRunOutcome, DecisionRuntimeStore, IntentRunTrace,
    StoredCheckpoint, UsageLogEntry, CHECKPOINT_TTL_MS,
};
pub use types::*;
pub use visual_grid::{
    compile_visual_grid_stage1, compile_visual_grid_stage2, evaluate_visual_grid_stage1,
    evaluate_visual_grid_stage2, CompiledVisualGridStage1, CompiledVisualGridStage2, GridCellRect,
    Stage1Evaluation, Stage2Evaluation, VisualGridPoint,
};

/// Environment variable holding the Gemini API key.
pub const GEMINI_API_KEY_ENV: &str = "GEMINI_API_KEY";
/// Optional override for the Decisions API model ID.
pub const GEMINI_DECISION_MODEL_ENV: &str = "GEMINI_DECISION_MODEL";
/// Optional override for the Gemini Developer API base URL (also used by mock tests).
pub const GEMINI_DECISIONS_BASE_URL_ENV: &str = "GEMINI_DECISIONS_BASE_URL";
/// Environment switch that disables the Decision 2 MCP tools when set to `1`.
pub const DISABLE_DECISION_TOOLS_ENV: &str = "CUA_DRIVER_DISABLE_DECISION_TOOLS";
/// Optional comma-separated allowlist of app names or bundle IDs whose window
/// state may be sent to Gemini Decisions API. Empty/unset permits any app once
/// the operator explicitly enabled Decisions by configuring `GEMINI_API_KEY`.
pub const DECISION_ALLOW_APPS_ENV: &str = "CUA_DRIVER_DECISION_ALLOW_APPS";
/// Dev/test escape hatch allowing `decision: "approve"` without a host-signed
/// `approval_token`. Off by default so an untrusted model cannot self-approve
/// high-risk actions.
pub const ALLOW_SELF_APPROVE_ENV: &str = "CUA_DRIVER_DECISION_ALLOW_SELF_APPROVE";
/// Directory where persistent per-action run journals are stored for crash
/// recovery across daemon restarts. Defaults to `~/.cua-driver/decision-runs`.
pub const DECISION_JOURNAL_DIR_ENV: &str = "CUA_DRIVER_DECISION_JOURNAL_DIR";
/// Optional override path for the append-only Decision 2 usage ledger JSONL
/// (`~/.cua-driver/decision_usage.jsonl` by default; set to `none` or `0` to disable).
pub const DECISION_USAGE_LOG_ENV: &str = "CUA_DRIVER_DECISION_USAGE_LOG";
/// Immutable host-controlled upper bound for `policy.safety_confirm_score`.
/// Callers can request a *stricter* (lower) threshold, never a weaker one.
pub const HOST_MAX_SAFETY_SCORE_ENV: &str = "CUA_DRIVER_DECISION_MAX_SAFETY_SCORE";
/// Immutable host-controlled upper bound for `policy.safety_critical_prob`.
pub const HOST_MAX_CRITICAL_PROB_ENV: &str = "CUA_DRIVER_DECISION_MAX_CRITICAL_PROB";
/// Whether the host allows callers to set `policy.ignore_blockers = true`.
pub const HOST_ALLOW_IGNORE_BLOCKERS_ENV: &str = "CUA_DRIVER_DECISION_ALLOW_IGNORE_BLOCKERS";
/// Immutable host-controlled upper bound for `policy.deadline_ms`.
pub const HOST_MAX_DEADLINE_MS_ENV: &str = "CUA_DRIVER_DECISION_MAX_DEADLINE_MS";
/// Immutable host-controlled upper bound for `policy.max_decisions`.
pub const HOST_MAX_DECISIONS_ENV: &str = "CUA_DRIVER_DECISION_MAX_DECISIONS";

/// Host-enforced safety floor that untrusted MCP callers cannot weaken.
#[derive(Debug, Clone, Copy)]
pub struct HostSafetyFloor {
    pub max_safety_confirm_score: f64,
    pub max_safety_critical_prob: f64,
    pub allow_ignore_blockers: bool,
    pub max_deadline_ms: u64,
    pub max_decisions: u32,
}

impl Default for HostSafetyFloor {
    fn default() -> Self {
        Self {
            max_safety_confirm_score: 1.50,
            max_safety_critical_prob: 0.25,
            allow_ignore_blockers: false,
            max_deadline_ms: 55_000,
            max_decisions: 32,
        }
    }
}

impl HostSafetyFloor {
    pub fn from_env() -> Self {
        let mut floor = Self::default();
        if let Ok(v) = std::env::var(HOST_MAX_SAFETY_SCORE_ENV) {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed.is_finite() && parsed >= 0.0 {
                    floor.max_safety_confirm_score = parsed;
                }
            }
        }
        if let Ok(v) = std::env::var(HOST_MAX_CRITICAL_PROB_ENV) {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed.is_finite() && (0.0..=1.0).contains(&parsed) {
                    floor.max_safety_critical_prob = parsed;
                }
            }
        }
        if let Ok(v) = std::env::var(HOST_ALLOW_IGNORE_BLOCKERS_ENV) {
            floor.allow_ignore_blockers =
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
        }
        if let Ok(v) = std::env::var(HOST_MAX_DEADLINE_MS_ENV) {
            if let Ok(parsed) = v.trim().parse::<u64>() {
                if parsed >= 1_000 {
                    floor.max_deadline_ms = parsed;
                }
            }
        }
        if let Ok(v) = std::env::var(HOST_MAX_DECISIONS_ENV) {
            if let Ok(parsed) = v.trim().parse::<u32>() {
                if parsed >= 1 {
                    floor.max_decisions = parsed;
                }
            }
        }
        floor
    }
}

/// Default model ID for the Decisions API.
pub const DEFAULT_DECISION_MODEL: &str = "gemini-decision-2";
/// Default Gemini Developer API base URL.
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Input token price in USD per 1,000,000 input tokens for `gemini-decision-2`.
/// Output tokens are always 0 ($0).
pub const DECISION_2_INPUT_USD_PER_1M: f64 = 0.10;

/// Maximum candidates included in one `choice` question, leaving room for up to
/// 11 semantic control options inside the Decisions API's hard 255-option cap.
pub const MAX_CANDIDATES: usize = 244;

/// Semantic control keys reserved in `choice` questions.
///
/// Keys deliberately avoid positional phrasing like `none_of_the_above` because
/// the Decisions API sorts option keys alphabetically in UTF-8 byte order.
pub const CTL_DONE: &str = "ctl_done";
pub const CTL_ESCALATE: &str = "ctl_escalate";
pub const CTL_NO_MATCH: &str = "ctl_no_match";
pub const CTL_SCROLL_DOWN: &str = "ctl_scroll_down";
pub const CTL_SCROLL_UP: &str = "ctl_scroll_up";
pub const CTL_WAIT: &str = "ctl_wait";

/// Runtime configuration for the Gemini Decisions API client.
#[derive(Debug, Clone)]
pub struct DecisionConfig {
    pub api_key: String,
    pub model: String,
    pub base_url: String,
    pub timeout_ms: u64,
}

impl DecisionConfig {
    /// Load configuration from process environment variables.
    pub fn from_env() -> Result<Self, DecisionError> {
        let api_key = std::env::var(GEMINI_API_KEY_ENV)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .ok_or(DecisionError::MissingApiKey)?;
        let model = std::env::var(GEMINI_DECISION_MODEL_ENV)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_DECISION_MODEL.to_owned());
        let base_url = std::env::var(GEMINI_DECISIONS_BASE_URL_ENV)
            .ok()
            .map(|v| v.trim().trim_end_matches('/').to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
        Ok(Self {
            api_key,
            model,
            base_url,
            timeout_ms: 8_000,
        })
    }

    pub fn decisions_endpoint(&self) -> String {
        format!("{}/v1beta/decisions", self.base_url.trim_end_matches('/'))
    }
}
