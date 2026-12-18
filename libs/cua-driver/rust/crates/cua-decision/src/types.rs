// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc. & contributors

//! Wire types for Gemini Decisions API (`POST /v1beta/decisions`) and Cua
//! Decision-native MCP tools (intent plans, checkpoints, intermediate states).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ── Gemini Decisions API Wire Schema (v1beta) ────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaResolution {
    Low,
    Medium,
    High,
    UltraHigh,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionInputBlock {
    Text {
        text: String,
    },
    Image {
        data: String,
        mime_type: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        resolution: Option<MediaResolution>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoulCriteria {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub true_description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub false_description: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionQuestion {
    Noul {
        instructions: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        criteria: Option<NoulCriteria>,
    },
    Choice {
        instructions: String,
        /// Option ID -> description (empty string `""` or short semantic label).
        /// API sorts keys in UTF-8 byte order (`BTreeMap` matches deterministically).
        criteria: BTreeMap<String, String>,
    },
    Score {
        instructions: String,
        /// 2 to 255 ordered rubric level descriptions, lowest (0) to highest.
        criteria: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    pub model: String,
    pub input: Vec<DecisionInputBlock>,
    pub questions: BTreeMap<String, DecisionQuestion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionAnswer {
    Noul {
        noul: f64,
        confidence: f64,
    },
    Choice {
        choice: String,
        probabilities: BTreeMap<String, f64>,
        confidence: f64,
    },
    Score {
        score: f64,
        #[serde(default)]
        legend: BTreeMap<String, String>,
        probabilities: BTreeMap<String, f64>,
        confidence: f64,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModalityTokenCount {
    pub modality: String,
    pub tokens: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionUsage {
    #[serde(default)]
    pub total_input_tokens: u64,
    #[serde(default)]
    pub total_output_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub input_tokens_by_modality: Vec<ModalityTokenCount>,
}

impl DecisionUsage {
    pub fn estimated_cost_usd(&self) -> f64 {
        (self.total_input_tokens as f64) * crate::DECISION_2_INPUT_USD_PER_1M / 1_000_000.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionResponse {
    pub answers: BTreeMap<String, DecisionAnswer>,
    #[serde(default)]
    pub usage: DecisionUsage,
}

// ── Unified Candidate Abstraction (AX + CDP + Visual Perception) ─────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateSource {
    Ax,
    BrowserCdp,
    VisualRegion,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl BoundingBox {
    pub fn center(&self) -> (f64, f64) {
        (self.x + self.width / 2.0, self.y + self.height / 2.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// Short Decision 2 option key (`e000`, `b000`, `r000`).
    pub short_key: String,
    pub source: CandidateSource,
    /// Native Cua handle: `element_token` for AX, `ref` for CDP, region ID for perception.
    pub native_ref: String,
    pub role: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub automation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub actions: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<BoundingBox>,
    /// Required for `VisualRegion` clicks (`capture_id` from `parse_visual_regions`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture_id: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CandidateTable {
    pub snapshot_id: Option<String>,
    pub ui_tree_revision: Option<u64>,
    pub window_title: Option<String>,
    pub app_name: Option<String>,
    pub degraded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degraded_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_frame: Option<BoundingBox>,
    /// Bounding boxes of sensitive/secret fields (passwords, API keys, fields
    /// containing `plan.variables` literals) that MUST be pixel-redacted before
    /// uploading any Lazy Vision screenshot to cloud APIs.
    #[serde(default, skip_serializing)]
    pub sensitive_frames: Vec<BoundingBox>,
    /// True if a sensitive/secret field was detected without a usable bounding
    /// box; triggers fail-closed refusal of screenshot upload.
    #[serde(default, skip_serializing)]
    pub has_unbounded_sensitive_field: bool,
    pub candidates: Vec<Candidate>,
    /// Compact display-only text observations (error banners, status labels).
    pub observations: Vec<String>,
    /// Lookup from `short_key` -> index in `candidates`.
    #[serde(skip)]
    pub index_by_key: BTreeMap<String, usize>,
}

impl CandidateTable {
    pub fn rebuild_index(&mut self) {
        self.index_by_key.clear();
        for (idx, c) in self.candidates.iter().enumerate() {
            self.index_by_key.insert(c.short_key.clone(), idx);
        }
    }

    pub fn get(&self, short_key: &str) -> Option<&Candidate> {
        self.index_by_key
            .get(short_key)
            .and_then(|&idx| self.candidates.get(idx))
    }

    /// Redact any literal secret values from `variables` everywhere in the
    /// candidate table so secrets filled into ordinary text fields never leave
    /// the local process (neither to cloud Decision 2 nor into traces/handoffs).
    pub fn scrub_secrets(&mut self, vars: &BTreeMap<String, VariableSpec>) {
        if vars.is_empty() {
            return;
        }
        let scrub = |s: &str| crate::compiler::scrub_variable_literals(s, vars);
        for c in &mut self.candidates {
            let mut matched_secret = false;
            let scrubbed_label = scrub(&c.label);
            if scrubbed_label != c.label {
                matched_secret = true;
                c.label = scrubbed_label;
            }
            if let Some(v) = &c.value {
                let sv = scrub(v);
                if sv != *v {
                    matched_secret = true;
                }
                c.value = Some(sv);
            }
            if let Some(h) = &c.help {
                let sh = scrub(h);
                if sh != *h {
                    matched_secret = true;
                }
                c.help = Some(sh);
            }
            if matched_secret {
                if let Some(f) = &c.frame {
                    self.sensitive_frames.push(f.clone());
                } else {
                    self.has_unbounded_sensitive_field = true;
                }
            }
        }
        for obs in &mut self.observations {
            let so = scrub(obs);
            if so != *obs {
                // Static observation held a secret literal with no tracked box -> fail closed on image upload!
                self.has_unbounded_sensitive_field = true;
            }
            *obs = so;
        }
    }

    pub fn format_compact_input(&self) -> String {
        self.format_compact_input_ex(false)
    }

    /// Format a token-minimized candidate table for Decision 2.
    /// When `include_coords` is true (Lazy Vision screenshot attached) or when
    /// multiple candidates share the same `(role, label)` (e.g. duplicate
    /// buttons or unlabeled icon buttons), includes normalized `0..1000`
    /// window-relative `@(x,y)` coordinates so visual/spatial position can
    /// disambiguate identical AX labels.
    pub fn format_compact_input_ex(&self, include_coords: bool) -> String {
        use std::collections::HashMap;

        let mut label_counts: HashMap<(&str, &str), usize> = HashMap::new();
        for c in &self.candidates {
            *label_counts
                .entry((c.role.as_str(), c.label.as_str()))
                .or_insert(0) += 1;
        }
        let has_dup_labels = label_counts.values().any(|&n| n > 1);
        let emit_coords = include_coords || has_dup_labels;

        let mut out = String::new();
        if let Some(app) = &self.app_name {
            out.push_str(&format!("App: {app}"));
            if let Some(title) = &self.window_title {
                out.push_str(&format!(" | Window: {title}"));
            }
            out.push('\n');
        }
        if emit_coords && self.window_frame.is_some() {
            out.push_str("Note: @(x,y) is candidate center in normalized 0..1000 window coords (x: left->right, y: top->bottom).\n");
        }
        if self.candidates.is_empty() {
            out.push_str("Interactive candidates: (none)\n");
        } else {
            out.push_str("Interactive candidates:\n");
            for c in &self.candidates {
                out.push('[');
                out.push_str(&c.short_key);
                out.push_str("] ");
                out.push_str(&c.role);
                if !c.label.is_empty() {
                    out.push_str(" \"");
                    out.push_str(&c.label);
                    out.push('"');
                }
                if let Some(aid) = &c.automation_id {
                    if !aid.is_empty() && aid != &c.label && aid.len() <= 40 {
                        out.push_str(" id=");
                        out.push_str(aid);
                    }
                }
                if let Some(help) = &c.help {
                    if !help.is_empty() && help != &c.label {
                        out.push_str(" help=\"");
                        out.push_str(help);
                        out.push('"');
                    }
                }
                if let Some(val) = &c.value {
                    if !val.is_empty() && val != &c.label {
                        out.push_str(" val=\"");
                        out.push_str(val);
                        out.push('"');
                    }
                }
                let is_dup = label_counts
                    .get(&(c.role.as_str(), c.label.as_str()))
                    .copied()
                    .unwrap_or(0)
                    > 1;
                if (include_coords || is_dup) && c.frame.is_some() {
                    if let Some(f) = &c.frame {
                        let (cx, cy) = f.center();
                        if let Some(wf) = &self.window_frame {
                            if wf.width > 1.0 && wf.height > 1.0 {
                                let nx = (((cx - wf.x) / wf.width) * 1000.0)
                                    .clamp(0.0, 1000.0)
                                    .round() as i64;
                                let ny = (((cy - wf.y) / wf.height) * 1000.0)
                                    .clamp(0.0, 1000.0)
                                    .round() as i64;
                                out.push_str(&format!(" @({nx},{ny})"));
                            }
                        } else {
                            out.push_str(&format!(
                                " @({},{})",
                                cx.round() as i64,
                                cy.round() as i64
                            ));
                        }
                    }
                }
                if !c.enabled {
                    out.push_str(" (disabled)");
                }
                out.push('\n');
            }
        }
        if !self.observations.is_empty() {
            out.push_str("Visible text observations:\n");
            for obs in self.observations.iter().take(20) {
                out.push_str("- ");
                out.push_str(obs);
                out.push('\n');
            }
        }
        out
    }
}

// ── Intent Plan Input Types (MCP Tool Contract) ──────────────────────────────

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntentTarget {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentOp {
    #[default]
    Auto,
    Click,
    DoubleClick,
    RightClick,
    Fill,
    Type,
    PressKey,
    Hotkey,
    Scroll,
    Menu,
    Verify,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum VariableSpec {
    Plain(String),
    Described {
        value: String,
        #[serde(default)]
        description: Option<String>,
    },
}

impl VariableSpec {
    pub fn literal_value(&self) -> &str {
        match self {
            VariableSpec::Plain(v) => v,
            VariableSpec::Described { value, .. } => value,
        }
    }

    pub fn redacted_label(&self, name: &str) -> String {
        match self {
            VariableSpec::Plain(_) => format!("<var:{name}>"),
            VariableSpec::Described {
                description: Some(desc),
                ..
            } if !desc.trim().is_empty() => format!("<var:{name} ({})>", desc.trim()),
            VariableSpec::Described { .. } => format!("<var:{name}>"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentStep {
    pub id: String,
    pub intent: String,
    #[serde(default)]
    pub op: IntentOp,
    /// Value for `fill`/`type` (supports `%var_name%` placeholders), key for
    /// `press_key`, or scroll direction (`up`/`down`/`left`/`right`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    /// Key chord for `hotkey`, e.g. `["cmd", "n"]`, or menu path for `menu`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keys: Option<Vec<String>>,
    /// Steps sharing a non-empty `same_view_group` are grounded together in ONE
    /// parallel Decision 2 request and executed as one `run_steps` batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same_view_group: Option<String>,
    /// If true, after executing this step the engine waits adaptively for
    /// `ui_tree_revision` to change before proceeding.
    #[serde(default)]
    pub expect_transition: bool,
    /// Optional postcondition checked via Decision 2 AFTER this step commits
    /// (including when this is the final step, catching transient optimistic UI
    /// updates that later revert with an error banner).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<String>,
    /// Optional settle delay (ms) before evaluating `verify` on async UI ops
    /// (e.g. playback start / network submit). Default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_settle_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PacingMode {
    #[default]
    Turbo,
    Batched,
    Normal,
}

/// Controls how `choice` option values are formatted for A/B benchmarking
/// (`empty` = `""` relying on shared `input`; `short_label` = concise `[role] label`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CriteriaMode {
    #[default]
    Empty,
    ShortLabel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentPolicy {
    #[serde(default)]
    pub pacing: PacingMode,
    #[serde(default)]
    pub criteria_mode: CriteriaMode,
    #[serde(default = "default_auto_act_confidence")]
    pub auto_act_confidence: f64,
    #[serde(default = "default_lazy_vision_min_confidence")]
    pub lazy_vision_min_confidence: f64,
    #[serde(default = "default_safety_confirm_score")]
    pub safety_confirm_score: f64,
    #[serde(default = "default_safety_critical_prob")]
    pub safety_critical_prob: f64,
    #[serde(default = "default_blocker_threshold")]
    pub blocker_threshold: f64,
    #[serde(default = "default_loading_threshold")]
    pub loading_threshold: f64,
    /// When true, do not halt on `has_blocker` before executing actions (useful
    /// when a recovery plan explicitly intends to dismiss an error dialog or
    /// navigate away from an error banner).
    #[serde(default)]
    pub ignore_blockers: bool,
    #[serde(default)]
    pub allow_foreground_fallback: bool,
    #[serde(default = "default_max_decisions")]
    pub max_decisions: u32,
    /// Soft wall-clock deadline (ms). When approached, the engine saves a
    /// resumable checkpoint before client MCP timeouts (e.g. 60 s) fire.
    #[serde(default = "default_deadline_ms", alias = "max_duration_ms")]
    pub deadline_ms: u64,
    #[serde(default = "default_max_auto_scrolls")]
    pub max_auto_scrolls: u32,
    #[serde(default = "default_max_loading_waits")]
    pub max_loading_waits: u32,
    #[serde(default = "default_settle_max_ms")]
    pub settle_max_ms: u64,
    /// Automatically fall back to 2-stage coarse-to-fine visual grid grounding
    /// (`8x6` -> `6x6` zoomed crop) on pure-pixel surfaces when no AX candidates
    /// exist or AX grounding cannot find the target. Default `true`.
    #[serde(default = "default_true")]
    pub enable_visual_grid: bool,
    /// Force pure-visual 2-stage grid grounding immediately without running an
    /// AX-candidate decision first (ideal for games, Canvas apps, remote desktops).
    #[serde(default)]
    pub visual_grid_only: bool,
}

fn default_auto_act_confidence() -> f64 {
    0.80
}
fn default_lazy_vision_min_confidence() -> f64 {
    0.15
}
fn default_safety_confirm_score() -> f64 {
    1.50
}
fn default_safety_critical_prob() -> f64 {
    0.25
}
fn default_blocker_threshold() -> f64 {
    0.70
}
fn default_loading_threshold() -> f64 {
    0.70
}
fn default_max_decisions() -> u32 {
    24
}
fn default_deadline_ms() -> u64 {
    20_000
}
fn default_max_auto_scrolls() -> u32 {
    3
}
fn default_max_loading_waits() -> u32 {
    4
}
fn default_settle_max_ms() -> u64 {
    400
}

impl IntentPolicy {
    /// Enforce immutable host safety ceilings so an untrusted MCP caller can
    /// only make safety/budget bounds *stricter*, never weaker (Codex P0-2).
    pub fn clamp_to_host_floor(&mut self, floor: &crate::HostSafetyFloor) {
        if !self.safety_confirm_score.is_finite() || self.safety_confirm_score < 0.0 {
            self.safety_confirm_score = floor.max_safety_confirm_score;
        } else {
            self.safety_confirm_score = self
                .safety_confirm_score
                .min(floor.max_safety_confirm_score);
        }
        if !self.safety_critical_prob.is_finite() || self.safety_critical_prob < 0.0 {
            self.safety_critical_prob = floor.max_safety_critical_prob;
        } else {
            self.safety_critical_prob = self
                .safety_critical_prob
                .min(floor.max_safety_critical_prob);
        }
        if !floor.allow_ignore_blockers {
            self.ignore_blockers = false;
        }
        self.deadline_ms = self.deadline_ms.clamp(1_000, floor.max_deadline_ms);
        self.max_decisions = self.max_decisions.clamp(1, floor.max_decisions);
        self.auto_act_confidence = self.auto_act_confidence.clamp(0.50, 0.99);
        self.lazy_vision_min_confidence = self
            .lazy_vision_min_confidence
            .clamp(0.05, self.auto_act_confidence);
        self.blocker_threshold = self.blocker_threshold.clamp(0.30, 0.90);
        self.loading_threshold = self.loading_threshold.clamp(0.30, 0.95);
    }
}

impl Default for IntentPolicy {
    fn default() -> Self {
        Self {
            pacing: PacingMode::Turbo,
            criteria_mode: CriteriaMode::Empty,
            auto_act_confidence: default_auto_act_confidence(),
            lazy_vision_min_confidence: default_lazy_vision_min_confidence(),
            safety_confirm_score: default_safety_confirm_score(),
            safety_critical_prob: default_safety_critical_prob(),
            blocker_threshold: default_blocker_threshold(),
            loading_threshold: default_loading_threshold(),
            ignore_blockers: false,
            allow_foreground_fallback: false,
            max_decisions: default_max_decisions(),
            deadline_ms: default_deadline_ms(),
            max_auto_scrolls: default_max_auto_scrolls(),
            max_loading_waits: default_max_loading_waits(),
            settle_max_ms: default_settle_max_ms(),
            enable_visual_grid: true,
            visual_grid_only: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReturnOptions {
    /// `"compact"` omits verbose traces on success; `"verbose"` includes full
    /// top-K candidates for every step.
    #[serde(default = "default_trace_level")]
    pub trace_level: String,
    #[serde(default = "default_true")]
    pub include_screenshot_on_halt: bool,
}

fn default_trace_level() -> String {
    "compact".to_owned()
}
fn default_true() -> bool {
    true
}

impl Default for ReturnOptions {
    fn default() -> Self {
        Self {
            trace_level: default_trace_level(),
            include_screenshot_on_halt: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentPlanRequest {
    #[serde(default)]
    pub session: Option<String>,
    /// Optional caller-generated idempotency key so retries after disconnect or
    /// cancellation can query the existing ledger without duplicate execution.
    #[serde(default)]
    pub client_run_id: Option<String>,
    #[serde(default, flatten)]
    pub target: IntentTarget,
    pub steps: Vec<IntentStep>,
    /// Stagehand-style secret/parameter variables referenced as `%name%` in
    /// step `value` fields. Literal values are never sent to Decision 2 or saved
    /// in traces.
    #[serde(default)]
    pub variables: BTreeMap<String, VariableSpec>,
    #[serde(default)]
    pub policy: IntentPolicy,
    #[serde(default)]
    pub return_options: ReturnOptions,
}

// ── Intermediate State & Output Types (MCP Tasks-aligned) ────────────────────

/// Aligned with MCP Tasks (`2025-11-25` / `2026-07-28`) lifecycle vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    InProgress,
    Completed,
    InputRequired,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HaltReason {
    SafetyGateTriggered,
    LowConfidenceAfterVision,
    UnexpectedBlocker,
    TargetNotFound,
    EscalationRequested,
    DriverRefused,
    PostconditionFailed,
    BudgetExhausted,
    DecisionApiError,
    AppNotAllowed,
    CrashRecoveryRequired,
    IdempotencyConflict,
    CancelledByClient,
}

/// Distinguishes whether physical input was actually sent to the OS vs held back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchState {
    #[default]
    NotSent,
    Dispatched,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputRequest {
    pub kind: String, // "confirm_action" | "disambiguate_target" | "resolve_blocker" | "continue_budget"
    pub step_id: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proposed_action: Option<Value>,
    /// SHA-256 digest binding `(checkpoint_id, step_id, action, target, args)`
    /// so a trusted host can verify what the user approved and mint a one-time
    /// `approval_token`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approval_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<CandidateAlternative>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSummary {
    pub checkpoint_id: String,
    pub resume_from_step_id: String,
    pub resume_from_index: usize,
    pub requires_host_approval: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_pid: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_window_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_snapshot_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound_ui_tree_revision: Option<u64>,
    pub expires_in_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Succeeded,
    PendingConfirm,
    EffectUnknown,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolvedVia {
    DirectDeterministic,
    AxSingle,
    AxBatch,
    LazyVision,
    BrowserCdp,
    VisualRegion,
    VisualGrid,
    Override,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateAlternative {
    pub key: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    pub role: String,
    pub label: String,
    pub prob: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepTimingMs {
    pub observe: u64,
    pub decide: u64,
    pub act: u64,
    pub settle: u64,
    pub verify: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetSummary {
    pub token: String,
    pub role: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepLedgerEntry {
    pub step_id: String,
    pub status: StepStatus,
    pub dispatch: DispatchState,
    pub resolved_via: ResolvedVia,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<TargetSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_alternatives: Vec<CandidateAlternative>,
    pub action_effect: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub timing_ms: StepTimingMs,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DecisionSignals {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prev_ok: Option<DecisionAnswer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_loading: Option<DecisionAnswer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_blocker: Option<DecisionAnswer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety: Option<DecisionAnswer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_verify: Option<DecisionAnswer>,
    pub vision_used: String, // "none" | "low" | "medium"
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HandoffContext {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ui_tree_revision: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tree_summary: Option<String>,
    pub screenshot_attached: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunTelemetry {
    pub total_wall_ms: u64,
    pub observe_ms: u64,
    pub decision_api_ms: u64,
    pub driver_act_ms: u64,
    pub settle_ms: u64,
    pub verify_ms: u64,
    pub decision_calls: u32,
    pub decision_input_tokens: u64,
    pub decision_output_tokens: u64,
    pub estimated_cost_usd: f64,
    pub slow_brain_turns_saved: u32,
}

/// Sequenced event stored in the durable per-run ledger (compatible with MCP
/// `notifications/progress` monotonic progress counter and `get_intent_trace`
/// `after_seq` pagination).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub seq: u64,
    pub phase: String,
    pub run_id: String,
    pub step_index: usize,
    pub step_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_group: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effect: Option<String>,
    pub message: String,
    pub elapsed_ms: u64,
}

/// Five-part `structuredContent` returned to the calling MCP Agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentRunResult {
    pub run_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client_run_id: Option<String>,
    pub status: RunStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub halt_reason: Option<HaltReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_request: Option<InputRequest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<CheckpointSummary>,
    pub step_ledger: Vec<StepLedgerEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_signals: Option<DecisionSignals>,
    pub handoff_context: HandoffContext,
    pub telemetry: RunTelemetry,
}
