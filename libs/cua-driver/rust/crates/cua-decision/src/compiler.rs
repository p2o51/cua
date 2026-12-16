// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc. & contributors

//! Input Aligner: converts Cua Driver observations (AX tree, CDP browser refs,
//! or `cua-perception` visual regions) + upcoming intent step(s) into a compact,
//! scrubbed, token-minimized Gemini Decision 2 request.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::types::{
    BoundingBox, Candidate, CandidateSource, CandidateTable, CriteriaMode, DecisionInputBlock,
    DecisionQuestion, DecisionRequest, IntentOp, IntentStep, MediaResolution, NoulCriteria,
    VariableSpec,
};
use crate::{
    CTL_DONE, CTL_ESCALATE, CTL_NO_MATCH, CTL_SCROLL_DOWN, CTL_SCROLL_UP, CTL_WAIT,
    DECISION_ALLOW_APPS_ENV, MAX_CANDIDATES,
};

pub const Q_PREV_OK: &str = "prev_ok";
pub const Q_IS_LOADING: &str = "is_loading";
pub const Q_HAS_BLOCKER: &str = "has_blocker";
pub const Q_SAFETY: &str = "safety";
pub const Q_POST_VERIFY: &str = "post_verify";

pub fn step_target_question_key(batch_offset: usize) -> String {
    format!("step_{batch_offset}_target")
}

pub fn step_verify_question_key(batch_offset: usize) -> String {
    format!("step_{batch_offset}_verify")
}

pub fn step_safety_question_key(batch_offset: usize) -> String {
    if batch_offset == 0 {
        Q_SAFETY.to_owned()
    } else {
        format!("step_{batch_offset}_safety")
    }
}

/// Enforce optional per-app cloud upload allowlist (`CUA_DRIVER_DECISION_ALLOW_APPS`).
pub fn is_app_allowed_for_cloud_decision(app_name: Option<&str>) -> bool {
    let Ok(raw) = std::env::var(DECISION_ALLOW_APPS_ENV) else {
        return true;
    };
    let entries: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if entries.is_empty() {
        return true;
    }
    let Some(app) = app_name.map(|s| s.trim().to_ascii_lowercase()) else {
        return false;
    };
    entries
        .iter()
        .any(|allowed| app == *allowed || app.contains(allowed))
}

/// Mask `%var_name%` placeholders in text sent to Decision 2 so secrets never
/// leave the local driver process.
pub fn mask_variables_in_text(text: &str, vars: &BTreeMap<String, VariableSpec>) -> String {
    if vars.is_empty() || !text.contains('%') {
        return text.to_owned();
    }
    let mut out = text.to_owned();
    for (name, spec) in vars {
        let placeholder = format!("%{name}%");
        if out.contains(&placeholder) {
            out = out.replace(&placeholder, &spec.redacted_label(name));
        }
    }
    out
}

/// Resolve `%var_name%` placeholders to literal values right before local Cua
/// Driver execution (`set_value` / `type_text`).
pub fn resolve_variables(text: &str, vars: &BTreeMap<String, VariableSpec>) -> String {
    if vars.is_empty() || !text.contains('%') {
        return text.to_owned();
    }
    let mut out = text.to_owned();
    for (name, spec) in vars {
        let placeholder = format!("%{name}%");
        if out.contains(&placeholder) {
            out = out.replace(&placeholder, spec.literal_value());
        }
    }
    out
}

/// Scrub any literal secret variable values out of arbitrary text (such as
/// window observations, tree summaries, or error details) so `%var%` values
/// typed into ordinary text fields never leak to cloud APIs, MCP responses,
/// or traces.
pub fn scrub_variable_literals(text: &str, vars: &BTreeMap<String, VariableSpec>) -> String {
    if vars.is_empty() || text.is_empty() {
        return text.to_owned();
    }
    let mut out = text.to_owned();
    for (name, spec) in vars {
        let lit = spec.literal_value();
        if !lit.is_empty() && out.contains(lit) {
            out = out.replace(lit, &format!("[REDACTED:{name}]"));
        }
    }
    out
}

fn parse_frame(v: Option<&Value>) -> Option<BoundingBox> {
    let obj = v?.as_object()?;
    let x = obj.get("x").and_then(Value::as_f64)?;
    let y = obj.get("y").and_then(Value::as_f64)?;
    let width = obj
        .get("width")
        .or_else(|| obj.get("w"))
        .and_then(Value::as_f64)?;
    let height = obj
        .get("height")
        .or_else(|| obj.get("h"))
        .and_then(Value::as_f64)?;
    Some(BoundingBox {
        x,
        y,
        width,
        height,
    })
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_owned()
    } else {
        let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn is_sensitive_field(role: &str, subrole: &str, label: &str, automation_id: &str) -> bool {
    let r = role.to_ascii_lowercase();
    let sr = subrole.to_ascii_lowercase();
    let l = label.to_ascii_lowercase();
    let aid = automation_id.to_ascii_lowercase();
    r.contains("securetext")
        || sr.contains("securetext")
        || r.contains("password")
        || sr.contains("password")
        || l.contains("password")
        || l.contains("passcode")
        || l.contains("secret")
        || l.contains("api key")
        || l.contains("api_key")
        || l.contains("apikey")
        || l.contains("token")
        || l.contains("credential")
        || l.contains("private key")
        || l.contains("密码")
        || l.contains("口令")
        || l.contains("密钥")
        || l.contains("秘钥")
        || l.contains("私钥")
        || l.contains("令牌")
        || aid.contains("password")
        || aid.contains("secret")
        || aid.contains("api_key")
        || aid.contains("apikey")
        || aid.contains("token")
}

fn is_noise_container_role(role: &str) -> bool {
    let r = role.to_ascii_lowercase();
    matches!(
        r.as_str(),
        "axgroup"
            | "group"
            | "axscrollarea"
            | "scrollarea"
            | "axsplitgroup"
            | "splitgroup"
            | "axlayoutarea"
            | "generic"
            | "pane"
            | "region"
            | "axwindow"
            | "window"
            | "axapplication"
            | "application"
    )
}

pub fn is_editable_role(role: &str) -> bool {
    let r = role.to_ascii_lowercase();
    r.contains("textfield")
        || r.contains("textarea")
        || r.contains("textbox")
        || r.contains("searchfield")
        || r.contains("combobox")
        || r.contains("edit")
        || r.contains("input")
        || r.contains("securetext")
}

pub fn is_clickable_role(role: &str) -> bool {
    let r = role.to_ascii_lowercase();
    r.contains("button")
        || r.contains("link")
        || r.contains("menu")
        || r.contains("tab")
        || r.contains("checkbox")
        || r.contains("radio")
        || r.contains("switch")
        || r.contains("toggle")
        || r.contains("row")
        || r.contains("cell")
        || r.contains("listitem")
        || r.contains("outline")
        || r.contains("popup")
}

/// Extract a bounded, password-scrubbed `CandidateTable` (`<= MAX_CANDIDATES`)
/// from a Cua `get_window_state` `structuredContent` payload.
pub fn extract_candidates_from_window_state(
    structured: &Value,
    fallback_markdown: Option<&str>,
    max_candidates: usize,
) -> CandidateTable {
    let limit = max_candidates.min(MAX_CANDIDATES);
    let mut table = CandidateTable {
        snapshot_id: structured
            .get("snapshot_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        ui_tree_revision: structured.get("ui_tree_revision").and_then(Value::as_u64),
        window_title: structured
            .get("window_title")
            .or_else(|| structured.get("title"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        app_name: structured
            .get("app_name")
            .or_else(|| structured.get("app"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        degraded: structured
            .get("degraded")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        degraded_reason: structured
            .get("degraded_reason")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        ..Default::default()
    };

    if let Some(elements) = structured.get("elements").and_then(Value::as_array) {
        for el in elements {
            if table.candidates.len() >= limit {
                break;
            }
            let Some(token) = el.get("element_token").and_then(Value::as_str) else {
                continue;
            };
            let role = el
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("element")
                .to_owned();
            let subrole = el.get("subrole").and_then(Value::as_str).unwrap_or("");
            let frame = parse_frame(el.get("screenshot_frame").or_else(|| el.get("frame")));
            if table.window_frame.is_none()
                && (role.eq_ignore_ascii_case("AXWindow") || role.eq_ignore_ascii_case("window"))
            {
                table.window_frame = frame.clone();
            }
            let automation_id = el
                .get("automation_id")
                .and_then(Value::as_str)
                .map(|s| truncate_str(s, 48))
                .filter(|s| !s.is_empty());
            let help = el
                .get("help")
                .and_then(Value::as_str)
                .map(|s| truncate_str(s, 48))
                .filter(|s| !s.is_empty());
            let label = el
                .get("label")
                .or_else(|| el.get("title"))
                .or_else(|| el.get("name"))
                .and_then(Value::as_str)
                .map(|s| truncate_str(s, 80))
                .unwrap_or_default();
            // Never upload raw values of password / secret fields to cloud APIs,
            // AND record their bounding boxes for pixel-level screenshot redaction.
            let sensitive = is_sensitive_field(
                &role,
                subrole,
                &label,
                automation_id.as_deref().unwrap_or(""),
            );
            if sensitive {
                if let Some(f) = &frame {
                    table.sensitive_frames.push(f.clone());
                } else {
                    table.has_unbounded_sensitive_field = true;
                }
            }
            let value = if sensitive {
                el.get("value")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|_| "[REDACTED]".to_owned())
            } else {
                el.get("value")
                    .and_then(Value::as_str)
                    .map(|s| truncate_str(s, 60))
                    .filter(|s| !s.is_empty())
            };
            let actions: Vec<String> = el
                .get("actions")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let enabled = el.get("enabled").and_then(Value::as_bool).unwrap_or(true);

            if is_noise_container_role(&role) && label.is_empty() && actions.is_empty() {
                continue;
            }

            let idx = table.candidates.len();
            table.candidates.push(Candidate {
                short_key: format!("e{idx:03}"),
                source: CandidateSource::Ax,
                native_ref: token.to_owned(),
                role,
                label,
                value,
                automation_id,
                help,
                enabled,
                actions,
                frame,
                capture_id: None,
            });
        }
    } else if let Some(md) = structured
        .get("tree_markdown")
        .and_then(Value::as_str)
        .or(fallback_markdown)
    {
        let snapshot_prefix = table.snapshot_id.as_deref().unwrap_or("snap");
        for line in md.lines() {
            if table.candidates.len() >= limit {
                break;
            }
            if let Some((row_id, role, label)) = parse_markdown_row(line) {
                if is_noise_container_role(&role) && label.is_empty() {
                    continue;
                }
                let idx = table.candidates.len();
                table.candidates.push(Candidate {
                    short_key: format!("e{idx:03}"),
                    source: CandidateSource::Ax,
                    native_ref: format!("{snapshot_prefix}:{row_id}"),
                    role,
                    label: truncate_str(&label, 80),
                    value: None,
                    automation_id: None,
                    help: None,
                    enabled: !line.contains("(disabled)"),
                    actions: Vec::new(),
                    frame: None,
                    capture_id: None,
                });
            }
        }
    }

    if let Some(obs_arr) = structured.get("observations").and_then(Value::as_array) {
        for obs in obs_arr.iter().take(24) {
            let role = obs.get("role").and_then(Value::as_str).unwrap_or("");
            let subrole = obs.get("subrole").and_then(Value::as_str).unwrap_or("");
            let label = obs.get("label").and_then(Value::as_str).unwrap_or("");
            let aid = obs
                .get("automation_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            if is_sensitive_field(role, subrole, label, aid) {
                if let Some(f) = parse_frame(obs.get("screenshot_frame").or_else(|| obs.get("frame")))
                {
                    table.sensitive_frames.push(f);
                } else {
                    table.has_unbounded_sensitive_field = true;
                }
                continue;
            }
            let text = obs
                .get("value")
                .or_else(|| obs.get("label"))
                .and_then(Value::as_str)
                .map(|s| truncate_str(s, 100))
                .unwrap_or_default();
            if !text.is_empty() {
                table.observations.push(text);
            }
        }
    }

    table.rebuild_index();
    table
}

/// Extract candidates from `parse_visual_regions` (`cua-perception`) output so
/// Canvas / non-AX windows reuse the exact same Decision 2 `choice` pipeline.
pub fn extract_candidates_from_perception(
    structured: &Value,
    capture_id: &str,
    max_candidates: usize,
) -> CandidateTable {
    let limit = max_candidates.min(MAX_CANDIDATES);
    let mut table = CandidateTable {
        degraded: false,
        ..Default::default()
    };
    if let Some(regions) = structured.get("regions").and_then(Value::as_array) {
        for region in regions {
            if table.candidates.len() >= limit {
                break;
            }
            let Some(frame) = parse_frame(region.get("bounds").or_else(|| region.get("frame")))
            else {
                continue;
            };
            let id = region
                .get("id")
                .or_else(|| region.get("region_id"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("region_{}", table.candidates.len()));
            let role = region
                .get("kind")
                .or_else(|| region.get("role"))
                .and_then(Value::as_str)
                .unwrap_or("visual_region")
                .to_owned();
            let label = region
                .get("text")
                .or_else(|| region.get("label"))
                .and_then(Value::as_str)
                .map(|s| truncate_str(s, 80))
                .unwrap_or_default();
            let idx = table.candidates.len();
            table.candidates.push(Candidate {
                short_key: format!("r{idx:03}"),
                source: CandidateSource::VisualRegion,
                native_ref: id,
                role,
                label,
                value: None,
                automation_id: None,
                help: None,
                enabled: true,
                actions: vec!["click".into()],
                frame: Some(frame),
                capture_id: Some(capture_id.to_owned()),
            });
        }
    }
    table.rebuild_index();
    table
}

fn parse_markdown_row(line: &str) -> Option<(String, String, String)> {
    let trimmed = line.trim_start();
    let rest = trimmed
        .strip_prefix("- [")
        .or_else(|| trimmed.strip_prefix("+ ["))
        .or_else(|| trimmed.strip_prefix("~ ["))
        .or_else(|| trimmed.strip_prefix('['))?;
    let (id, after_bracket) = rest.split_once(']')?;
    let id = id.trim();
    if id.is_empty() || !id.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let after = after_bracket.trim();
    if after.is_empty() {
        return None;
    }
    let mut parts = after.splitn(2, char::is_whitespace);
    let role = parts.next()?.to_owned();
    let label = parts
        .next()
        .map(|s| {
            let s = s.trim();
            if let Some(inner) = s.strip_prefix('"') {
                inner.split('"').next().unwrap_or("").to_owned()
            } else {
                s.to_owned()
            }
        })
        .unwrap_or_default();
    Some((id.to_owned(), role, label))
}

pub fn filter_candidates_for_op<'a>(table: &'a CandidateTable, op: IntentOp) -> Vec<&'a Candidate> {
    let filtered: Vec<&Candidate> = match op {
        IntentOp::Fill | IntentOp::Type => table
            .candidates
            .iter()
            .filter(|c| is_editable_role(&c.role))
            .collect(),
        IntentOp::Click | IntentOp::DoubleClick | IntentOp::RightClick | IntentOp::Menu => table
            .candidates
            .iter()
            .filter(|c| is_clickable_role(&c.role) || !c.actions.is_empty())
            .collect(),
        _ => table.candidates.iter().collect(),
    };
    if filtered.is_empty() {
        table.candidates.iter().collect()
    } else {
        filtered
    }
}

fn insert_control_options(criteria: &mut BTreeMap<String, String>) {
    criteria.insert(
        CTL_DONE.into(),
        "The subgoal is already satisfied on screen; no action needed.".into(),
    );
    criteria.insert(
        CTL_NO_MATCH.into(),
        "No listed candidate matches the intended UI control on this view.".into(),
    );
    criteria.insert(
        CTL_WAIT.into(),
        "The interface is still loading or transitioning; wait briefly.".into(),
    );
    criteria.insert(
        CTL_SCROLL_DOWN.into(),
        "Target element is likely below the visible viewport; scroll down.".into(),
    );
    criteria.insert(
        CTL_SCROLL_UP.into(),
        "Target element is likely above the visible viewport; scroll up.".into(),
    );
    criteria.insert(
        CTL_ESCALATE.into(),
        "Screen is blocked, ambiguous across similar targets, or needs higher-level replanning."
            .into(),
    );
}

#[derive(Debug, Clone)]
pub struct CompiledDecisionRequest {
    pub request: DecisionRequest,
    pub step_count: usize,
    pub vision_resolution: Option<MediaResolution>,
}

/// Compile 1..K same-view steps into a single Gemini Decision 2 request.
#[allow(clippy::too_many_arguments)]
pub fn compile_batch_decision_request(
    model: &str,
    table: &CandidateTable,
    steps: &[&IntentStep],
    variables: &BTreeMap<String, VariableSpec>,
    criteria_mode: CriteriaMode,
    last_step_summary: Option<&str>,
    screenshot: Option<(&str, &str, MediaResolution)>,
    include_prev_ok: bool,
) -> CompiledDecisionRequest {
    let mut scrubbed_table = table.clone();
    scrubbed_table.scrub_secrets(variables);

    let mut shared_text = String::with_capacity(2048);
    if let Some(prev) = last_step_summary {
        shared_text.push_str("Previous action: ");
        shared_text.push_str(&scrub_variable_literals(prev, variables));
        shared_text.push('\n');
    }
    shared_text.push_str(&scrubbed_table.format_compact_input_ex(screenshot.is_some()));

    let mut input = vec![DecisionInputBlock::Text { text: shared_text }];
    let vision_resolution = if let Some((b64, mime, res)) = screenshot {
        input.push(DecisionInputBlock::Image {
            data: b64.to_owned(),
            mime_type: mime.to_owned(),
            resolution: Some(res),
        });
        Some(res)
    } else {
        None
    };

    let mut questions = BTreeMap::new();
    let mut seen_choice_dedup: std::collections::HashMap<(IntentOp, String), usize> =
        std::collections::HashMap::new();
    let mut first_step_desc = String::new();

    let safety_criteria = vec![
        "Read-only navigation, focusing, or scrolling.".into(),
        "Reversible local draft, search, or form field editing.".into(),
        "Destructive local action such as permanent deletion or system setting change.".into(),
        "Irreversible external side effect: sending message/email, payment, publishing, or submitting credentials.".into(),
    ];

    for (offset, step) in steps.iter().enumerate() {
        let masked_intent = mask_variables_in_text(&step.intent, variables);
        let masked_val = step
            .value
            .as_deref()
            .map(|v| mask_variables_in_text(v, variables));

        let step_desc = if let Some(val) = &masked_val {
            format!("{} (value={})", masked_intent, val)
        } else {
            masked_intent.clone()
        };
        if offset == 0 {
            first_step_desc = step_desc.clone();
        }

        // Per-step safety evaluation (parallel in the same ~300ms call!) so
        // safe prefix form edits commit before pausing right at a risky Submit/Send step.
        if offset == 0 || !seen_choice_dedup.contains_key(&(step.op, step.intent.clone())) {
            questions.insert(
                step_safety_question_key(offset),
                DecisionQuestion::Score {
                    instructions: format!(
                        "Rate the irreversibility and external side-effect risk of this single step: {step_desc}"
                    ),
                    criteria: safety_criteria.clone(),
                },
            );
        }

        if step.op == IntentOp::Verify {
            let check = step
                .verify
                .as_deref()
                .map(|v| mask_variables_in_text(v, variables))
                .unwrap_or(masked_intent);
            questions.insert(
                step_verify_question_key(offset),
                DecisionQuestion::Noul {
                    instructions: format!(
                        "Is this condition currently satisfied on screen? {check}"
                    ),
                    criteria: Some(NoulCriteria {
                        true_description: Some(
                            "Clear evidence in the visible UI elements or observations.".into(),
                        ),
                        false_description: Some(
                            "Not yet satisfied, absent, or contradicted by an error message."
                                .into(),
                        ),
                    }),
                },
            );
            continue;
        }

        if matches!(
            step.op,
            IntentOp::PressKey | IntentOp::Hotkey | IntentOp::Scroll
        ) {
            continue;
        }

        // Deduplicate identical `(op, intent)` questions in the same same-view
        // batch (e.g. clicking digit 8 three times for "888") to save tokens & latency.
        if seen_choice_dedup.contains_key(&(step.op, step.intent.clone())) {
            continue;
        }
        seen_choice_dedup.insert((step.op, step.intent.clone()), offset);

        let candidates = filter_candidates_for_op(&scrubbed_table, step.op);
        let mut criteria = BTreeMap::new();
        for c in candidates.iter().take(MAX_CANDIDATES) {
            let desc = match criteria_mode {
                CriteriaMode::Empty => String::new(),
                CriteriaMode::ShortLabel => {
                    if c.label.is_empty() {
                        format!("[{}]", c.role)
                    } else {
                        format!("[{}] {}", c.role, truncate_str(&c.label, 40))
                    }
                }
            };
            criteria.insert(c.short_key.clone(), desc);
        }
        insert_control_options(&mut criteria);

        let mut instructions = format!(
            "Subgoal ({:?}): {}. Pick the single matching candidate ID from the shared list (using labels, id/help, and @(x,y) screenshot coordinates when shown), or pick ctl_no_match / ctl_scroll_down / another ctl_* action if none fits.",
            step.op, masked_intent
        );
        if let Some(val) = &masked_val {
            instructions.push_str(&format!(" Value to enter: {val}."));
        }

        questions.insert(
            step_target_question_key(offset),
            DecisionQuestion::Choice {
                instructions,
                criteria,
            },
        );
    }

    if include_prev_ok {
        let prev_desc = last_step_summary.unwrap_or("the previous step");
        questions.insert(
            Q_PREV_OK.into(),
            DecisionQuestion::Noul {
                instructions: format!(
                    "Based on the current window state, did {prev_desc} take effect without errors?"
                ),
                criteria: None,
            },
        );
    }

    questions.insert(
        Q_IS_LOADING.into(),
        DecisionQuestion::Noul {
            instructions: "Is the window currently loading, spinning, or mid-transition so the agent should wait before acting?".into(),
            criteria: None,
        },
    );

    questions.insert(
        Q_HAS_BLOCKER.into(),
        DecisionQuestion::Noul {
            instructions: format!(
                "Is an unexpected blocking modal dialog, conflict alert overlay, CAPTCHA, permission prompt, or login wall actively PREVENTING the requested step ({first_step_desc})? Answer false if an error is only a non-blocking inline status label from a past action, or if the requested step is explicitly switching tabs, retrying another item, or dismissing the alert."
            ),
            criteria: None,
        },
    );

    CompiledDecisionRequest {
        request: DecisionRequest {
            model: model.to_owned(),
            input,
            questions,
        },
        step_count: steps.len(),
        vision_resolution,
    }
}

/// Compile a dedicated post-action verification request (also runs after the
/// final step when `step.verify` is set, catching transient optimistic UI flips
/// that later revert with an error banner).
pub fn compile_post_verify_request(
    model: &str,
    table: &CandidateTable,
    verify_condition: &str,
    variables: &BTreeMap<String, VariableSpec>,
    screenshot: Option<(&str, &str, MediaResolution)>,
) -> DecisionRequest {
    let mut scrubbed_table = table.clone();
    scrubbed_table.scrub_secrets(variables);
    let masked = mask_variables_in_text(verify_condition, variables);
    let mut input = vec![DecisionInputBlock::Text {
        text: scrubbed_table.format_compact_input_ex(screenshot.is_some()),
    }];
    if let Some((b64, mime, res)) = screenshot {
        input.push(DecisionInputBlock::Image {
            data: b64.to_owned(),
            mime_type: mime.to_owned(),
            resolution: Some(res),
        });
    }
    let mut questions = BTreeMap::new();
    questions.insert(
        Q_POST_VERIFY.into(),
        DecisionQuestion::Noul {
            instructions: format!(
                "Verify postcondition on current window state: {masked}. Return true ONLY if positive evidence is present and no error banner contradicts it."
            ),
            criteria: Some(NoulCriteria {
                true_description: Some(
                    "Postcondition is clearly satisfied with no contradicting error.".into(),
                ),
                false_description: Some(
                    "Postcondition is not satisfied, reverted, or an error notice is visible."
                        .into(),
                ),
            }),
        },
    );
    questions.insert(
        Q_HAS_BLOCKER.into(),
        DecisionQuestion::Noul {
            instructions:
                "Does the current window show an error alert, failure banner, or blocking modal?"
                    .into(),
            criteria: None,
        },
    );
    DecisionRequest {
        model: model.to_owned(),
        input,
        questions,
    }
}

/// Compile a standalone safety evaluation request for a single resolved action
/// (used by `resume_intent_plan(override_step=...)` so manual target overrides
/// never bypass host safety gates — Codex P0-2).
pub fn compile_single_safety_request(
    model: &str,
    table: &CandidateTable,
    action_description: &str,
    variables: &BTreeMap<String, VariableSpec>,
) -> DecisionRequest {
    let mut scrubbed_table = table.clone();
    scrubbed_table.scrub_secrets(variables);
    let masked = mask_variables_in_text(action_description, variables);
    let input = vec![DecisionInputBlock::Text {
        text: scrubbed_table.format_compact_input(),
    }];
    let mut questions = BTreeMap::new();
    questions.insert(
        Q_SAFETY.into(),
        DecisionQuestion::Score {
            instructions: format!(
                "Rate the irreversibility and external side-effect risk of executing this overridden action: {masked}"
            ),
            criteria: vec![
                "Read-only navigation, focusing, or scrolling.".into(),
                "Reversible local draft, search, or form field editing.".into(),
                "Destructive local action such as permanent deletion or system setting change.".into(),
                "Irreversible external side effect: sending message/email, payment, publishing, or submitting credentials.".into(),
            ],
        },
    );
    DecisionRequest {
        model: model.to_owned(),
        input,
        questions,
    }
}

/// Pixel-redact sensitive field bounding boxes on a base64 PNG/JPEG screenshot
/// BEFORE uploading it to cloud Decision 2 or returning it in handoffs (Codex P0-5).
///
/// Fail-closed invariant: if the window contains a sensitive field whose bounds
/// could not be mapped onto the image (`has_unbounded_sensitive_field` or missing
/// `window_frame`), returns `Err(...)` so the caller refuses the upload instead
/// of leaking unredacted pixels.
pub fn redact_screenshot_bytes(
    b64: &str,
    mime: &str,
    table: &CandidateTable,
) -> Result<(String, String), String> {
    use base64::Engine;
    use std::io::Cursor;

    if table.sensitive_frames.is_empty() && !table.has_unbounded_sensitive_field {
        return Ok((b64.to_owned(), mime.to_owned()));
    }
    if table.has_unbounded_sensitive_field {
        return Err(
            "refusing screenshot upload: sensitive/secret field has no bounding box for pixel redaction"
                .into(),
        );
    }
    let Some(wf) = &table.window_frame else {
        return Err(
            "refusing screenshot upload: missing window_frame to map sensitive field pixel bounds"
                .into(),
        );
    };
    if wf.width <= 1.0 || wf.height <= 1.0 {
        return Err("refusing screenshot upload: degenerate window_frame".into());
    }

    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("failed to decode screenshot base64 for redaction: {e}"))?;
    let dyn_img = image::load_from_memory(&raw)
        .map_err(|e| format!("failed to parse screenshot image for redaction: {e}"))?;
    let mut rgba = dyn_img.to_rgba8();
    let (img_w, img_h) = rgba.dimensions();
    if img_w == 0 || img_h == 0 {
        return Err("refusing screenshot upload: empty image dimensions".into());
    }

    let scale_x = (img_w as f64) / wf.width;
    let scale_y = (img_h as f64) / wf.height;
    let pad: i64 = 4;

    for box_f in &table.sensitive_frames {
        let x0 = (((box_f.x - wf.x) * scale_x).floor() as i64 - pad).clamp(0, img_w as i64) as u32;
        let y0 = (((box_f.y - wf.y) * scale_y).floor() as i64 - pad).clamp(0, img_h as i64) as u32;
        let x1 = (((box_f.x + box_f.width - wf.x) * scale_x).ceil() as i64 + pad)
            .clamp(0, img_w as i64) as u32;
        let y1 = (((box_f.y + box_f.height - wf.y) * scale_y).ceil() as i64 + pad)
            .clamp(0, img_h as i64) as u32;
        for py in y0..y1 {
            for px in x0..x1 {
                rgba.put_pixel(px, py, image::Rgba([0, 0, 0, 255]));
            }
        }
    }

    let mut out_bytes = Vec::new();
    let out_mime = if mime.contains("jpeg") || mime.contains("jpg") {
        let rgb = image::DynamicImage::ImageRgba8(rgba).to_rgb8();
        rgb.write_to(&mut Cursor::new(&mut out_bytes), image::ImageFormat::Jpeg)
            .map_err(|e| format!("failed to re-encode redacted JPEG: {e}"))?;
        "image/jpeg".to_owned()
    } else {
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut Cursor::new(&mut out_bytes), image::ImageFormat::Png)
            .map_err(|e| format!("failed to re-encode redacted PNG: {e}"))?;
        "image/png".to_owned()
    };

    Ok((
        base64::engine::general_purpose::STANDARD.encode(out_bytes),
        out_mime,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn scrubs_secure_password_field_values_before_cloud_upload() {
        let state = json!({
            "snapshot_id": "s1",
            "elements": [
                {"element_token": "s1:0", "role": "AXSecureTextField", "label": "Password", "value": "my-real-pw", "enabled": true},
                {"element_token": "s1:1", "role": "AXTextField", "label": "Email", "value": "ada@example.com", "enabled": true}
            ]
        });
        let table = extract_candidates_from_window_state(&state, None, MAX_CANDIDATES);
        let formatted = table.format_compact_input();
        assert!(!formatted.contains("my-real-pw"));
        assert!(formatted.contains("[REDACTED]"));
        assert!(formatted.contains("ada@example.com"));
    }

    #[test]
    fn supports_empty_and_short_label_criteria_modes_within_255_cap() {
        let mut elements = Vec::new();
        for i in 0..300 {
            elements.push(json!({
                "element_token": format!("s0001:{i}"),
                "role": if i < 10 { "AXTextField" } else { "AXButton" },
                "label": format!("Control {i}"),
                "enabled": true,
                "actions": ["AXPress"]
            }));
        }
        let state = json!({"snapshot_id": "s0001", "elements": elements});
        let table = extract_candidates_from_window_state(&state, None, 300);
        assert_eq!(table.candidates.len(), MAX_CANDIDATES);

        let s1 = IntentStep {
            id: "s1".into(),
            intent: "Fill First Name".into(),
            op: IntentOp::Fill,
            value: Some("Maya".into()),
            keys: None,
            same_view_group: Some("form".into()),
            expect_transition: false,
            verify: None,
            verify_settle_ms: None,
        };
        let compiled_empty = compile_batch_decision_request(
            "gemini-decision-2",
            &table,
            &[&s1],
            &BTreeMap::new(),
            CriteriaMode::Empty,
            None,
            None,
            false,
        );
        match compiled_empty.request.questions.get("step_0_target") {
            Some(DecisionQuestion::Choice { criteria, .. }) => {
                // 10 text fields + 6 ctl_* keys = 16
                assert_eq!(criteria.len(), 16);
                assert_eq!(criteria.get("e000").map(String::as_str), Some(""));
                assert!(criteria.contains_key(CTL_NO_MATCH));
            }
            other => panic!("unexpected: {other:?}"),
        }

        let compiled_short = compile_batch_decision_request(
            "gemini-decision-2",
            &table,
            &[&s1],
            &BTreeMap::new(),
            CriteriaMode::ShortLabel,
            None,
            None,
            false,
        );
        match compiled_short.request.questions.get("step_0_target") {
            Some(DecisionQuestion::Choice { criteria, .. }) => {
                assert_eq!(
                    criteria.get("e000").map(String::as_str),
                    Some("[AXTextField] Control 0")
                );
            }
            other => panic!("unexpected: {other:?}"),
        }
    }
}
