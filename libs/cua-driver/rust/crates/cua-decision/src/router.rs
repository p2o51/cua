// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc. & contributors

//! Output Aligner & Calibration State Machine:
//! Translates Gemini Decision 2 calibrated probabilities into Cua Driver actions,
//! same-view prefix commits, Lazy Vision retries, safety confirmations, or clean
//! structured handoffs.

use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Value};

use crate::compiler::{
    is_editable_role, resolve_variables, step_safety_question_key, step_target_question_key,
    step_verify_question_key, Q_HAS_BLOCKER, Q_IS_LOADING, Q_PREV_OK, Q_SAFETY,
};
use crate::types::{
    Candidate, CandidateAlternative, CandidateSource, CandidateTable, DecisionAnswer,
    DecisionResponse, DecisionSignals, HaltReason, IntentOp, IntentPolicy, IntentStep,
    MediaResolution, ResolvedVia, TargetSummary, VariableSpec,
};
use crate::{CTL_DONE, CTL_ESCALATE, CTL_NO_MATCH, CTL_SCROLL_DOWN, CTL_SCROLL_UP, CTL_WAIT};

#[derive(Debug, Clone)]
pub struct BoundCuaAction {
    pub step_index_in_batch: usize,
    pub step_id: String,
    pub tool: String,
    pub args: Value,
    pub resolved_via: ResolvedVia,
    pub target: Option<TargetSummary>,
    pub confidence: Option<f64>,
    pub top_alternatives: Vec<CandidateAlternative>,
}

#[derive(Debug, Clone)]
pub enum PrefixStopReason {
    /// Every step in the batch was cleanly resolved and committed.
    BatchComplete,
    /// Step `index` collided on the same target token as an earlier step in this batch.
    TargetCollision { index: usize },
    /// Step `index` needs Lazy Vision or fresh re-grounding after executing the prefix.
    NeedsReevaluation { index: usize },
    /// Step `index` is already satisfied (`ctl_done`) and can be skipped.
    StepAlreadyDone { index: usize },
}

#[derive(Debug, Clone)]
pub enum BatchRoutingDecision {
    /// Commit a non-empty contiguous prefix of steps in one `run_steps` batch.
    CommitPrefix {
        actions: Vec<BoundCuaAction>,
        consumed_steps: usize,
        stop_reason: PrefixStopReason,
        signals: DecisionSignals,
    },
    /// Step 0 was already satisfied (`ctl_done` or verify `noul >= auto_act_confidence`).
    AlreadySatisfied {
        step_id: String,
        confidence: f64,
        signals: DecisionSignals,
    },
    /// UI is loading (`is_loading` high or `ctl_wait`); sleep briefly and retry.
    WaitLoading { signals: DecisionSignals },
    /// Auto-scroll the window and re-ground.
    AutoScroll {
        direction: &'static str,
        step_id: String,
        confidence: f64,
        signals: DecisionSignals,
    },
    /// Confidence landed in `[lazy_vision_min_confidence, auto_act_confidence)`
    /// without a screenshot attached yet; retry with a low-resolution screenshot.
    RetryWithVision {
        step_id: String,
        confidence: f64,
        top_alternatives: Vec<CandidateAlternative>,
        signals: DecisionSignals,
        fallback_reason: HaltReason,
        fallback_message: String,
    },
    /// Safety gate triggered; pause and return an `input_required` checkpoint
    /// bound to ONLY this single action (Codex P0-1).
    PauseForConfirmation {
        step_id: String,
        safety_score: f64,
        proposed_action: Option<Value>,
        /// Exact resolved action to execute once the host mints an approval token
        /// (with secret variable placeholders kept unexpanded until execution).
        proposed_bound: Option<BoundCuaAction>,
        signals: DecisionSignals,
    },
    /// Stop cleanly and hand structured context back to the calling Agent.
    Halt {
        step_id: String,
        reason: HaltReason,
        message: String,
        confidence: Option<f64>,
        top_alternatives: Vec<CandidateAlternative>,
        signals: DecisionSignals,
    },
}

pub fn top_alternatives(
    probabilities: &BTreeMap<String, f64>,
    table: &CandidateTable,
    limit: usize,
) -> Vec<CandidateAlternative> {
    let mut ranked: Vec<(&String, f64)> = probabilities.iter().map(|(k, &v)| (k, v)).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
        .into_iter()
        .take(limit)
        .map(|(key, prob)| {
            if let Some(c) = table.get(key) {
                CandidateAlternative {
                    key: key.clone(),
                    token: Some(c.native_ref.clone()),
                    role: c.role.clone(),
                    label: c.label.clone(),
                    prob,
                }
            } else {
                CandidateAlternative {
                    key: key.clone(),
                    token: None,
                    role: "control".into(),
                    label: key.clone(),
                    prob,
                }
            }
        })
        .collect()
}

/// Deterministically bind `(IntentOp, Candidate, resolved value, keys)` into a
/// concrete Cua Driver tool name and argument payload.
pub fn bind_cua_action(
    step: &IntentStep,
    candidate: Option<&Candidate>,
    variables: &BTreeMap<String, VariableSpec>,
    pid: Option<i64>,
    window_id: Option<u64>,
) -> Result<(String, Value), String> {
    let mut args = serde_json::Map::new();
    if let Some(p) = pid {
        args.insert("pid".into(), json!(p));
    }
    if let Some(w) = window_id {
        args.insert("window_id".into(), json!(w));
    }

    let resolved_value = step
        .value
        .as_deref()
        .map(|v| resolve_variables(v, variables));

    match step.op {
        IntentOp::PressKey => {
            let key = resolved_value
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("step `{}` (press_key) requires `value`", step.id))?;
            args.insert("key".into(), json!(key));
            return Ok(("press_key".into(), Value::Object(args)));
        }
        IntentOp::Hotkey => {
            let keys = step
                .keys
                .as_ref()
                .filter(|k| !k.is_empty())
                .ok_or_else(|| format!("step `{}` (hotkey) requires `keys`", step.id))?;
            args.insert("keys".into(), json!(keys));
            return Ok(("hotkey".into(), Value::Object(args)));
        }
        IntentOp::Scroll => {
            let direction = resolved_value.as_deref().unwrap_or("down");
            args.insert("direction".into(), json!(direction));
            args.insert("amount".into(), json!(3));
            return Ok(("scroll".into(), Value::Object(args)));
        }
        _ => {}
    }

    let c = candidate.ok_or_else(|| format!("step `{}` requires a resolved UI target", step.id))?;

    match c.source {
        CandidateSource::Ax => {
            args.insert("element_token".into(), json!(c.native_ref));
        }
        CandidateSource::BrowserCdp => {
            args.insert("ref".into(), json!(c.native_ref));
        }
        CandidateSource::VisualRegion => {
            let Some(frame) = &c.frame else {
                return Err(format!(
                    "visual region `{}` missing frame bounds",
                    c.short_key
                ));
            };
            let (cx, cy) = frame.center();
            args.insert("x".into(), json!(cx.round()));
            args.insert("y".into(), json!(cy.round()));
            if let Some(cap) = &c.capture_id {
                args.insert("capture_id".into(), json!(cap));
            }
        }
    }

    let tool = match step.op {
        IntentOp::Click => "click",
        IntentOp::DoubleClick => "double_click",
        IntentOp::RightClick => "right_click",
        IntentOp::Fill => {
            let val = resolved_value
                .ok_or_else(|| format!("step `{}` (fill) requires `value`", step.id))?;
            args.insert("value".into(), json!(val));
            "set_value"
        }
        IntentOp::Type => {
            let val = resolved_value
                .ok_or_else(|| format!("step `{}` (type) requires `value`", step.id))?;
            args.insert("text".into(), json!(val));
            "type_text"
        }
        IntentOp::Menu => {
            if let Some(path) = &step.keys {
                args.remove("element_token");
                args.insert("path".into(), json!(path));
                "invoke_menu"
            } else {
                "click"
            }
        }
        IntentOp::Auto => {
            if let Some(val) = resolved_value {
                if is_editable_role(&c.role) {
                    args.insert("value".into(), json!(val));
                    "set_value"
                } else {
                    args.insert("text".into(), json!(val));
                    "type_text"
                }
            } else {
                "click"
            }
        }
        IntentOp::PressKey | IntentOp::Hotkey | IntentOp::Scroll | IntentOp::Verify => {
            unreachable!()
        }
    };

    Ok((tool.to_owned(), Value::Object(args)))
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_batch_decision(
    response: &DecisionResponse,
    table: &CandidateTable,
    steps: &[&IntentStep],
    variables: &BTreeMap<String, VariableSpec>,
    policy: &IntentPolicy,
    vision_used: Option<MediaResolution>,
    pid: Option<i64>,
    window_id: Option<u64>,
) -> BatchRoutingDecision {
    let vision_str = match vision_used {
        None => "none",
        Some(MediaResolution::Low) => "low",
        Some(MediaResolution::Medium) => "medium",
        Some(MediaResolution::High) => "high",
        Some(MediaResolution::UltraHigh) => "ultra_high",
    };

    let signals = DecisionSignals {
        prev_ok: response.answers.get(Q_PREV_OK).cloned(),
        is_loading: response.answers.get(Q_IS_LOADING).cloned(),
        has_blocker: response.answers.get(Q_HAS_BLOCKER).cloned(),
        safety: response.answers.get(Q_SAFETY).cloned(),
        post_verify: None,
        vision_used: vision_str.to_owned(),
    };

    let first_step_id = steps
        .first()
        .map(|s| s.id.clone())
        .unwrap_or_else(|| "s0".into());

    // 1. Inline Safety Gate: inspect expected score + per-level high-risk mass
    //    (NEVER use `score.confidence` as a danger probability, since on
    //    Decision 2 it measures distribution clustering rather than danger).
    if let Some(DecisionAnswer::Score {
        score,
        probabilities,
        ..
    }) = response.answers.get(Q_SAFETY)
    {
        let critical_prob = probabilities.get("3").copied().unwrap_or(0.0);
        if *score >= policy.safety_confirm_score || critical_prob >= policy.safety_critical_prob {
            // Note: bind `proposed_action` using empty_vars so secrets never leak
            // into confirmation payloads or traces; `proposed_bound` records the
            // exact single target/tool approved by the host (Codex P0-1).
            let (proposed, proposed_bound) = if let Some(s) = steps.first() {
                let target_choice =
                    response
                        .answers
                        .get(&step_target_question_key(0))
                        .and_then(|ans| match ans {
                            DecisionAnswer::Choice { choice, .. } => table.get(choice),
                            _ => None,
                        });
                let target_conf = response
                    .answers
                    .get(&step_target_question_key(0))
                    .and_then(|ans| match ans {
                        DecisionAnswer::Choice { confidence, .. } => Some(*confidence),
                        _ => None,
                    });
                let empty_vars = BTreeMap::new();
                match bind_cua_action(s, target_choice, &empty_vars, pid, window_id) {
                    Ok((tool, args)) => {
                        let json_val = json!({"tool": tool, "args": args});
                        let bound = BoundCuaAction {
                            step_index_in_batch: 0,
                            step_id: s.id.clone(),
                            tool,
                            args,
                            resolved_via: ResolvedVia::AxSingle,
                            target: target_choice.map(|c| TargetSummary {
                                token: c.native_ref.clone(),
                                role: c.role.clone(),
                                label: c.label.clone(),
                            }),
                            confidence: target_conf,
                            top_alternatives: Vec::new(),
                        };
                        (Some(json_val), Some(bound))
                    }
                    Err(_) => (None, None),
                }
            } else {
                (None, None)
            };
            return BatchRoutingDecision::PauseForConfirmation {
                step_id: first_step_id,
                safety_score: *score,
                proposed_action: proposed,
                proposed_bound,
                signals,
            };
        }
    }

    // 2. Unexpected blocker detection (modal, error alert, CAPTCHA, login wall),
    //    unless caller explicitly opted into recovery mode (`ignore_blockers`).
    if !policy.ignore_blockers {
        if let Some(DecisionAnswer::Noul { noul, confidence }) = response.answers.get(Q_HAS_BLOCKER)
        {
            if *noul >= policy.blocker_threshold {
                return BatchRoutingDecision::Halt {
                    step_id: first_step_id,
                    reason: HaltReason::UnexpectedBlocker,
                    message: format!(
                        "Unexpected modal, error notice, CAPTCHA, or login wall detected (P={noul:.2})"
                    ),
                    confidence: Some(*confidence),
                    top_alternatives: Vec::new(),
                    signals,
                };
            }
        }
    }

    // 3. Loading / mid-transition check.
    if let Some(DecisionAnswer::Noul { noul, .. }) = response.answers.get(Q_IS_LOADING) {
        if *noul >= policy.loading_threshold {
            return BatchRoutingDecision::WaitLoading { signals };
        }
    }

    // 4. Resolve each step in the same-view batch, committing the longest safe
    //    high-confidence prefix without accidental target collisions.
    let mut actions = Vec::new();
    let mut used_tokens: HashMap<String, (IntentOp, String)> = HashMap::new();
    let mut dedup_question_offset: HashMap<(IntentOp, String), usize> = HashMap::new();
    let is_batch = steps.len() > 1;

    for (offset, step) in steps.iter().enumerate() {
        // Per-step safety check for subsequent steps (offset > 0): if step `offset`
        // is risky, commit the safe prefix `0..offset` first so the next iteration
        // pauses cleanly right before the risky step!
        if offset > 0 {
            let s_key = step_safety_question_key(offset);
            if let Some(DecisionAnswer::Score {
                score,
                probabilities,
                ..
            }) = response.answers.get(&s_key)
            {
                let critical_prob = probabilities.get("3").copied().unwrap_or(0.0);
                if *score >= policy.safety_confirm_score
                    || critical_prob >= policy.safety_critical_prob
                {
                    if !actions.is_empty() {
                        return BatchRoutingDecision::CommitPrefix {
                            consumed_steps: actions.len(),
                            actions,
                            stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                            signals,
                        };
                    }
                    return BatchRoutingDecision::PauseForConfirmation {
                        step_id: step.id.clone(),
                        safety_score: *score,
                        proposed_action: None,
                        proposed_bound: None,
                        signals,
                    };
                }
            }
        }
        if step.op == IntentOp::Verify {
            let key = step_verify_question_key(offset);
            if let Some(DecisionAnswer::Noul { noul, confidence }) = response.answers.get(&key) {
                if *noul >= policy.auto_act_confidence {
                    if actions.is_empty() {
                        return BatchRoutingDecision::AlreadySatisfied {
                            step_id: step.id.clone(),
                            confidence: *confidence,
                            signals,
                        };
                    }
                    return BatchRoutingDecision::CommitPrefix {
                        consumed_steps: actions.len(),
                        actions,
                        stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                        signals,
                    };
                }
                if actions.is_empty() {
                    if vision_used.is_none() && *noul >= policy.lazy_vision_min_confidence {
                        return BatchRoutingDecision::RetryWithVision {
                            step_id: step.id.clone(),
                            confidence: *confidence,
                            top_alternatives: Vec::new(),
                            signals,
                            fallback_reason: HaltReason::PostconditionFailed,
                            fallback_message: format!(
                                "Verification failed for step `{}` (P(true)={noul:.2})",
                                step.id
                            ),
                        };
                    }
                    return BatchRoutingDecision::Halt {
                        step_id: step.id.clone(),
                        reason: HaltReason::PostconditionFailed,
                        message: format!(
                            "Verification failed for step `{}` (P(true)={noul:.2})",
                            step.id
                        ),
                        confidence: Some(*confidence),
                        top_alternatives: Vec::new(),
                        signals,
                    };
                }
                return BatchRoutingDecision::CommitPrefix {
                    consumed_steps: actions.len(),
                    actions,
                    stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                    signals,
                };
            }
            continue;
        }

        if matches!(
            step.op,
            IntentOp::PressKey | IntentOp::Hotkey | IntentOp::Scroll
        ) {
            match bind_cua_action(step, None, variables, pid, window_id) {
                Ok((tool, args)) => {
                    actions.push(BoundCuaAction {
                        step_index_in_batch: offset,
                        step_id: step.id.clone(),
                        tool,
                        args,
                        resolved_via: ResolvedVia::DirectDeterministic,
                        target: None,
                        confidence: Some(1.0),
                        top_alternatives: Vec::new(),
                    });
                    continue;
                }
                Err(msg) => {
                    if !actions.is_empty() {
                        return BatchRoutingDecision::CommitPrefix {
                            consumed_steps: actions.len(),
                            actions,
                            stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                            signals,
                        };
                    }
                    return BatchRoutingDecision::Halt {
                        step_id: step.id.clone(),
                        reason: HaltReason::DriverRefused,
                        message: msg,
                        confidence: None,
                        top_alternatives: Vec::new(),
                        signals,
                    };
                }
            }
        }

        let resolved_offset = *dedup_question_offset
            .entry((step.op, step.intent.clone()))
            .or_insert(offset);
        let q_key = step_target_question_key(offset);
        let answer = response.answers.get(&q_key).or_else(|| {
            response
                .answers
                .get(&step_target_question_key(resolved_offset))
        });
        let Some(DecisionAnswer::Choice {
            choice,
            probabilities,
            confidence,
        }) = answer
        else {
            return BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: HaltReason::DecisionApiError,
                message: format!("Missing choice answer for `{q_key}`"),
                confidence: None,
                top_alternatives: Vec::new(),
                signals,
            };
        };

        let alts = top_alternatives(probabilities, table, 3);

        match choice.as_str() {
            CTL_DONE => {
                if actions.is_empty() {
                    return BatchRoutingDecision::AlreadySatisfied {
                        step_id: step.id.clone(),
                        confidence: *confidence,
                        signals,
                    };
                }
                return BatchRoutingDecision::CommitPrefix {
                    consumed_steps: actions.len(),
                    actions,
                    stop_reason: PrefixStopReason::StepAlreadyDone { index: offset },
                    signals,
                };
            }
            CTL_NO_MATCH => {
                if !actions.is_empty() {
                    return BatchRoutingDecision::CommitPrefix {
                        consumed_steps: actions.len(),
                        actions,
                        stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                        signals,
                    };
                }
                if vision_used.is_none() {
                    return BatchRoutingDecision::RetryWithVision {
                        step_id: step.id.clone(),
                        confidence: *confidence,
                        top_alternatives: alts,
                        signals,
                        fallback_reason: HaltReason::TargetNotFound,
                        fallback_message: format!(
                            "No listed candidate matched step `{}` (ctl_no_match P={confidence:.2})",
                            step.id
                        ),
                    };
                }
                return BatchRoutingDecision::Halt {
                    step_id: step.id.clone(),
                    reason: HaltReason::TargetNotFound,
                    message: format!(
                        "No listed candidate matched step `{}` (ctl_no_match P={confidence:.2})",
                        step.id
                    ),
                    confidence: Some(*confidence),
                    top_alternatives: alts,
                    signals,
                };
            }
            CTL_WAIT => {
                if actions.is_empty() {
                    return BatchRoutingDecision::WaitLoading { signals };
                }
                return BatchRoutingDecision::CommitPrefix {
                    consumed_steps: actions.len(),
                    actions,
                    stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                    signals,
                };
            }
            CTL_SCROLL_DOWN | CTL_SCROLL_UP => {
                if actions.is_empty() {
                    let dir = if choice == CTL_SCROLL_DOWN {
                        "down"
                    } else {
                        "up"
                    };
                    return BatchRoutingDecision::AutoScroll {
                        direction: dir,
                        step_id: step.id.clone(),
                        confidence: *confidence,
                        signals,
                    };
                }
                return BatchRoutingDecision::CommitPrefix {
                    consumed_steps: actions.len(),
                    actions,
                    stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                    signals,
                };
            }
            CTL_ESCALATE => {
                if !actions.is_empty() {
                    return BatchRoutingDecision::CommitPrefix {
                        consumed_steps: actions.len(),
                        actions,
                        stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                        signals,
                    };
                }
                if vision_used.is_none() {
                    return BatchRoutingDecision::RetryWithVision {
                        step_id: step.id.clone(),
                        confidence: *confidence,
                        top_alternatives: alts,
                        signals,
                        fallback_reason: HaltReason::EscalationRequested,
                        fallback_message: format!(
                            "Decision 2 requested escalation on step `{}` (confidence={confidence:.2})",
                            step.id
                        ),
                    };
                }
                return BatchRoutingDecision::Halt {
                    step_id: step.id.clone(),
                    reason: HaltReason::EscalationRequested,
                    message: format!(
                        "Decision 2 requested escalation on step `{}` (confidence={confidence:.2})",
                        step.id
                    ),
                    confidence: Some(*confidence),
                    top_alternatives: alts,
                    signals,
                };
            }
            _ => {}
        }

        if *confidence < policy.auto_act_confidence {
            if !actions.is_empty() {
                return BatchRoutingDecision::CommitPrefix {
                    consumed_steps: actions.len(),
                    actions,
                    stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                    signals,
                };
            }
            if vision_used.is_none() && *confidence >= policy.lazy_vision_min_confidence {
                return BatchRoutingDecision::RetryWithVision {
                    step_id: step.id.clone(),
                    confidence: *confidence,
                    top_alternatives: alts,
                    signals,
                    fallback_reason: HaltReason::LowConfidenceAfterVision,
                    fallback_message: format!(
                        "Low grounding confidence ({confidence:.2} < {:.2}) on step `{}`",
                        policy.auto_act_confidence, step.id
                    ),
                };
            }
            return BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: HaltReason::LowConfidenceAfterVision,
                message: format!(
                    "Low grounding confidence ({confidence:.2} < {:.2}) on step `{}`",
                    policy.auto_act_confidence, step.id
                ),
                confidence: Some(*confidence),
                top_alternatives: alts,
                signals,
            };
        }

        let Some(candidate) = table.get(choice) else {
            return BatchRoutingDecision::Halt {
                step_id: step.id.clone(),
                reason: HaltReason::TargetNotFound,
                message: format!("Decision 2 selected unknown option key `{choice}`"),
                confidence: Some(*confidence),
                top_alternatives: alts,
                signals,
            };
        };

        // Collision guard: if two *different* intents accidentally resolve to the
        // exact same UI control (e.g. "Fill First Name" and "Fill Last Name" both
        // hitting e003), commit the clean prefix first and re-evaluate.
        // Intentional repeats (identical `(op, intent)` like clicking digit `8`
        // multiple times, or `Click` followed by `Fill`/`Type` to focus then type)
        // are allowed inside the same batch!
        if let Some((prev_op, prev_intent)) = used_tokens.get(&candidate.native_ref) {
            let intentional_repeat = (*prev_op == step.op && *prev_intent == step.intent)
                || (*prev_op == IntentOp::Click
                    && matches!(step.op, IntentOp::Fill | IntentOp::Type));
            if !intentional_repeat && !actions.is_empty() {
                return BatchRoutingDecision::CommitPrefix {
                    consumed_steps: actions.len(),
                    actions,
                    stop_reason: PrefixStopReason::TargetCollision { index: offset },
                    signals,
                };
            }
        }
        used_tokens.insert(candidate.native_ref.clone(), (step.op, step.intent.clone()));

        let (tool, args) = match bind_cua_action(step, Some(candidate), variables, pid, window_id) {
            Ok(bound) => bound,
            Err(msg) => {
                if !actions.is_empty() {
                    return BatchRoutingDecision::CommitPrefix {
                        consumed_steps: actions.len(),
                        actions,
                        stop_reason: PrefixStopReason::NeedsReevaluation { index: offset },
                        signals,
                    };
                }
                return BatchRoutingDecision::Halt {
                    step_id: step.id.clone(),
                    reason: HaltReason::DriverRefused,
                    message: msg,
                    confidence: Some(*confidence),
                    top_alternatives: alts,
                    signals,
                };
            }
        };

        let resolved_via = match (candidate.source, vision_used) {
            (CandidateSource::VisualRegion, _) => ResolvedVia::VisualRegion,
            (CandidateSource::BrowserCdp, _) => ResolvedVia::BrowserCdp,
            (CandidateSource::Ax, Some(_)) => ResolvedVia::LazyVision,
            (CandidateSource::Ax, None) if is_batch => ResolvedVia::AxBatch,
            (CandidateSource::Ax, None) => ResolvedVia::AxSingle,
        };

        let keep_alts = if *confidence < 0.90 { alts } else { Vec::new() };
        actions.push(BoundCuaAction {
            step_index_in_batch: offset,
            step_id: step.id.clone(),
            tool,
            args,
            resolved_via,
            target: Some(TargetSummary {
                token: candidate.native_ref.clone(),
                role: candidate.role.clone(),
                label: candidate.label.clone(),
            }),
            confidence: Some(*confidence),
            top_alternatives: keep_alts,
        });
    }

    BatchRoutingDecision::CommitPrefix {
        consumed_steps: actions.len(),
        actions,
        stop_reason: PrefixStopReason::BatchComplete,
        signals,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::extract_candidates_from_window_state;
    use crate::types::DecisionUsage;

    fn sample_table() -> CandidateTable {
        let state = json!({
            "snapshot_id": "s0001",
            "ui_tree_revision": 10,
            "elements": [
                {"element_token": "s0001:1", "role": "AXTextField", "label": "First Name", "enabled": true},
                {"element_token": "s0001:2", "role": "AXTextField", "label": "Last Name", "enabled": true},
                {"element_token": "s0001:3", "role": "AXButton", "label": "Save", "enabled": true}
            ]
        });
        extract_candidates_from_window_state(&state, None, 244)
    }

    fn base_answers() -> BTreeMap<String, DecisionAnswer> {
        let mut answers = BTreeMap::new();
        answers.insert(
            Q_IS_LOADING.into(),
            DecisionAnswer::Noul {
                noul: 0.02,
                confidence: 0.98,
            },
        );
        answers.insert(
            Q_HAS_BLOCKER.into(),
            DecisionAnswer::Noul {
                noul: 0.01,
                confidence: 0.99,
            },
        );
        answers.insert(
            Q_SAFETY.into(),
            DecisionAnswer::Score {
                score: 0.4,
                legend: BTreeMap::new(),
                probabilities: BTreeMap::from([("0".into(), 0.6), ("1".into(), 0.4)]),
                confidence: 0.85,
            },
        );
        answers
    }

    #[test]
    fn prefix_commits_clean_steps_before_low_confidence_step() {
        let table = sample_table();
        let s1 = IntentStep {
            id: "s1".into(),
            intent: "Fill First Name".into(),
            op: IntentOp::Fill,
            value: Some("Maya".into()),
            keys: None,
            same_view_group: Some("card".into()),
            expect_transition: false,
            verify: None,
            verify_settle_ms: None,
        };
        let s2 = IntentStep {
            id: "s2".into(),
            intent: "Click Save".into(),
            op: IntentOp::Click,
            value: None,
            keys: None,
            same_view_group: Some("card".into()),
            expect_transition: true,
            verify: None,
            verify_settle_ms: None,
        };

        let mut answers = base_answers();
        answers.insert(
            "step_0_target".into(),
            DecisionAnswer::Choice {
                choice: "e000".into(),
                probabilities: BTreeMap::from([("e000".into(), 0.97), ("e001".into(), 0.03)]),
                confidence: 0.97,
            },
        );
        answers.insert(
            "step_1_target".into(),
            DecisionAnswer::Choice {
                choice: "e002".into(),
                probabilities: BTreeMap::from([("e002".into(), 0.62), ("e001".into(), 0.38)]),
                confidence: 0.62,
            },
        );

        let resp = DecisionResponse {
            answers,
            usage: DecisionUsage::default(),
        };
        let decision = evaluate_batch_decision(
            &resp,
            &table,
            &[&s1, &s2],
            &BTreeMap::new(),
            &IntentPolicy::default(),
            None,
            Some(42),
            Some(9),
        );

        match decision {
            BatchRoutingDecision::CommitPrefix {
                actions,
                consumed_steps,
                stop_reason,
                ..
            } => {
                assert_eq!(consumed_steps, 1);
                assert_eq!(actions[0].tool, "set_value");
                assert_eq!(actions[0].args["value"], "Maya");
                assert!(matches!(
                    stop_reason,
                    PrefixStopReason::NeedsReevaluation { index: 1 }
                ));
            }
            other => panic!("expected CommitPrefix, got {other:?}"),
        }
    }

    #[test]
    fn ctl_no_match_halts_with_target_not_found_after_vision() {
        let table = sample_table();
        let s1 = IntentStep {
            id: "s1".into(),
            intent: "Click Nonexistent Export".into(),
            op: IntentOp::Click,
            value: None,
            keys: None,
            same_view_group: None,
            expect_transition: false,
            verify: None,
            verify_settle_ms: None,
        };
        let mut answers = base_answers();
        answers.insert(
            "step_0_target".into(),
            DecisionAnswer::Choice {
                choice: CTL_NO_MATCH.into(),
                probabilities: BTreeMap::from([(CTL_NO_MATCH.into(), 0.91)]),
                confidence: 0.91,
            },
        );
        let resp = DecisionResponse {
            answers,
            usage: DecisionUsage::default(),
        };
        let decision = evaluate_batch_decision(
            &resp,
            &table,
            &[&s1],
            &BTreeMap::new(),
            &IntentPolicy::default(),
            Some(MediaResolution::Low),
            Some(42),
            Some(9),
        );
        assert!(matches!(
            decision,
            BatchRoutingDecision::Halt {
                reason: HaltReason::TargetNotFound,
                ..
            }
        ));
    }
}
