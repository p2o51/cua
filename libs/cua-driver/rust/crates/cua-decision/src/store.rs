// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc. & contributors

//! Session-isolated, crash-safe storage for resumable checkpoints, single-action
//! host-signed safety approval tokens, atomic in-flight `client_run_id` leases,
//! persistent per-action WAL journals, active cancellation flags, and paginated
//! run traces.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::router::BoundCuaAction;
use crate::types::{
    CheckpointSummary, DecisionUsage, DispatchState, HaltReason, HandoffContext, IntentPlanRequest,
    IntentRunResult, ProgressEvent, RunStatus, RunTelemetry, StepLedgerEntry, StepStatus,
};
use crate::{DECISION_JOURNAL_DIR_ENV, DECISION_USAGE_LOG_ENV};

const MAX_CHECKPOINTS: usize = 32;
const MAX_TRACES: usize = 64;
pub const CHECKPOINT_TTL_MS: u64 = 60_000;
const TRACE_TTL: Duration = Duration::from_secs(10 * 60);
const JOURNAL_TTL_SECS: u64 = 10 * 60;

/// Compute a deterministic SHA-256 hex digest binding a safety-gated action so
/// the host approval token proves what exact step & parameters the user approved.
pub fn compute_approval_digest(
    checkpoint_id: &str,
    step_id: &str,
    proposed_action_json: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"cua-decision-approval-v2\0");
    hasher.update(checkpoint_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(step_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(proposed_action_json.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Compute a canonical SHA-256 digest of a plan's target, steps, and variable
/// key names (NEVER hashing raw secret variable values) so reusing the same
/// `client_run_id` with a different plan is rejected as `idempotency_conflict`.
pub fn compute_plan_digest(plan: &IntentPlanRequest) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"cua-decision-plan-v1\0");
    if let Ok(target_json) = serde_json::to_string(&plan.target) {
        hasher.update(target_json.as_bytes());
    }
    hasher.update(b"\0");
    if let Ok(steps_json) = serde_json::to_string(&plan.steps) {
        hasher.update(steps_json.as_bytes());
    }
    hasher.update(b"\0");
    for key in plan.variables.keys() {
        hasher.update(key.as_bytes());
        hasher.update(b"\0");
    }
    format!("{:x}", hasher.finalize())
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn journal_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var(DECISION_JOURNAL_DIR_ENV) {
        let trimmed = custom.trim();
        if trimmed.eq_ignore_ascii_case("none") || trimmed == "0" {
            return None;
        }
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)?;
    Some(home.join(".cua-driver").join("decision-runs"))
}

/// Strip `cua-driver-core`'s per-process `__cua_runtime_<uuid>:` namespace
/// prefix so WAL lookup matches the caller's durable logical session across
/// daemon restarts.
fn strip_runtime_namespace(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("__cua_runtime_") {
        if let Some((_, after)) = rest.split_once(':') {
            return after;
        }
    }
    s
}

/// Extract the durable logical session scope from `session_owner` so WAL
/// crash recovery survives daemon restarts (where a reconnecting MCP transport
/// receives a brand-new `_transport_session_id` and per-daemon runtime prefix),
/// while live concurrent clients on the same daemon remain strictly isolated by
/// `daemon_instance_id` + `session_owner`.
fn durable_session_scope(session_owner: &str) -> String {
    if session_owner.starts_with("transport::") {
        return "__default__".to_owned();
    }
    if let Some((_, logical)) = session_owner.rsplit_once("::") {
        let clean = strip_runtime_namespace(logical);
        if !clean.is_empty() {
            return format!("session::{clean}");
        }
    }
    let clean = strip_runtime_namespace(session_owner);
    if clean.starts_with("mcp-") || clean.starts_with("direct-") || clean.starts_with("implicit-") {
        return "__default__".to_owned();
    }
    format!("session::{clean}")
}

fn journal_file_path(session_owner: &str, client_run_id: &str) -> Option<PathBuf> {
    let dir = journal_dir()?;
    let scope = durable_session_scope(session_owner);
    let mut hasher = Sha256::new();
    hasher.update(b"cua-journal-key-v2\0");
    hasher.update(scope.as_bytes());
    hasher.update(b"\0");
    hasher.update(client_run_id.as_bytes());
    let key = format!("{:x}", hasher.finalize());
    Some(dir.join(format!("{key}.json")))
}

/// On-disk per-run write-ahead journal for crash recovery across daemon restarts.
/// NEVER stores `plan.variables` literals or screenshots.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedRunJournal {
    #[serde(default)]
    pub daemon_instance_id: String,
    pub session_owner: String,
    pub run_id: String,
    pub client_run_id: String,
    pub plan_digest: String,
    pub in_flight: bool,
    pub updated_at_secs: u64,
    pub ledger: Vec<StepLedgerEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_result: Option<IntentRunResult>,
}

fn write_journal_atomic(journal: &PersistedRunJournal) {
    let Some(path) = journal_file_path(&journal.session_owner, &journal.client_run_id) else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let Ok(bytes) = serde_json::to_vec(journal) else {
        return;
    };
    let tmp = path.with_extension(format!("tmp.{}", uuid::Uuid::new_v4().simple()));
    if fs::write(&tmp, &bytes).is_ok() {
        let _ = fs::rename(&tmp, &path);
    }
}

fn read_journal(session_owner: &str, client_run_id: &str) -> Option<PersistedRunJournal> {
    let path = journal_file_path(session_owner, client_run_id)?;
    let bytes = fs::read(&path).ok()?;
    let journal: PersistedRunJournal = serde_json::from_slice(&bytes).ok()?;
    if durable_session_scope(&journal.session_owner) != durable_session_scope(session_owner)
        || journal.client_run_id != client_run_id
    {
        return None;
    }
    if unix_now_secs().saturating_sub(journal.updated_at_secs) > JOURNAL_TTL_SECS {
        let _ = fs::remove_file(&path);
        return None;
    }
    Some(journal)
}

fn prune_stale_journals() {
    let Some(dir) = journal_dir() else {
        return;
    };
    let Ok(entries) = fs::read_dir(&dir) else {
        return;
    };
    let now = unix_now_secs();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(meta) = entry.metadata() {
            if let Ok(modified) = meta.modified() {
                if let Ok(age) = SystemTime::now().duration_since(modified) {
                    if age.as_secs() > JOURNAL_TTL_SECS {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                }
            }
        }
        if let Ok(bytes) = fs::read(&path) {
            if let Ok(j) = serde_json::from_slice::<PersistedRunJournal>(&bytes) {
                if now.saturating_sub(j.updated_at_secs) > JOURNAL_TTL_SECS {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct StoredCheckpoint {
    pub checkpoint_id: String,
    pub run_id: String,
    /// Trusted session identity that owns this checkpoint (prevents cross-agent
    /// resumption or inspection — Codex P0-5).
    pub session_owner: String,
    pub plan_digest: String,
    pub plan: IntentPlanRequest,
    pub resume_from_index: usize,
    pub requires_host_approval: bool,
    pub approval_digest: Option<String>,
    /// Exact single resolved action that triggered the safety gate. Approval
    /// executes ONLY this one bound action and never loosens safety on later
    /// steps (Codex P0-1).
    pub approved_action: Option<BoundCuaAction>,
    pub bound_pid: Option<i64>,
    pub bound_window_id: Option<u64>,
    pub bound_snapshot_id: Option<String>,
    pub bound_ui_tree_revision: Option<u64>,
    pub completed_ledger: Vec<StepLedgerEntry>,
    pub telemetry: RunTelemetry,
    pub created_at: Instant,
    pub ttl: Duration,
}

impl StoredCheckpoint {
    pub fn is_expired(&self) -> bool {
        self.created_at.elapsed() >= self.ttl
    }

    pub fn summary(&self) -> CheckpointSummary {
        let resume_from_step_id = self
            .plan
            .steps
            .get(self.resume_from_index)
            .map(|s| s.id.clone())
            .unwrap_or_default();
        let remaining = self
            .ttl
            .saturating_sub(self.created_at.elapsed())
            .as_millis() as u64;
        CheckpointSummary {
            checkpoint_id: self.checkpoint_id.clone(),
            resume_from_step_id,
            resume_from_index: self.resume_from_index,
            requires_host_approval: self.requires_host_approval,
            bound_pid: self.bound_pid,
            bound_window_id: self.bound_window_id,
            bound_snapshot_id: self.bound_snapshot_id.clone(),
            bound_ui_tree_revision: self.bound_ui_tree_revision,
            expires_in_ms: remaining,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentRunTrace {
    pub run_id: String,
    #[serde(default)]
    pub session_owner: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_digest: Option<String>,
    pub result: IntentRunResult,
    pub events: Vec<ProgressEvent>,
    #[serde(skip)]
    pub stored_at: Option<Instant>,
}

/// Outcome of atomically attempting to claim a `(session_owner, client_run_id)` run.
#[derive(Debug, Clone)]
pub enum BeginRunOutcome {
    /// Claim acquired; caller owns execution and must call `finish_run` when done.
    Started,
    /// Another concurrent call with the exact same `(session, client_run_id, plan_digest)`
    /// is currently executing; caller must NOT execute a duplicate copy.
    InProgress { run_id: String },
    /// Same `(session, client_run_id)` was already used with a DIFFERENT plan!
    IdempotencyConflict {
        existing_run_id: String,
        existing_plan_digest: String,
    },
    /// Completed, cancelled, or paused run already recorded; safe to replay.
    Replay(IntentRunResult),
    /// Daemon previously crashed mid-flight after dispatching action(s); caller
    /// must re-observe before retrying instead of blindly re-submitting.
    CrashRecoveryRequired(IntentRunResult),
}

#[derive(Debug, Clone)]
struct InFlightRun {
    run_id: String,
    plan_digest: String,
    started_at: Instant,
}

#[derive(Default)]
struct InnerStore {
    checkpoints: HashMap<String, StoredCheckpoint>,
    checkpoint_order: VecDeque<String>,
    traces: VecDeque<IntentRunTrace>,
    /// Keyed by `(session_owner, client_run_id)`.
    in_flight: HashMap<(String, String), InFlightRun>,
    /// Active MCP cancellation flags keyed by `(session_owner, request_id)`.
    cancellations: HashMap<(String, String), Arc<AtomicBool>>,
}

/// Process-local + WAL-backed bounded runtime store for `run_intent_plan`,
/// `resume_intent_plan`, and `get_intent_trace`.
pub struct DecisionRuntimeStore {
    inner: Mutex<InnerStore>,
    /// Unique identifier for this daemon process instance (distinguishes a
    /// live concurrent peer session from a crashed prior daemon process).
    daemon_instance_id: String,
    /// Process-private random secret used by the trusted host to mint & verify
    /// one-time safety approval tokens (never exposed to the LLM).
    host_approval_secret: [u8; 32],
}

impl Default for DecisionRuntimeStore {
    fn default() -> Self {
        let seed_a = uuid::Uuid::new_v4();
        let seed_b = uuid::Uuid::new_v4();
        let mut secret = [0u8; 32];
        secret[..16].copy_from_slice(seed_a.as_bytes());
        secret[16..].copy_from_slice(seed_b.as_bytes());
        Self {
            inner: Mutex::new(InnerStore::default()),
            daemon_instance_id: uuid::Uuid::new_v4().simple().to_string(),
            host_approval_secret: secret,
        }
    }
}

impl DecisionRuntimeStore {
    pub fn global() -> &'static Self {
        static STORE: OnceLock<DecisionRuntimeStore> = OnceLock::new();
        STORE.get_or_init(DecisionRuntimeStore::default)
    }

    /// Mint a one-time host approval token bound to `(checkpoint_id, approval_digest)`.
    /// Only trusted host UI / CLI code (`cua-driver approve-checkpoint`) calls this
    /// after explicit user consent.
    pub fn mint_host_approval_token(&self, checkpoint_id: &str, approval_digest: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.host_approval_secret);
        hasher.update(b":approve-v2:");
        hasher.update(checkpoint_id.as_bytes());
        hasher.update(b":");
        hasher.update(approval_digest.as_bytes());
        format!("appr_{:x}", hasher.finalize())
    }

    /// Verify a host-minted approval token against `(checkpoint_id, approval_digest)`.
    pub fn verify_host_approval_token(
        &self,
        checkpoint_id: &str,
        approval_digest: &str,
        token: &str,
    ) -> bool {
        let expected = self.mint_host_approval_token(checkpoint_id, approval_digest);
        if expected.len() != token.len() {
            return false;
        }
        expected
            .bytes()
            .zip(token.bytes())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0
    }

    /// Trusted local daemon control-socket entry point for `cua-driver approve-checkpoint`.
    /// Validates the checkpoint exists, requires host approval, is unexpired, and matches
    /// the exact `approval_digest` reviewed by the operator, then mints a one-time token.
    pub fn approve_checkpoint_by_digest(
        &self,
        checkpoint_id: &str,
        approval_digest: &str,
    ) -> Result<serde_json::Value, String> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.checkpoints.retain(|_, v| !v.is_expired());
        let Some(cp) = guard.checkpoints.get(checkpoint_id) else {
            return Err(format!("checkpoint `{checkpoint_id}` not found or expired"));
        };
        if !cp.requires_host_approval {
            return Err(format!(
                "checkpoint `{checkpoint_id}` does not require host safety approval"
            ));
        }
        let expected_digest = cp.approval_digest.as_deref().unwrap_or("");
        if expected_digest.is_empty() || expected_digest != approval_digest {
            return Err("approval_digest does not match pending checkpoint".into());
        }
        let token = self.mint_host_approval_token(checkpoint_id, expected_digest);
        let step_id = cp
            .plan
            .steps
            .get(cp.resume_from_index)
            .map(|s| s.id.clone())
            .unwrap_or_default();
        Ok(serde_json::json!({
            "checkpoint_id": checkpoint_id,
            "run_id": cp.run_id,
            "step_id": step_id,
            "approval_digest": expected_digest,
            "approval_token": token,
            "expires_in_ms": cp.ttl.saturating_sub(cp.created_at.elapsed()).as_millis() as u64,
        }))
    }

    /// Atomically claim a `(session_owner, client_run_id)` run BEFORE executing any action
    /// (prevents concurrent double-execution, detects plan-digest conflicts, replays
    /// finished runs, and detects mid-flight daemon crashes via the WAL journal — Codex P0-4).
    pub fn try_begin_run(
        &self,
        session_owner: &str,
        client_run_id: &str,
        run_id: &str,
        plan_digest: &str,
    ) -> BeginRunOutcome {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .traces
            .retain(|t| t.stored_at.is_none_or(|ts| ts.elapsed() < TRACE_TTL));
        guard
            .in_flight
            .retain(|_, v| v.started_at.elapsed() < TRACE_TTL);

        let key = (session_owner.to_owned(), client_run_id.to_owned());

        // 1. Check in-flight concurrent calls in this process.
        if let Some(active) = guard.in_flight.get(&key) {
            if active.plan_digest != plan_digest {
                return BeginRunOutcome::IdempotencyConflict {
                    existing_run_id: active.run_id.clone(),
                    existing_plan_digest: active.plan_digest.clone(),
                };
            }
            return BeginRunOutcome::InProgress {
                run_id: active.run_id.clone(),
            };
        }

        // 2. Check finished traces in memory (scoped strictly to `session_owner`).
        if let Some(existing) = guard.traces.iter().rev().find(|t| {
            t.session_owner == session_owner && t.client_run_id.as_deref() == Some(client_run_id)
        }) {
            if let Some(existing_digest) = &existing.plan_digest {
                if existing_digest != plan_digest {
                    return BeginRunOutcome::IdempotencyConflict {
                        existing_run_id: existing.run_id.clone(),
                        existing_plan_digest: existing_digest.clone(),
                    };
                }
            }
            return BeginRunOutcome::Replay(existing.result.clone());
        }

        // 3. Check on-disk WAL journal (survives daemon crash / restart!).
        // If the journal belongs to a DIFFERENT live session on THIS same daemon
        // instance, ignore it to guarantee strict live cross-agent isolation (C10).
        // If it was written by a PRIOR daemon instance (crash/restart) or the
        // same session owner, enforce crash recovery / durable replay (C9).
        if let Some(journal) = read_journal(session_owner, client_run_id) {
            let same_live_daemon_other_client = journal.daemon_instance_id
                == self.daemon_instance_id
                && journal.session_owner != session_owner;
            if !same_live_daemon_other_client {
                if journal.plan_digest != plan_digest {
                    return BeginRunOutcome::IdempotencyConflict {
                        existing_run_id: journal.run_id,
                        existing_plan_digest: journal.plan_digest,
                    };
                }
                if !journal.in_flight {
                    if let Some(res) = journal.final_result {
                        return BeginRunOutcome::Replay(res);
                    }
                }
                // Daemon restarted while `in_flight == true` -> DO NOT blindly re-submit!
                let mut recovered_ledger = journal.ledger;
                for entry in &mut recovered_ledger {
                    if entry.dispatch == DispatchState::Dispatched
                        && entry.status == StepStatus::EffectUnknown
                    {
                        entry.retry_hint = Some("reobserve_first".into());
                        if entry.detail.is_none() {
                            entry.detail = Some(
                                "Daemon terminated after dispatching this step; re-observe UI before retrying."
                                    .into(),
                            );
                        }
                    }
                }
                let recovered = IntentRunResult {
                    run_id: journal.run_id,
                    client_run_id: Some(client_run_id.to_owned()),
                    status: RunStatus::Failed,
                    halt_reason: Some(HaltReason::CrashRecoveryRequired),
                    input_request: None,
                    checkpoint: None,
                    step_ledger: recovered_ledger,
                    decision_signals: None,
                    handoff_context: HandoffContext::default(),
                    telemetry: RunTelemetry::default(),
                };
                return BeginRunOutcome::CrashRecoveryRequired(recovered);
            }
        }

        // 4. Acquire in-flight lease and write initial WAL journal.
        guard.in_flight.insert(
            key,
            InFlightRun {
                run_id: run_id.to_owned(),
                plan_digest: plan_digest.to_owned(),
                started_at: Instant::now(),
            },
        );
        drop(guard);

        prune_stale_journals();
        write_journal_atomic(&PersistedRunJournal {
            daemon_instance_id: self.daemon_instance_id.clone(),
            session_owner: session_owner.to_owned(),
            run_id: run_id.to_owned(),
            client_run_id: client_run_id.to_owned(),
            plan_digest: plan_digest.to_owned(),
            in_flight: true,
            updated_at_secs: unix_now_secs(),
            ledger: Vec::new(),
            final_result: None,
        });

        BeginRunOutcome::Started
    }

    /// Persist a pre-dispatch WAL entry (`Dispatched` / `EffectUnknown`) right
    /// before executing actions so a daemon crash leaves unambiguous evidence.
    pub fn record_journal_progress(
        &self,
        session_owner: &str,
        client_run_id: Option<&str>,
        run_id: &str,
        plan_digest: &str,
        ledger: &[StepLedgerEntry],
    ) {
        let Some(cid) = client_run_id else {
            return;
        };
        write_journal_atomic(&PersistedRunJournal {
            daemon_instance_id: self.daemon_instance_id.clone(),
            session_owner: session_owner.to_owned(),
            run_id: run_id.to_owned(),
            client_run_id: cid.to_owned(),
            plan_digest: plan_digest.to_owned(),
            in_flight: true,
            updated_at_secs: unix_now_secs(),
            ledger: ledger.to_vec(),
            final_result: None,
        });
    }

    /// Release any in-flight lease, store the trace in memory, and seal the WAL journal.
    pub fn finish_run(&self, mut trace: IntentRunTrace) {
        trace.stored_at = Some(Instant::now());
        let journal = trace.client_run_id.as_ref().map(|cid| PersistedRunJournal {
            daemon_instance_id: self.daemon_instance_id.clone(),
            session_owner: trace.session_owner.clone(),
            run_id: trace.run_id.clone(),
            client_run_id: cid.clone(),
            plan_digest: trace.plan_digest.clone().unwrap_or_default(),
            in_flight: false,
            updated_at_secs: unix_now_secs(),
            ledger: trace.result.step_ledger.clone(),
            final_result: Some(trace.result.clone()),
        });

        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cid) = &trace.client_run_id {
                guard
                    .in_flight
                    .remove(&(trace.session_owner.clone(), cid.clone()));
            }
            guard
                .traces
                .retain(|t| t.stored_at.is_none_or(|ts| ts.elapsed() < TRACE_TTL));
            if let Some(existing) = guard
                .traces
                .iter_mut()
                .find(|t| t.session_owner == trace.session_owner && t.run_id == trace.run_id)
            {
                *existing = trace;
            } else {
                guard.traces.push_back(trace);
                while guard.traces.len() > MAX_TRACES {
                    guard.traces.pop_front();
                }
            }
        }

        if let Some(j) = journal {
            write_journal_atomic(&j);
        }
    }

    /// Release an in-flight lease without saving a final result (e.g. validation error
    /// before any side effects occurred).
    pub fn abort_in_flight_before_effects(&self, session_owner: &str, client_run_id: Option<&str>) {
        let Some(cid) = client_run_id else {
            return;
        };
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .in_flight
                .remove(&(session_owner.to_owned(), cid.to_owned()));
        }
        if let Some(path) = journal_file_path(session_owner, cid) {
            let _ = fs::remove_file(path);
        }
    }

    pub fn save_checkpoint(&self, cp: StoredCheckpoint) -> CheckpointSummary {
        let summary = cp.summary();
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.checkpoints.retain(|_, v| !v.is_expired());
        let id = cp.checkpoint_id.clone();
        guard.checkpoints.insert(id.clone(), cp);
        guard.checkpoint_order.push_back(id);
        while guard.checkpoints.len() > MAX_CHECKPOINTS {
            if let Some(oldest) = guard.checkpoint_order.pop_front() {
                guard.checkpoints.remove(&oldest);
            } else {
                break;
            }
        }
        summary
    }

    pub fn take_checkpoint(
        &self,
        session_owner: &str,
        checkpoint_id: &str,
    ) -> Result<StoredCheckpoint, String> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.checkpoints.retain(|_, v| !v.is_expired());
        match guard.checkpoints.get(checkpoint_id) {
            Some(cp) if cp.session_owner != session_owner => Err(format!(
                "checkpoint `{checkpoint_id}` not found in this session"
            )),
            Some(_) => guard
                .checkpoints
                .remove(checkpoint_id)
                .ok_or_else(|| format!("checkpoint `{checkpoint_id}` not found or expired")),
            None => Err(format!("checkpoint `{checkpoint_id}` not found or expired")),
        }
    }

    pub fn peek_checkpoint(
        &self,
        session_owner: &str,
        checkpoint_id: &str,
    ) -> Option<StoredCheckpoint> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.checkpoints.retain(|_, v| !v.is_expired());
        guard
            .checkpoints
            .get(checkpoint_id)
            .filter(|cp| cp.session_owner == session_owner)
            .cloned()
    }

    pub fn save_trace(&self, trace: IntentRunTrace) {
        self.finish_run(trace);
    }

    /// Look up a trace strictly within `session_owner` (Codex P0-5).
    /// Also checks on-disk journal when searching by `client_run_id` after restart.
    pub fn get_trace(&self, session_owner: &str, run_or_client_id: &str) -> Option<IntentRunTrace> {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .traces
                .retain(|t| t.stored_at.is_none_or(|ts| ts.elapsed() < TRACE_TTL));
            if let Some(found) = guard.traces.iter().rev().find(|t| {
                t.session_owner == session_owner
                    && (t.run_id == run_or_client_id
                        || t.client_run_id.as_deref() == Some(run_or_client_id))
            }) {
                return Some(found.clone());
            }
        }
        // Fallback to persisted journal (e.g. after daemon restart!).
        let journal = read_journal(session_owner, run_or_client_id)?;
        let result = journal.final_result.unwrap_or_else(|| IntentRunResult {
            run_id: journal.run_id.clone(),
            client_run_id: Some(journal.client_run_id.clone()),
            status: if journal.in_flight {
                RunStatus::Failed
            } else {
                RunStatus::Completed
            },
            halt_reason: if journal.in_flight {
                Some(HaltReason::CrashRecoveryRequired)
            } else {
                None
            },
            input_request: None,
            checkpoint: None,
            step_ledger: journal.ledger,
            decision_signals: None,
            handoff_context: HandoffContext::default(),
            telemetry: RunTelemetry::default(),
        });
        Some(IntentRunTrace {
            run_id: journal.run_id,
            session_owner: journal.session_owner,
            client_run_id: Some(journal.client_run_id),
            plan_digest: Some(journal.plan_digest),
            result,
            events: Vec::new(),
            stored_at: None,
        })
    }

    /// Return the most recent trace strictly for `session_owner` (never leaks
    /// another session's trace — Codex P0-5).
    pub fn latest_trace(&self, session_owner: &str) -> Option<IntentRunTrace> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .traces
            .retain(|t| t.stored_at.is_none_or(|ts| ts.elapsed() < TRACE_TTL));
        guard
            .traces
            .iter()
            .rev()
            .find(|t| t.session_owner == session_owner)
            .cloned()
    }

    // ── Active MCP Cancellation Flags (C12) ──────────────────────────────────

    pub fn register_cancellation(&self, session_owner: &str, request_id: &str) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.cancellations.insert(
            (session_owner.to_owned(), request_id.to_owned()),
            Arc::clone(&flag),
        );
        flag
    }

    pub fn trigger_cancellation(&self, session_owner: &str, request_id: &str) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(flag) = guard
            .cancellations
            .get(&(session_owner.to_owned(), request_id.to_owned()))
        {
            flag.store(true, Ordering::SeqCst);
            return true;
        }
        // Fallback: if request_id matches across the same transport prefix, check exact request_id
        for ((sess, req), flag) in &guard.cancellations {
            if req == request_id && (session_owner.is_empty() || sess == session_owner) {
                flag.store(true, Ordering::SeqCst);
                return true;
            }
        }
        false
    }

    pub fn unregister_cancellation(&self, session_owner: &str, request_id: &str) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .cancellations
            .remove(&(session_owner.to_owned(), request_id.to_owned()));
    }
}

// ── Persistent Local Decision 2 Usage Ledger ─────────────────────────────────

/// Metadata-only usage record appended to `~/.cua-driver/decision_usage.jsonl`
/// after every successful Gemini Decisions API call. NEVER stores prompts,
/// element labels, variable values, or screenshots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageLogEntry {
    pub ts: u64,
    pub tool: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub latency_ms: u64,
}

/// Resolve the path of the local append-only Decision 2 usage ledger.
///
/// Honors `CUA_DRIVER_DECISION_USAGE_LOG` (`none` or `0` disables logging).
/// Defaults to `~/.cua-driver/decision_usage.jsonl` in production; returns
/// `None` under `#[cfg(test)]` unless explicitly overridden so unit tests never
/// pollute the operator's real ledger.
pub fn usage_log_path() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var(DECISION_USAGE_LOG_ENV) {
        let trimmed = custom.trim();
        if trimmed.eq_ignore_ascii_case("none") || trimmed == "0" {
            return None;
        }
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if cfg!(test) {
        return None;
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)?;
    Some(home.join(".cua-driver").join("decision_usage.jsonl"))
}

fn append_usage_log_to(path: &Path, entry: &UsageLogEntry) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let Ok(line) = serde_json::to_string(entry) else {
        return;
    };
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{line}");
    }
}

/// Best-effort append of a single metadata-only Decision 2 usage record.
pub fn append_usage_log(entry: &UsageLogEntry) {
    let Some(path) = usage_log_path() else {
        return;
    };
    append_usage_log_to(&path, entry);
}

/// Convenience helper to record usage directly from a `DecisionUsage` payload.
pub fn record_decision_usage(
    tool: &str,
    model: &str,
    app: Option<&str>,
    usage: &DecisionUsage,
    latency_ms: u64,
) {
    let app_clean = app
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let entry = UsageLogEntry {
        ts: unix_now_secs(),
        tool: tool.to_owned(),
        model: model.to_owned(),
        app: app_clean,
        input_tokens: usage.total_input_tokens,
        output_tokens: usage.total_output_tokens,
        cost_usd: usage.estimated_cost_usd(),
        latency_ms,
    };
    append_usage_log(&entry);
}

fn utc_date_from_unix_secs(ts: u64) -> String {
    let z = (ts / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

#[derive(Debug, Default, Serialize)]
struct UsageBucket {
    calls: u64,
    input_tokens: u64,
    output_tokens: u64,
    cost_usd: f64,
}

impl UsageBucket {
    fn add(&mut self, entry: &UsageLogEntry) {
        self.calls += 1;
        self.input_tokens += entry.input_tokens;
        self.output_tokens += entry.output_tokens;
        self.cost_usd += entry.cost_usd;
    }
}

fn summarize_usage_log_at(path: Option<&Path>, days: Option<u64>, now_secs: u64) -> serde_json::Value {
    let exists = path.is_some_and(|p| p.exists());
    let cutoff = days
        .filter(|&d| d > 0)
        .map(|d| now_secs.saturating_sub(d.saturating_mul(86_400)));

    let mut calls: u64 = 0;
    let mut input_tokens: u64 = 0;
    let mut output_tokens: u64 = 0;
    let mut cost_usd: f64 = 0.0;
    let mut total_latency_ms: u64 = 0;
    let mut by_day: BTreeMap<String, UsageBucket> = BTreeMap::new();
    let mut by_app: BTreeMap<String, UsageBucket> = BTreeMap::new();
    let mut by_tool: BTreeMap<String, UsageBucket> = BTreeMap::new();

    if let Some(p) = path {
        if let Ok(content) = fs::read_to_string(p) {
            for line in content.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(entry) = serde_json::from_str::<UsageLogEntry>(trimmed) else {
                    continue;
                };
                if let Some(min_ts) = cutoff {
                    if entry.ts < min_ts {
                        continue;
                    }
                }
                calls += 1;
                input_tokens += entry.input_tokens;
                output_tokens += entry.output_tokens;
                cost_usd += entry.cost_usd;
                total_latency_ms += entry.latency_ms;

                by_day
                    .entry(utc_date_from_unix_secs(entry.ts))
                    .or_default()
                    .add(&entry);
                let app_key = entry
                    .app
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("(unknown)")
                    .to_owned();
                by_app.entry(app_key).or_default().add(&entry);
                by_tool.entry(entry.tool.clone()).or_default().add(&entry);
            }
        }
    }

    let avg_latency_ms = if calls > 0 {
        total_latency_ms / calls
    } else {
        0
    };
    const USD_TO_CNY_ESTIMATE: f64 = 7.25;

    serde_json::json!({
        "log_path": path.map(|p| p.display().to_string()),
        "exists": exists,
        "days_filter": days,
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": (cost_usd * 1_000_000.0).round() / 1_000_000.0,
        "estimated_cost_cny": ((cost_usd * USD_TO_CNY_ESTIMATE) * 10_000.0).round() / 10_000.0,
        "avg_latency_ms": avg_latency_ms,
        "by_day": by_day,
        "by_app": by_app,
        "by_tool": by_tool,
    })
}

/// Summarize the operator's local Decision 2 usage ledger (`~/.cua-driver/decision_usage.jsonl`).
/// Pass `days = Some(N)` to include only the last `N` days (`None` = all-time).
pub fn summarize_usage_log(days: Option<u64>) -> serde_json::Value {
    let path = usage_log_path();
    summarize_usage_log_at(path.as_deref(), days, unix_now_secs())
}

#[cfg(test)]
mod usage_log_tests {
    use super::*;

    #[test]
    fn utc_date_conversion_matches_known_epochs() {
        assert_eq!(utc_date_from_unix_secs(0), "1970-01-01");
        // 2026-12-18 00:00:00 UTC = 1797552000
        assert_eq!(utc_date_from_unix_secs(1_797_552_000), "2026-12-18");
    }

    #[test]
    fn usage_ledger_appends_aggregates_and_filters_by_days() {
        let dir = std::env::temp_dir().join(format!(
            "cua_decision_usage_test_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let path = dir.join("decision_usage.jsonl");
        let now = 1_797_552_000u64; // 2026-12-18 00:00:00 UTC

        // Entry from 10 days ago (should be excluded by --days 7)
        append_usage_log_to(
            &path,
            &UsageLogEntry {
                ts: now - 10 * 86_400,
                tool: "decide_window".into(),
                model: "gemini-decision-2".into(),
                app: Some("Safari".into()),
                input_tokens: 1_000,
                output_tokens: 0,
                cost_usd: 0.0001,
                latency_ms: 210,
            },
        );
        // Two recent entries
        append_usage_log_to(
            &path,
            &UsageLogEntry {
                ts: now - 3_600,
                tool: "run_intent_plan".into(),
                model: "gemini-decision-2".into(),
                app: Some("Spotify".into()),
                input_tokens: 4_000,
                output_tokens: 0,
                cost_usd: 0.0004,
                latency_ms: 420,
            },
        );
        append_usage_log_to(
            &path,
            &UsageLogEntry {
                ts: now - 60,
                tool: "run_intent_plan:verify".into(),
                model: "gemini-decision-2".into(),
                app: Some("Spotify".into()),
                input_tokens: 2_000,
                output_tokens: 0,
                cost_usd: 0.0002,
                latency_ms: 300,
            },
        );

        let all = summarize_usage_log_at(Some(&path), None, now);
        assert_eq!(all["calls"], 3);
        assert_eq!(all["input_tokens"], 7_000);
        assert_eq!(all["by_app"]["Spotify"]["calls"], 2);
        assert_eq!(all["by_app"]["Safari"]["calls"], 1);
        assert_eq!(all["avg_latency_ms"], 310);

        let last7 = summarize_usage_log_at(Some(&path), Some(7), now);
        assert_eq!(last7["calls"], 2);
        assert_eq!(last7["input_tokens"], 6_000);
        assert!(last7["by_app"].get("Safari").is_none());
        assert_eq!(last7["by_app"]["Spotify"]["input_tokens"], 6_000);

        let _ = fs::remove_dir_all(&dir);
    }
}
