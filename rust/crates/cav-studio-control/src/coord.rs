//! The scheduler and the elastic DiLoCo round coordinator.
//!
//! A run is a sequence of 1-based rounds. Membership changes are applied
//! only when a round starts; each available member then gets a work unit
//! (its shard, its share of `global_batch`, the round's inner LR and a seed).
//! A round closes when every unit ended, or when `round_timeout_secs`
//! passed and at least one result arrived. Closing averages the results
//! (outer step), writes checkpoint `r`, evaluates, and starts the next round.
//! A round without any result is retried. See docs/ARCHITECTURE.md.

use std::sync::Arc;
use std::time::Duration;

use cav_studio_proto::{
    AgentCommand, Checkpoint, EngineKind, EvalReport, Event, Member, MemberOutcome,
    MembershipChange, MetricPoint, NodeId, Pending, RoundMember, RoundRecord, Run, RunState, Shard,
    Task, WorkMetrics, WorkResultMeta, WorkUnit,
};
use serde_json::json;

use crate::engine::{MemberResult, MemberVerdict};
use crate::engines;
use crate::error::{ApiErr, ApiResult};
use crate::plan;
use crate::state::{App, Finished, Inner, Phase, RoundRt, RunRt, SharedApp, UnitRt, UnitStatus};
use crate::util::{new_id, now_ms, write_atomic};

/// Retried rounds in a row where every member failed before the run fails.
pub const MAX_FAILED_ATTEMPTS: u32 = 3;

/// Runs the coordinator until the task is aborted: a tick every
/// `tick_ms`, or sooner when something wakes it.
pub async fn run_loop(app: SharedApp) {
    let tick = Duration::from_millis(app.cfg.tick_ms.max(10));
    loop {
        tokio::select! {
            _ = app.wake.notified() => {}
            _ = tokio::time::sleep(tick) => {}
        }
        tick_once(&app);
    }
}

/// Sends batched metric events every 500 ms.
pub async fn flush_loop(app: SharedApp) {
    let mut iv = tokio::time::interval(Duration::from_millis(500));
    loop {
        iv.tick().await;
        app.events.flush();
    }
}

/// One pass of housekeeping: liveness, leases, round closes and starts,
/// queued runs.
pub fn tick_once(app: &SharedApp) {
    let now = now_ms();
    let mut closes = Vec::new();
    {
        let mut g = app.lock();
        check_liveness(app, &mut g, now);
        start_queued(app, &mut g, now);
        let running: Vec<String> = g
            .runs
            .values()
            .filter(|r| r.run.state == RunState::Running)
            .map(|r| r.run.id.clone())
            .collect();
        for id in running {
            advance_run(app, &mut g, &id, now, &mut closes);
        }
        g.evict_finished();
    }
    for job in closes {
        let app = app.clone();
        tokio::spawn(async move { close_round(app, job).await });
    }
}

fn check_liveness(app: &App, g: &mut Inner, now: i64) {
    let limit = 3 * app.hb_ms();
    let mut changed = Vec::new();
    for (id, n) in g.nodes.iter_mut() {
        if n.revoked {
            continue;
        }
        let offline = now - n.node.last_seen > limit;
        if offline != n.offline {
            n.offline = offline;
            changed.push((id.clone(), offline));
        }
        let cutoff = now - 600_000;
        while n.samples.front().is_some_and(|s| s.t < cutoff) {
            n.samples.pop_front();
        }
    }
    for (id, offline) in &changed {
        if *offline {
            tracing::warn!(node = %id, "node offline: no heartbeat for 3 periods");
            // Its lease is broken: the round closes without it.
            for rt in g.runs.values_mut() {
                if let Some(round) = rt.round_mut() {
                    for u in round
                        .units
                        .iter_mut()
                        .filter(|u| &u.node_id == id && u.live())
                    {
                        u.status = UnitStatus::Ended(MemberOutcome::Timeout);
                    }
                }
            }
            app.wake.notify_one();
        } else {
            tracing::info!(node = %id, "node back online");
        }
        g.emit_node(&app.events, id);
        let (state, from) = if *offline {
            ("offline", "online")
        } else {
            ("online", "offline")
        };
        g.activity(
            &app.events,
            "node_state",
            None,
            Some(id),
            json!({"state": state, "from": from}),
        );
    }
}

/// Whether `node` can take a unit now: available and not holding one anywhere.
fn node_free(g: &Inner, node: &str) -> bool {
    g.nodes.get(node).is_some_and(|n| n.available()) && g.node_work(node).is_none()
}

/// The engine and device `node` would train run `rt` with.
fn assignment(g: &Inner, rt: &RunRt, node: &str) -> engines::Assignment {
    let n = g
        .nodes
        .get(node)
        .ok_or_else(|| format!("node {node} is unknown"))?;
    engines::assign(
        rt.run.recipe.engine,
        rt.extra.trainable_with.as_deref(),
        &n.node,
    )
}

/// Members a round starts with at least: the recipe's `min_nodes`, and no
/// fewer than its aggregation can publish from (the quorum; for a trimmed
/// mean, more than the results it drops). A round of fewer would train and
/// be thrown away.
fn members_needed(recipe: &cav_studio_proto::Recipe) -> usize {
    let a = &recipe.aggregation;
    let kept = match a.rule {
        cav_studio_proto::CombineRule::TrimmedMean { trim } => 2 * trim as usize + 1,
        _ => 1,
    };
    (recipe.min_nodes.max(1) as usize)
        .max(a.quorum as usize)
        .max(kept)
}

/// Why a round's results were not enough to publish.
fn short_round_text(
    r: u32,
    accepted: usize,
    aggregation: &cav_studio_proto::Aggregation,
) -> String {
    match aggregation.rule {
        cav_studio_proto::CombineRule::TrimmedMean { trim }
            if accepted >= aggregation.quorum as usize =>
        {
            format!(
                "round {r}: {accepted} usable results, a trimmed mean that drops {trim} from each end needs at least {}",
                2 * trim as usize + 1
            )
        }
        _ => format!(
            "round {r}: {accepted} usable results, the recipe's quorum is {}",
            aggregation.quorum
        ),
    }
}

fn waiting_text(reasons: &[String]) -> String {
    format!("{}: {}", crate::state::WAITING_PREFIX, reasons.join("; "))
}

/// Shows why the run waits in `run.error` (cleared when it no longer
/// waits); answers whether anything changed.
fn set_waiting(rt: &mut RunRt, waiting: Option<String>) -> bool {
    if rt.waiting == waiting {
        return false;
    }
    if let Some(w) = &waiting {
        tracing::warn!(run = %rt.run.id, "{w}");
        rt.run.error = Some(w.clone());
    } else if rt.run.error.is_some() && rt.run.error == rt.waiting {
        rt.run.error = None;
    }
    rt.waiting = waiting;
    true
}

/// Members that join or leave, as lines of the activity feed.
fn member_activity(app: &App, g: &Inner, run: &Run, kind: &str, nodes: &[(NodeId, u32)]) {
    for (n, round) in nodes {
        g.activity(
            &app.events,
            kind,
            Some((&run.id, &run.name)),
            Some(n),
            json!({"round": round}),
        );
    }
}

fn start_queued(app: &App, g: &mut Inner, now: i64) {
    let mut queued: Vec<(i64, String)> = g
        .runs
        .values()
        .filter(|r| r.run.state == RunState::Queued)
        .map(|r| (r.run.created_at, r.run.id.clone()))
        .collect();
    queued.sort();
    for (_, id) in queued {
        let rt = &g.runs[&id];
        let min = members_needed(&rt.run.recipe);
        let auto_pick: Option<Vec<String>> = if rt.extra.auto && rt.run.members.is_empty() {
            let in_other: std::collections::HashSet<&str> = g
                .runs
                .values()
                .filter(|o| o.run.state == RunState::Running && o.run.id != id)
                .flat_map(|o| o.run.members.iter().filter(|m| m.left_round.is_none()))
                .map(|m| m.node_id.as_str())
                .collect();
            let mut pick: Vec<String> = g
                .nodes
                .keys()
                .filter(|n| {
                    node_free(g, n)
                        && !in_other.contains(n.as_str())
                        && assignment(g, rt, n).is_ok()
                })
                .cloned()
                .collect();
            if let Some(max) = rt.extra.max_nodes {
                pick.truncate(max as usize);
            }
            Some(pick)
        } else {
            None
        };
        let available = match &auto_pick {
            Some(p) => p.len(),
            None => rt
                .run
                .members
                .iter()
                .filter(|m| {
                    m.left_round.is_none()
                        && node_free(g, &m.node_id)
                        && assignment(g, rt, &m.node_id).is_ok()
                })
                .count(),
        };
        if available < min {
            // Members chosen by hand that cannot train the run: say why.
            let waiting = if auto_pick.is_none() {
                let active: Vec<&str> = rt
                    .run
                    .members
                    .iter()
                    .filter(|m| m.left_round.is_none())
                    .map(|m| m.node_id.as_str())
                    .collect();
                let reasons: Vec<String> = active
                    .iter()
                    .filter_map(|n| assignment(g, rt, n).err())
                    .collect();
                (active.len() - reasons.len() < min && !reasons.is_empty())
                    .then(|| waiting_text(&reasons))
            } else {
                None
            };
            let rt = g.runs.get_mut(&id).expect("listed above");
            if set_waiting(rt, waiting) {
                g.save_run(&app.events, &id);
                g.emit_run(&app.events, &id);
            }
            continue;
        }
        let rt = g.runs.get_mut(&id).expect("listed above");
        set_waiting(rt, None);
        if let Some(pick) = auto_pick {
            rt.run.members = pick
                .into_iter()
                .map(|node_id| Member {
                    node_id,
                    joined_round: 1,
                    left_round: None,
                    pending: None,
                })
                .collect();
        }
        rt.run.state = RunState::Running;
        if rt.run.started_at.is_none() {
            rt.run.started_at = Some(now);
        }
        rt.phase = Phase::Idle;
        let joined: Vec<(NodeId, u32)> = rt
            .run
            .members
            .iter()
            .filter(|m| m.left_round.is_none())
            .map(|m| (m.node_id.clone(), m.joined_round.max(rt.run.round + 1)))
            .collect();
        tracing::info!(run = %id, "run started");
        g.save_run(&app.events, &id);
        g.emit_run(&app.events, &id);
        let run = g.runs[&id].run.clone();
        member_activity(app, g, &run, "member_joined", &joined);
    }
}

pub struct CloseJob {
    pub run_id: String,
    pub round: RoundRt,
    pub eval: bool,
}

fn advance_run(app: &App, g: &mut Inner, id: &str, now: i64, closes: &mut Vec<CloseJob>) {
    let Some(rt) = g.runs.get_mut(id) else { return };
    match &mut rt.phase {
        Phase::Closing(_) => {}
        Phase::Idle => try_start_round(app, g, id, now),
        Phase::Round(round) => {
            let mut expired = Vec::new();
            for u in round
                .units
                .iter_mut()
                .filter(|u| u.live() && u.lease_until < now)
            {
                u.status = UnitStatus::Ended(MemberOutcome::Timeout);
                expired.push(u.node_id.clone());
            }
            let done = round
                .units
                .iter()
                .filter(|u| matches!(u.status, UnitStatus::Uploaded { .. }))
                .count();
            let all_ended = round.units.iter().all(|u| !u.live());
            let closing = all_ended || (now >= round.deadline && done > 0);
            if closing {
                for u in round.units.iter_mut().filter(|u| u.live()) {
                    u.status = UnitStatus::Ended(MemberOutcome::Timeout);
                    expired.push(u.node_id.clone());
                }
            }
            for n in &expired {
                tracing::warn!(run = id, node = %n, "work unit lease lost");
            }
            if !closing {
                for n in &expired {
                    g.emit_node(&app.events, n);
                }
                return;
            }
            let Phase::Round(round) = std::mem::replace(&mut rt.phase, Phase::Idle) else {
                unreachable!()
            };
            let members: Vec<String> = round.units.iter().map(|u| u.node_id.clone()).collect();
            if done == 0 {
                let all_failed = round
                    .units
                    .iter()
                    .all(|u| matches!(u.status, UnitStatus::Ended(MemberOutcome::Failed)));
                if all_failed {
                    rt.extra.failed_attempts += 1;
                }
                tracing::warn!(
                    run = id,
                    round = round.round,
                    "round ended without results; retrying"
                );
                if rt.extra.failed_attempts >= MAX_FAILED_ATTEMPTS {
                    rt.run.state = RunState::Failed;
                    rt.run.finished_at = Some(now);
                    rt.run.error = Some(format!(
                        "every member failed {} times in a row: {}",
                        rt.extra.failed_attempts,
                        rt.last_failure
                            .clone()
                            .unwrap_or_else(|| "unknown error".into())
                    ));
                    tracing::error!(
                        run = id,
                        "run failed: {}",
                        rt.run.error.as_deref().unwrap_or("")
                    );
                }
                g.save_run(&app.events, id);
                g.emit_run(&app.events, id);
            } else {
                let eval = plan::eval_due(
                    round.round,
                    rt.run.recipe.eval_every_rounds,
                    rt.run.recipe.rounds,
                );
                rt.phase = Phase::Closing(round.round);
                closes.push(CloseJob {
                    run_id: id.to_string(),
                    round,
                    eval,
                });
            }
            for n in &members {
                g.emit_node(&app.events, n);
            }
        }
    }
}

/// A finished run has no boundary left: joins that never happened are
/// forgotten and pending leaves end the membership after the last round.
/// Answers the members that left.
fn settle_pending(run: &mut Run) -> Vec<(NodeId, u32)> {
    run.members.retain(|m| m.pending != Some(Pending::Join));
    let end = run.round + 1;
    let mut left = Vec::new();
    for m in run.members.iter_mut() {
        if m.pending.take() == Some(Pending::Leave) {
            m.left_round = Some(end);
            left.push((m.node_id.clone(), end));
        }
    }
    left
}

/// Applies pending membership changes and starts the next round when
/// enough members are available and can train it.
fn try_start_round(app: &App, g: &mut Inner, id: &str, now: i64) {
    let lease_ms = app.lease_ms();
    let Some(rt) = g.runs.get_mut(id) else { return };
    let r = rt.run.round + 1;
    if r > rt.run.recipe.rounds {
        rt.run.state = RunState::Completed;
        rt.run.finished_at.get_or_insert(now);
        let left = settle_pending(&mut rt.run);
        let run = rt.run.clone();
        g.save_run(&app.events, id);
        g.emit_run(&app.events, id);
        member_activity(app, g, &run, "member_left", &left);
        return;
    }
    // Round boundary: joins and leaves take effect here.
    let mut joined = Vec::new();
    let mut left = Vec::new();
    for m in rt.run.members.iter_mut() {
        match m.pending {
            Some(Pending::Join) => {
                m.pending = None;
                m.joined_round = r;
                joined.push((m.node_id.clone(), r));
            }
            Some(Pending::Leave) => {
                m.pending = None;
                m.left_round = Some(r);
                left.push((m.node_id.clone(), r));
            }
            None => {}
        }
    }
    let mut changed = !joined.is_empty() || !left.is_empty();
    if changed {
        let run = rt.run.clone();
        member_activity(app, g, &run, "member_joined", &joined);
        member_activity(app, g, &run, "member_left", &left);
    }
    let rt = &g.runs[id];
    let mut candidates: Vec<String> = rt
        .run
        .members
        .iter()
        .filter(|m| m.left_round.is_none())
        .map(|m| m.node_id.clone())
        .collect();
    candidates.sort();
    candidates.dedup();
    // Members free now, with the engine and device each would train with.
    let mut eligible: Vec<(String, EngineKind, String)> = Vec::new();
    let mut reasons: Vec<String> = Vec::new();
    for n in candidates.iter().filter(|n| node_free(g, n)) {
        match assignment(g, rt, n) {
            Ok((engine, device)) => eligible.push((n.clone(), engine, device)),
            Err(why) => reasons.push(why),
        }
    }
    let min = members_needed(&rt.run.recipe);
    let waiting = (eligible.len() < min && !reasons.is_empty()).then(|| waiting_text(&reasons));
    let priors: Vec<Option<f64>> = eligible
        .iter()
        .map(|(n, e, d)| engines::prior_flops(&g.nodes[n].node, *e, d))
        .collect();
    let rt = g.runs.get_mut(id).expect("checked above");
    changed |= set_waiting(rt, waiting);
    if eligible.len() < min {
        if changed {
            g.save_run(&app.events, id);
            g.emit_run(&app.events, id);
        }
        return;
    }
    let recipe = &rt.run.recipe;
    let measured: Vec<Option<f64>> = eligible
        .iter()
        .map(|(n, e, _)| rt.speeds.get(&(n.clone(), *e)).copied())
        .collect();
    let speeds = engines::balance_speeds(&measured, &priors);
    let batches = plan::split_batch(recipe.global_batch, &speeds, recipe.balance);
    let n = eligible.len() as u32;
    let units = eligible
        .iter()
        .zip(batches)
        .enumerate()
        .map(|(i, ((node, engine, device), batch))| UnitRt {
            id: new_id("wk"),
            node_id: node.clone(),
            shard: Shard {
                index: i as u32,
                count: n,
            },
            batch,
            seed: app.engine.work_seed(recipe.seed, r, i as u32),
            status: UnitStatus::Assigned,
            engine: *engine,
            device: Some(device.clone()),
            lease_until: now + lease_ms,
            claimed_at: None,
            last_sys_t: 0,
        })
        .collect();
    let lr = app.engine.inner_lr(recipe, r);
    let deadline = now + recipe.round_timeout_secs.max(1) as i64 * 1000;
    tracing::info!(run = id, round = r, members = n, lr, "round started");
    rt.phase = Phase::Round(RoundRt {
        round: r,
        started_at: now,
        deadline,
        lr,
        units,
    });
    if changed {
        g.save_run(&app.events, id);
    }
    g.emit_run(&app.events, id);
    for (node, _, _) in &eligible {
        g.emit_node(&app.events, node);
    }
}

// ───────────────────────────── round close ─────────────────────────────

struct Closed {
    update_norm: f64,
    checkpoint_bytes: u64,
    eval: Option<EvalReport>,
    verdicts: Vec<MemberVerdict>,
}

/// How a round's close ended when it did not fail.
enum CloseOutcome {
    Published(Closed),
    /// Fewer usable results than the recipe's quorum: nothing changed.
    NoQuorum {
        accepted: usize,
    },
}

async fn close_round(app: SharedApp, job: CloseJob) {
    let inputs = {
        let g = app.lock();
        g.runs
            .get(&job.run_id)
            .map(|rt| (rt.run.clone(), rt.extra.clone()))
    };
    let Some((run, extra)) = inputs else { return };
    let results: Vec<(String, std::path::PathBuf, u64)> = job
        .round
        .units
        .iter()
        .filter_map(|u| match &u.status {
            UnitStatus::Uploaded { meta, .. } => Some((
                u.node_id.clone(),
                app.paths.work_result(&run.id, &u.id),
                meta.examples,
            )),
            _ => None,
        })
        .collect();
    let app2 = app.clone();
    let round_no = job.round.round;
    let eval = job.eval;
    let computed = tokio::task::spawn_blocking(move || {
        compute_close(&app2, &run, &extra, round_no, &results, eval)
    })
    .await
    .unwrap_or_else(|e| Err(format!("close task panicked: {e}")));
    finish_close(&app, job, computed);
}

fn compute_close(
    app: &App,
    run: &Run,
    extra: &crate::store::RunExtra,
    round: u32,
    results: &[(String, std::path::PathBuf, u64)],
    eval: bool,
) -> Result<CloseOutcome, String> {
    let read = |p: &std::path::Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
    let global = read(&app.paths.checkpoint(&run.id, round - 1))?;
    let blobs: Vec<Vec<u8>> = results
        .iter()
        .map(|(_, p, _)| read(p))
        .collect::<Result<_, _>>()?;
    let members: Vec<MemberResult> = results
        .iter()
        .zip(&blobs)
        .map(|((node, _, examples), b)| MemberResult {
            node_id: node,
            weights: b,
            examples: *examples,
        })
        .collect();
    let outer_path = app.paths.outer(&run.id);
    let state = std::fs::read(&outer_path).ok();
    let joined = app
        .engine
        .join_step(
            &global,
            &members,
            &run.recipe.aggregation,
            &run.recipe.outer,
            state.as_deref(),
        )
        .map_err(|e| format!("outer step: {e}"))?;
    let Some(step) = joined.step else {
        return Ok(CloseOutcome::NoQuorum {
            accepted: joined
                .verdicts
                .iter()
                .filter(|v| v.rejected.is_none())
                .count(),
        });
    };
    if !step.update_norm.is_finite() {
        return Err("the outer update is not finite (diverged)".into());
    }
    let ckpt = app.paths.checkpoint(&run.id, round);
    write_atomic(&ckpt, &step.weights).map_err(|e| e.to_string())?;
    write_atomic(&outer_path, &step.state).map_err(|e| e.to_string())?;
    let eval = if eval {
        match evaluate(app, run, extra, &step.weights, round) {
            Ok(e) => Some(e),
            Err(e) => {
                tracing::error!(run = %run.id, round, "evaluation failed: {e}");
                None
            }
        }
    } else {
        None
    };
    Ok(CloseOutcome::Published(Closed {
        update_norm: step.update_norm,
        checkpoint_bytes: step.weights.len() as u64,
        eval,
        verdicts: joined.verdicts,
    }))
}

pub fn evaluate(
    app: &App,
    run: &Run,
    extra: &crate::store::RunExtra,
    weights: &[u8],
    round: u32,
) -> Result<EvalReport, String> {
    let data = crate::data::load(app, &run.dataset_version).map_err(|e| e.message)?;
    let vocab = std::fs::read(app.paths.vocab(&run.id)).map_err(|e| e.to_string())?;
    let vocab = crate::engine::VocabRef {
        id: &extra.vocab_id,
        json: &vocab,
    };
    app.engine
        .evaluate(
            &run.architecture,
            &run.recipe,
            &vocab,
            &data.view(),
            weights,
            round,
        )
        .map_err(|e| e.0)
}

fn finish_close(app: &SharedApp, job: CloseJob, computed: Result<CloseOutcome, String>) {
    let now = now_ms();
    let mut g = app.lock();
    let id = job.run_id.as_str();
    let r = job.round.round;
    let members: Vec<String> = job.round.units.iter().map(|u| u.node_id.clone()).collect();
    let Some(rt) = g.runs.get_mut(id) else {
        return;
    };
    for u in &job.round.units {
        let _ = std::fs::remove_file(app.paths.work_result(id, &u.id));
    }
    let closed = match computed {
        Ok(CloseOutcome::Published(c)) => c,
        Ok(CloseOutcome::NoQuorum { accepted }) => {
            // The round is run again from the same model; a run whose
            // rounds keep falling short stops instead of spinning.
            rt.phase = Phase::Idle;
            rt.extra.failed_attempts += 1;
            let attempt = rt.extra.failed_attempts;
            let why = short_round_text(r, accepted, &rt.run.recipe.aggregation);
            let retrying = attempt < MAX_FAILED_ATTEMPTS;
            tracing::warn!(run = id, round = r, attempt, "{why}");
            if !retrying {
                rt.run.state = RunState::Failed;
                rt.run.finished_at = Some(now);
                rt.run.error = Some(format!("{why}, {attempt} times in a row"));
            }
            let (name, quorum) = (rt.run.name.clone(), rt.run.recipe.aggregation.quorum);
            g.save_run(&app.events, id);
            g.activity(
                &app.events,
                "round_short",
                Some((id, &name)),
                None,
                json!({
                    "round": r,
                    "usable": accepted,
                    "quorum": quorum,
                    "attempt": attempt,
                    "retrying": retrying,
                    "reason": why,
                }),
            );
            g.emit_run(&app.events, id);
            for n in &members {
                g.emit_node(&app.events, n);
            }
            return;
        }
        Err(e) => {
            tracing::error!(run = id, round = r, "round close failed: {e}");
            rt.phase = Phase::Idle;
            rt.run.state = RunState::Failed;
            rt.run.finished_at = Some(now);
            rt.run.error = Some(e);
            g.save_run(&app.events, id);
            g.emit_run(&app.events, id);
            return;
        }
    };
    let task = rt.run.architecture.task;
    let best_by = rt.run.recipe.selection.best_by;
    let mut eval = closed.eval;
    if task == Task::CausalLm
        && let Some(e) = eval.as_mut()
        && e.perplexity.is_none()
    {
        e.perplexity = Some(e.holdout_loss.exp()).filter(|p| p.is_finite());
    }
    let seq_len = rt.run.recipe.lm.as_ref().map(|l| l.seq_len);
    let record = round_record(
        &job.round,
        now,
        closed.update_norm,
        eval.clone(),
        task,
        seq_len,
        &closed.verdicts,
    );
    for m in record
        .members
        .iter()
        .filter(|m| m.outcome == MemberOutcome::Done && m.examples_per_sec > 0.0)
    {
        let key = (m.node_id.clone(), m.engine);
        let smoothed = engines::smooth(rt.speeds.get(&key).copied(), m.examples_per_sec);
        rt.speeds.insert(key, smoothed);
    }
    rt.run.round = r;
    rt.extra.failed_attempts = 0;
    if let Some(e) = &eval {
        if plan::better_for(task, best_by, e, rt.run.best.as_ref()) {
            rt.run.best = Some(e.clone());
        }
        rt.run.last_eval = Some(e.clone());
    }
    let mut left = Vec::new();
    if r >= rt.run.recipe.rounds && rt.run.state == RunState::Running {
        rt.run.state = RunState::Completed;
        rt.run.finished_at = Some(now);
        left = settle_pending(&mut rt.run);
        tracing::info!(run = id, "run completed");
    }
    rt.phase = Phase::Idle;
    let step = r as u64 * rt.run.recipe.inner_steps as u64;
    let mut points = vec![
        point(
            id,
            r,
            step,
            "round/duration_ms",
            (record.ended_at - record.started_at) as f64,
            now,
        ),
        point(
            id,
            r,
            step,
            "round/outer_update_norm",
            record.outer_update_norm,
            now,
        ),
    ];
    if let Some(l) = record.train_loss {
        points.push(point(id, r, step, "round/train_loss", l, now));
    }
    if let Some(d) = record
        .members
        .iter()
        .filter_map(|m| m.drift)
        .max_by(f64::total_cmp)
    {
        points.push(point(id, r, step, "round/max_drift", d, now));
    }
    if let Some(e) = &record.eval {
        points.push(point(id, r, step, "eval/holdout_loss", e.holdout_loss, now));
        if let Some(a) = e.neighbor_accuracy {
            points.push(point(id, r, step, "eval/neighbor_accuracy", a, now));
        }
        if let Some(a) = e.accuracy {
            points.push(point(id, r, step, "eval/accuracy", a, now));
        }
        if let Some(f) = e.f1 {
            points.push(point(id, r, step, "eval/f1", f, now));
        }
        if let Some(t) = e.top_k {
            points.push(point(id, r, step, "eval/top_k", t, now));
        }
        if let Some(p) = e.perplexity {
            points.push(point(id, r, step, "eval/perplexity", p, now));
        }
    }
    let keep: Vec<u32> = [
        rt.run.best.as_ref().map(|b| b.round),
        rt.run.champion,
        Some(r),
    ]
    .into_iter()
    .flatten()
    .collect();
    let score = eval
        .as_ref()
        .map(|e| plan::score_for(task, best_by, e))
        .filter(|s| s.is_finite())
        .unwrap_or(crate::store::NO_SCORE);
    let checkpoint = Checkpoint {
        round: r,
        created_at: now,
        bytes: closed.checkpoint_bytes,
        eval,
    };
    let res = g.store.transaction(|s| {
        s.insert_round(id, &record)?;
        s.insert_checkpoint(id, &checkpoint, score)?;
        s.insert_metrics(&mut points)?;
        if closed.checkpoint_bytes >= plan::LARGE_CHECKPOINT {
            for gone in plan::over_budget(&s.checkpoint_sizes(id)?, &keep) {
                s.delete_checkpoint(id, gone)?;
                let _ = std::fs::remove_file(app.paths.checkpoint(id, gone));
            }
        }
        if s.count_checkpoints(id)? as usize > plan::KEEP_ALL_UP_TO {
            for gone in s.thinnable_checkpoints(id)? {
                if !keep.contains(&gone) {
                    s.delete_checkpoint(id, gone)?;
                    let _ = std::fs::remove_file(app.paths.checkpoint(id, gone));
                }
            }
        }
        Ok(())
    });
    if let Err(e) = res {
        tracing::error!(run = id, "saving round {r}: {e}");
    }
    g.save_run(&app.events, id);
    let run = g.runs[id].run.clone();
    g.activity(
        &app.events,
        "round_completed",
        Some((id, &run.name)),
        None,
        json!({
            "round": r,
            "duration_ms": record.ended_at - record.started_at,
            "train_loss": record.train_loss,
            "holdout_loss": record.eval.as_ref().map(|e| e.holdout_loss),
            "members": record.members.len(),
            "done": record.members.iter().filter(|m| m.outcome == MemberOutcome::Done).count(),
        }),
    );
    member_activity(app, &g, &run, "member_left", &left);
    tracing::info!(
        run = id,
        round = r,
        train_loss = ?record.train_loss,
        eval = ?record.eval.as_ref().map(|e| (e.holdout_loss, e.neighbor_accuracy)),
        "round closed"
    );
    app.events.metrics(&points);
    app.events.send(Event::RoundCompleted {
        run_id: id.to_string(),
        round: record,
    });
    g.emit_run(&app.events, id);
    for n in &members {
        g.emit_node(&app.events, n);
    }
    drop(g);
    app.wake.notify_one();
}

fn point(run: &str, round: u32, step: u64, name: &str, value: f64, t: i64) -> MetricPoint {
    MetricPoint {
        seq: 0,
        run_id: run.to_string(),
        node_id: None,
        round,
        step,
        name: name.to_string(),
        value,
        t,
    }
}

pub fn round_record(
    round: &RoundRt,
    now: i64,
    norm: f64,
    eval: Option<EvalReport>,
    task: Task,
    seq_len: Option<u32>,
    verdicts: &[MemberVerdict],
) -> RoundRecord {
    let verdict = |node: &str| verdicts.iter().find(|v| v.node_id == node);
    let members: Vec<RoundMember> = round
        .units
        .iter()
        .map(|u| {
            let (outcome, meta, bytes) = match &u.status {
                UnitStatus::Uploaded { meta, bytes } => (MemberOutcome::Done, Some(meta), *bytes),
                UnitStatus::Ended(o) => (*o, None, 0),
                // Still live at close time counts as a timeout.
                _ => (MemberOutcome::Timeout, None, 0),
            };
            let duration_ms = meta
                .map(|m| m.duration_ms)
                .unwrap_or_else(|| u.claimed_at.map(|c| (now - c).max(0) as u64).unwrap_or(0));
            let examples = meta.map(|m| m.examples).unwrap_or(0);
            // Speeds are over the steps' time when the agent measured it, so
            // what a unit spent before its first step (inputs, starting the
            // engine, the device's warm-up) does not count against `by_speed`.
            let train_ms = meta.and_then(|m| m.train_ms).filter(|t| *t > 0);
            let time_ms = train_ms.unwrap_or(duration_ms);
            let examples_per_sec = if time_ms > 0 {
                examples as f64 * 1000.0 / time_ms as f64
            } else {
                0.0
            };
            RoundMember {
                node_id: u.node_id.clone(),
                outcome,
                examples,
                steps: meta.map(|m| m.steps).unwrap_or(0),
                batch: u.batch,
                final_loss: meta.map(|m| m.final_loss),
                duration_ms,
                upload_bytes: bytes,
                engine: meta.map(|m| m.engine).unwrap_or(u.engine),
                device: meta
                    .and_then(|m| m.device.clone())
                    .or_else(|| u.device.clone()),
                tokens_per_sec: meta.and_then(|m| {
                    engines::tokens_per_sec(task, seq_len, m.tokens, examples_per_sec, time_ms)
                }),
                examples_per_sec,
                weight: verdict(&u.node_id).map(|v| v.weight),
                drift: verdict(&u.node_id).and_then(|v| v.drift),
                rejected: verdict(&u.node_id).and_then(|v| v.rejected),
                train_ms,
            }
        })
        .collect();
    // The round's loss is of the results that made the model.
    let done: Vec<&RoundMember> = members
        .iter()
        .filter(|m| m.outcome == MemberOutcome::Done && m.rejected.is_none())
        .collect();
    let ex: u64 = done.iter().map(|m| m.examples).sum();
    let train_loss = (!done.is_empty()).then(|| {
        if ex == 0 {
            done.iter().filter_map(|m| m.final_loss).sum::<f64>() / done.len() as f64
        } else {
            done.iter()
                .map(|m| m.final_loss.unwrap_or(0.0) * m.examples as f64)
                .sum::<f64>()
                / ex as f64
        }
    });
    RoundRecord {
        round: round.round,
        started_at: round.started_at,
        ended_at: now,
        members,
        train_loss,
        eval,
        outer_update_norm: norm,
        inner_lr: round.lr,
    }
}

// ───────────────────────────── agent side ─────────────────────────────

/// Finds the unit `work` of `node` in a running run.
fn find_unit<'a>(g: &'a mut Inner, node: &str, work: &str) -> Option<(&'a mut RunRt, usize)> {
    g.runs
        .values_mut()
        .filter(|r| r.run.state == RunState::Running)
        .find_map(|rt| {
            let idx = rt
                .round()?
                .units
                .iter()
                .position(|u| u.id == work && u.node_id == node)?;
            Some((rt, idx))
        })
}

pub fn claim(app: &App, node: &str) -> Option<WorkUnit> {
    let now = now_ms();
    let lease_ms = app.lease_ms();
    let mut g = app.lock();
    if !g.nodes.get(node).is_some_and(|n| n.available()) {
        return None;
    }
    let mut runs: Vec<(i64, String)> = g
        .runs
        .values()
        .filter(|r| r.run.state == RunState::Running && r.live_unit(node).is_some())
        .map(|r| (r.run.created_at, r.run.id.clone()))
        .collect();
    runs.sort();
    let (_, run_id) = runs.into_iter().next()?;
    let rt = g.runs.get_mut(&run_id)?;
    let run = &rt.run;
    let extra = &rt.extra;
    let Phase::Round(round) = &mut rt.phase else {
        return None;
    };
    let u = round
        .units
        .iter_mut()
        .find(|u| u.node_id == node && u.live())?;
    u.status = UnitStatus::Claimed;
    u.lease_until = now + lease_ms;
    u.claimed_at.get_or_insert(now);
    let unit = WorkUnit {
        id: u.id.clone(),
        run_id: run.id.clone(),
        round: round.round,
        lease_secs: app.cfg.lease_secs,
        architecture: run.architecture.clone(),
        recipe: run.recipe.clone(),
        dataset_version: run.dataset_version.clone(),
        vocab_id: extra.vocab_id.clone(),
        shard: u.shard.clone(),
        steps: run.recipe.inner_steps,
        batch: u.batch,
        lr: round.lr,
        seed: u.seed,
        global_step_base: (round.round as u64 - 1) * run.recipe.inner_steps as u64,
        num_labels: extra.num_labels,
        engine: u.engine,
        device: u.device.clone(),
    };
    g.emit_node(&app.events, node);
    Some(unit)
}

/// Renews the lease of a live unit; `false` tells the agent to stop.
pub fn renew(app: &App, node: &str, work: &str) -> bool {
    let now = now_ms();
    let lease_ms = app.lease_ms();
    let mut g = app.lock();
    let Some((rt, idx)) = find_unit(&mut g, node, work) else {
        return false;
    };
    let u = &mut rt.round_mut().expect("found in a round").units[idx];
    if !u.live() {
        return false;
    }
    u.lease_until = now + lease_ms;
    true
}

pub fn work_metrics(app: &App, node: &str, work: &str, wm: WorkMetrics) -> bool {
    let now = now_ms();
    let lease_ms = app.lease_ms();
    let mut g = app.lock();
    let Some((rt, idx)) = find_unit(&mut g, node, work) else {
        return false;
    };
    let run_id = rt.run.id.clone();
    let inner_steps = rt.run.recipe.inner_steps as u64;
    let seq_len = (rt.run.architecture.task == Task::CausalLm)
        .then(|| rt.run.recipe.lm.as_ref().map(|l| l.seq_len))
        .flatten();
    let round = rt.round_mut().expect("found in a round");
    let r = round.round;
    let u = &mut round.units[idx];
    if !u.live() {
        return false;
    }
    u.lease_until = now + lease_ms;
    let base = (r as u64 - 1) * inner_steps;
    let mut points = Vec::with_capacity(wm.points.len() * 3 + 2);
    let mk = |name: &str, step: u64, value: f64, t: i64| MetricPoint {
        seq: 0,
        run_id: run_id.clone(),
        node_id: Some(node.to_string()),
        round: r,
        step,
        name: name.to_string(),
        value,
        t,
    };
    let mut last_step = base;
    for p in &wm.points {
        let step = base + p.step as u64;
        last_step = last_step.max(step);
        if p.loss.is_finite() {
            points.push(mk("train/loss", step, p.loss, p.t));
        }
        points.push(mk("train/lr", step, p.lr, p.t));
        points.push(mk("train/examples_per_sec", step, p.examples_per_sec, p.t));
        if let Some(s) = seq_len {
            points.push(mk(
                "train/tokens_per_sec",
                step,
                p.examples_per_sec * s as f64,
                p.t,
            ));
        }
    }
    if let Some(s) = &wm.system
        && now - u.last_sys_t >= 2000
    {
        u.last_sys_t = now;
        points.push(mk("sys/cpu_pct", last_step, s.cpu_pct as f64, s.t));
        points.push(mk(
            "sys/mem_used_bytes",
            last_step,
            s.mem_used_bytes as f64,
            s.t,
        ));
    }
    if let Some(s) = wm.system
        && let Some(n) = g.nodes.get_mut(node)
    {
        n.node.system = Some(s.clone());
        n.samples.push_back(s);
    }
    if let Err(e) = g.store.transaction(|s| s.insert_metrics(&mut points)) {
        tracing::error!("saving metrics: {e}");
    }
    app.events.metrics(&points);
    true
}

/// Checks that `work` can still take a result; answers its run id and the
/// signature the result must have.
pub fn result_target(app: &App, node: &str, work: &str) -> ApiResult<(String, String)> {
    let mut g = app.lock();
    let Some((rt, idx)) = find_unit(&mut g, node, work) else {
        return Err(ApiErr::conflict("the work unit is no longer open"));
    };
    let live = rt.round().expect("found in a round").units[idx].live();
    if !live {
        return Err(ApiErr::conflict("the lease was lost or the member removed"));
    }
    Ok((rt.run.id.clone(), rt.extra.signature.clone()))
}

pub fn accept_result(
    app: &App,
    node: &str,
    work: &str,
    meta: WorkResultMeta,
    bytes: u64,
) -> ApiResult<()> {
    let mut g = app.lock();
    let Some((rt, idx)) = find_unit(&mut g, node, work) else {
        return Err(ApiErr::conflict("the round closed"));
    };
    let u = &mut rt.round_mut().expect("found in a round").units[idx];
    if !u.live() {
        return Err(ApiErr::conflict("the lease was lost or the member removed"));
    }
    u.status = UnitStatus::Uploaded { meta, bytes };
    drop(g);
    app.wake.notify_one();
    Ok(())
}

pub fn fail_unit(app: &App, node: &str, work: &str, error: &str) {
    let mut g = app.lock();
    if let Some((rt, idx)) = find_unit(&mut g, node, work) {
        let run_id = rt.run.id.clone();
        let u = &mut rt.round_mut().expect("found in a round").units[idx];
        if u.live() {
            tracing::warn!(run = %run_id, node, "work unit failed: {error}");
            u.status = UnitStatus::Ended(MemberOutcome::Failed);
            rt.last_failure = Some(error.chars().take(2000).collect());
        }
    }
    drop(g);
    app.wake.notify_one();
}

// ───────────────────────────── admin side ─────────────────────────────

/// Ends the open round of a run without using it: its live units are
/// dropped and their agents told to abort.
fn abort_round(app: &App, g: &mut Inner, id: &str) {
    let Some(rt) = g.runs.get_mut(id) else { return };
    if !matches!(rt.phase, Phase::Round(_)) {
        return;
    }
    let Phase::Round(round) = std::mem::replace(&mut rt.phase, Phase::Idle) else {
        unreachable!()
    };
    let mut nodes = Vec::new();
    for u in &round.units {
        let _ = std::fs::remove_file(app.paths.work_result(id, &u.id));
        if u.live() {
            nodes.push((u.node_id.clone(), u.id.clone()));
        }
    }
    for (n, work_id) in nodes {
        if let Some(node) = g.nodes.get_mut(&n) {
            node.commands.push(AgentCommand::Abort { work_id });
        }
        g.emit_node(&app.events, &n);
    }
}

/// Drops `node`'s live unit in run `id` (removed from the run or revoked).
fn drop_unit(g: &mut Inner, id: &str, node: &str) {
    let Some(rt) = g.runs.get_mut(id) else { return };
    let Some(round) = rt.round_mut() else { return };
    let mut aborted = None;
    for u in round
        .units
        .iter_mut()
        .filter(|u| u.node_id == node && u.live())
    {
        u.status = UnitStatus::Ended(MemberOutcome::Dropped);
        aborted = Some(u.id.clone());
    }
    if let (Some(work_id), Some(n)) = (aborted, g.nodes.get_mut(node)) {
        n.commands.push(AgentCommand::Abort { work_id });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Pause,
    Resume,
    Stop,
}

/// The error for a run that is not in memory: finished (in the store) or unknown.
fn absent_run(g: &Inner, id: &str, action: &str) -> ApiErr {
    match g.store.load_run(id) {
        Ok(Some((run, _))) => {
            ApiErr::conflict(format!("cannot {action} a {:?} run", run.state).to_lowercase())
        }
        Ok(None) => ApiErr::not_found(format!("run {id}")),
        Err(e) => e.into(),
    }
}

pub fn control_run(app: &App, id: &str, action: Action) -> ApiResult<Run> {
    let now = now_ms();
    let mut g = app.lock();
    if !g.runs.contains_key(id) {
        return Err(absent_run(&g, id, &format!("{action:?}").to_lowercase()));
    }
    let rt = g.runs.get_mut(id).expect("checked");
    let state = rt.run.state;
    let next = match (action, state) {
        (Action::Pause, RunState::Queued | RunState::Running) => RunState::Paused,
        (Action::Resume, RunState::Paused) => {
            if rt.run.started_at.is_some() {
                RunState::Running
            } else {
                RunState::Queued
            }
        }
        (Action::Stop, RunState::Queued | RunState::Running | RunState::Paused) => {
            RunState::Stopped
        }
        (Action::Pause, RunState::Paused)
        | (Action::Resume, RunState::Running | RunState::Queued) => {
            return Ok(rt.run.clone());
        }
        _ => {
            return Err(ApiErr::conflict(
                format!("cannot {action:?} a {state:?} run").to_lowercase(),
            ));
        }
    };
    rt.run.state = next;
    if next == RunState::Stopped {
        rt.run.finished_at = Some(now);
    }
    abort_round(app, &mut g, id);
    g.save_run(&app.events, id);
    g.emit_run(&app.events, id);
    let run = g.runs[id].run.clone();
    drop(g);
    app.wake.notify_one();
    Ok(run)
}

pub fn change_members(app: &App, id: &str, change: MembershipChange) -> ApiResult<Run> {
    let mut g = app.lock();
    for n in &change.add {
        match g.nodes.get(n) {
            None => return Err(ApiErr::invalid(format!("unknown node {n}"))),
            Some(rt) if rt.revoked => return Err(ApiErr::invalid(format!("node {n} is revoked"))),
            _ => {}
        }
    }
    if !g.runs.contains_key(id) {
        return Err(match absent_run(&g, id, "change") {
            e if e.code == "conflict" => ApiErr::conflict("the run is finished"),
            e => e,
        });
    }
    let rt = g.runs.get_mut(id).expect("checked");
    if rt.run.state.finished() {
        return Err(ApiErr::conflict("the run is finished"));
    }
    let queued = rt.run.state == RunState::Queued;
    // The first round a node added now takes part in: the next one to start.
    let next = match rt.phase {
        Phase::Idle => rt.run.round + 1,
        Phase::Round(_) | Phase::Closing(_) => rt.run.round + 2,
    };
    for n in &change.add {
        if let Some(m) = rt.member_mut(n) {
            if m.pending == Some(Pending::Leave) {
                m.pending = None;
            }
        } else {
            rt.run.members.push(Member {
                node_id: n.clone(),
                joined_round: next,
                left_round: None,
                pending: (!queued).then_some(Pending::Join),
            });
        }
    }
    let mut dropped = Vec::new();
    for n in &change.remove {
        let Some(pos) = rt
            .run
            .members
            .iter()
            .position(|m| &m.node_id == n && m.left_round.is_none())
        else {
            continue;
        };
        let m = &mut rt.run.members[pos];
        if queued || m.pending == Some(Pending::Join) {
            rt.run.members.remove(pos);
        } else {
            m.pending = Some(Pending::Leave);
        }
        dropped.push(n.clone());
    }
    for n in &dropped {
        drop_unit(&mut g, id, n);
    }
    g.save_run(&app.events, id);
    g.emit_run(&app.events, id);
    for n in &dropped {
        g.emit_node(&app.events, n);
    }
    let run = g.runs[id].run.clone();
    drop(g);
    app.wake.notify_one();
    Ok(run)
}

/// Revokes a node: its token stops working, it leaves its runs at the next
/// boundary and its current unit is dropped. Called on a node already
/// revoked, it forgets the node.
pub fn revoke_node(app: &App, id: &str) -> ApiResult<()> {
    let mut g = app.lock();
    let rt = g
        .nodes
        .get_mut(id)
        .ok_or_else(|| ApiErr::not_found(format!("node {id}")))?;
    if rt.revoked {
        let hash = rt.token_hash.clone();
        g.nodes.remove(id);
        g.tokens.remove(&hash);
        g.store.delete_node(id)?;
        app.events.send(Event::NodeRemoved {
            node_id: id.to_string(),
        });
        return Ok(());
    }
    rt.revoked = true;
    rt.draining = false;
    rt.commands = vec![AgentCommand::Revoked];
    let row = crate::store::NodeRow {
        node: rt.node.clone(),
        token_hash: rt.token_hash.clone(),
        revoked: true,
        draining: false,
    };
    g.store.upsert_node(&row)?;
    let runs: Vec<String> = g
        .runs
        .values()
        .filter(|r| !r.run.state.finished() && r.member(id).is_some())
        .map(|r| r.run.id.clone())
        .collect();
    drop(g);
    for r in runs {
        let _ = change_members(
            app,
            &r,
            MembershipChange {
                add: vec![],
                remove: vec![id.to_string()],
            },
        );
    }
    let g = app.lock();
    g.emit_node(&app.events, id);
    g.activity(&app.events, "node_revoked", None, Some(id), json!({}));
    tracing::info!(node = id, "node revoked");
    Ok(())
}

/// Loads the runtime state of runs after a start: a run that was running
/// resumes at its last completed round (an open round is started again).
pub fn restore(app: &Arc<App>) {
    let mut g = app.lock();
    let ids: Vec<String> = g.runs.keys().cloned().collect();
    for id in ids {
        let last = g.store.last_round(&id).ok().flatten();
        let rt = g.runs.get_mut(&id).expect("listed");
        if let Some(rec) = last {
            for m in rec
                .members
                .iter()
                .filter(|m| m.outcome == MemberOutcome::Done && m.examples_per_sec > 0.0)
            {
                rt.speeds
                    .insert((m.node_id.clone(), m.engine), m.examples_per_sec);
            }
        }
        if rt.run.state == RunState::Running {
            tracing::info!(run = %id, round = rt.run.round, "resuming run");
        }
    }
}

#[cfg(test)]
#[path = "coord_tests.rs"]
mod tests;
