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
    AgentCommand, Checkpoint, EvalReport, Event, Member, MemberOutcome, MembershipChange,
    MetricPoint, Pending, RoundMember, RoundRecord, Run, RunState, Shard, WorkMetrics,
    WorkResultMeta, WorkUnit,
};

use crate::error::{ApiErr, ApiResult};
use crate::plan;
use crate::state::{App, Inner, Phase, RoundRt, RunRt, SharedApp, UnitRt, UnitStatus};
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
    }
}

/// Whether `node` can take a unit now: available and not holding one anywhere.
fn node_free(g: &Inner, node: &str) -> bool {
    g.nodes.get(node).is_some_and(|n| n.available()) && g.node_work(node).is_none()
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
        let min = rt.run.recipe.min_nodes.max(1) as usize;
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
                .filter(|n| node_free(g, n) && !in_other.contains(n.as_str()))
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
                .filter(|m| m.left_round.is_none() && node_free(g, &m.node_id))
                .count(),
        };
        if available < min {
            continue;
        }
        let rt = g.runs.get_mut(&id).expect("listed above");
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
        tracing::info!(run = %id, "run started");
        g.save_run(&id);
        g.emit_run(&app.events, &id);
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
                g.save_run(id);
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
fn settle_pending(run: &mut Run) {
    run.members.retain(|m| m.pending != Some(Pending::Join));
    let end = run.round + 1;
    for m in run.members.iter_mut() {
        if m.pending.take() == Some(Pending::Leave) {
            m.left_round = Some(end);
        }
    }
}

/// Applies pending membership changes and starts the next round when
/// enough members are available.
fn try_start_round(app: &App, g: &mut Inner, id: &str, now: i64) {
    let lease_ms = app.lease_ms();
    let Some(rt) = g.runs.get_mut(id) else { return };
    let r = rt.run.round + 1;
    if r > rt.run.recipe.rounds {
        rt.run.state = RunState::Completed;
        rt.run.finished_at.get_or_insert(now);
        settle_pending(&mut rt.run);
        g.save_run(id);
        g.emit_run(&app.events, id);
        return;
    }
    // Round boundary: joins and leaves take effect here.
    let mut changed = false;
    for m in rt.run.members.iter_mut() {
        match m.pending {
            Some(Pending::Join) => {
                m.pending = None;
                m.joined_round = r;
                changed = true;
            }
            Some(Pending::Leave) => {
                m.pending = None;
                m.left_round = Some(r);
                changed = true;
            }
            None => {}
        }
    }
    let mut candidates: Vec<String> = rt
        .run
        .members
        .iter()
        .filter(|m| m.left_round.is_none())
        .map(|m| m.node_id.clone())
        .collect();
    candidates.sort();
    candidates.dedup();
    let eligible: Vec<String> = candidates.into_iter().filter(|n| node_free(g, n)).collect();
    let rt = g.runs.get_mut(id).expect("checked above");
    let min = rt.run.recipe.min_nodes.max(1) as usize;
    if eligible.len() < min {
        if changed {
            g.save_run(id);
            g.emit_run(&app.events, id);
        }
        return;
    }
    let recipe = &rt.run.recipe;
    let speeds: Vec<Option<f64>> = eligible.iter().map(|n| rt.speeds.get(n).copied()).collect();
    let batches = plan::split_batch(recipe.global_batch, &speeds, recipe.balance);
    let n = eligible.len() as u32;
    let units = eligible
        .iter()
        .zip(batches)
        .enumerate()
        .map(|(i, (node, batch))| UnitRt {
            id: new_id("wk"),
            node_id: node.clone(),
            shard: Shard {
                index: i as u32,
                count: n,
            },
            batch,
            seed: app.engine.work_seed(recipe.seed, r, i as u32),
            status: UnitStatus::Assigned,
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
        g.save_run(id);
    }
    g.emit_run(&app.events, id);
    for node in &eligible {
        g.emit_node(&app.events, node);
    }
}

// ───────────────────────────── round close ─────────────────────────────

struct Closed {
    update_norm: f64,
    checkpoint_bytes: u64,
    eval: Option<EvalReport>,
}

async fn close_round(app: SharedApp, job: CloseJob) {
    let inputs = {
        let g = app.lock();
        g.runs
            .get(&job.run_id)
            .map(|rt| (rt.run.clone(), rt.extra.clone()))
    };
    let Some((run, extra)) = inputs else { return };
    let results: Vec<(std::path::PathBuf, u64)> = job
        .round
        .units
        .iter()
        .filter_map(|u| match &u.status {
            UnitStatus::Uploaded { meta, .. } => {
                Some((app.paths.work_result(&run.id, &u.id), meta.examples))
            }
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
    results: &[(std::path::PathBuf, u64)],
    eval: bool,
) -> Result<Closed, String> {
    let read = |p: &std::path::Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
    let global = read(&app.paths.checkpoint(&run.id, round - 1))?;
    let blobs: Vec<Vec<u8>> = results
        .iter()
        .map(|(p, _)| read(p))
        .collect::<Result<_, _>>()?;
    let weights = plan::outer_weights(&results.iter().map(|(_, e)| *e).collect::<Vec<_>>());
    let pairs: Vec<(&[u8], f64)> = blobs.iter().map(|b| b.as_slice()).zip(weights).collect();
    let outer_path = app.paths.outer(&run.id);
    let state = std::fs::read(&outer_path).ok();
    let step = app
        .engine
        .outer_step(&global, &pairs, &run.recipe.outer, state.as_deref())
        .map_err(|e| format!("outer step: {e}"))?;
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
    Ok(Closed {
        update_norm: step.update_norm,
        checkpoint_bytes: step.weights.len() as u64,
        eval,
    })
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

fn finish_close(app: &SharedApp, job: CloseJob, computed: Result<Closed, String>) {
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
        Ok(c) => c,
        Err(e) => {
            tracing::error!(run = id, round = r, "round close failed: {e}");
            rt.phase = Phase::Idle;
            rt.run.state = RunState::Failed;
            rt.run.finished_at = Some(now);
            rt.run.error = Some(e);
            g.save_run(id);
            g.emit_run(&app.events, id);
            return;
        }
    };
    let record = round_record(&job.round, now, closed.update_norm, closed.eval.clone());
    for m in record
        .members
        .iter()
        .filter(|m| m.outcome == MemberOutcome::Done)
    {
        rt.speeds.insert(m.node_id.clone(), m.examples_per_sec);
    }
    rt.run.round = r;
    rt.extra.failed_attempts = 0;
    if let Some(e) = &closed.eval {
        if plan::better(e, rt.run.best.as_ref()) {
            rt.run.best = Some(e.clone());
        }
        rt.run.last_eval = Some(e.clone());
    }
    if r >= rt.run.recipe.rounds && rt.run.state == RunState::Running {
        rt.run.state = RunState::Completed;
        rt.run.finished_at = Some(now);
        settle_pending(&mut rt.run);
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
    if let Some(e) = &record.eval {
        points.push(point(id, r, step, "eval/holdout_loss", e.holdout_loss, now));
        if let Some(a) = e.neighbor_accuracy {
            points.push(point(id, r, step, "eval/neighbor_accuracy", a, now));
        }
        if let Some(a) = e.accuracy {
            points.push(point(id, r, step, "eval/accuracy", a, now));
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
    let checkpoint = Checkpoint {
        round: r,
        created_at: now,
        bytes: closed.checkpoint_bytes,
        eval: closed.eval,
    };
    let res = g.store.transaction(|s| {
        s.insert_round(id, &record)?;
        s.insert_checkpoint(id, &checkpoint)?;
        s.insert_metrics(&mut points)?;
        let rounds: Vec<u32> = s.list_checkpoints(id)?.iter().map(|c| c.round).collect();
        for gone in plan::prune_checkpoints(&rounds, &keep) {
            s.delete_checkpoint(id, gone)?;
            let _ = std::fs::remove_file(app.paths.checkpoint(id, gone));
        }
        Ok(())
    });
    if let Err(e) = res {
        tracing::error!(run = id, "saving round {r}: {e}");
    }
    g.save_run(id);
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

pub fn round_record(round: &RoundRt, now: i64, norm: f64, eval: Option<EvalReport>) -> RoundRecord {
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
            RoundMember {
                node_id: u.node_id.clone(),
                outcome,
                examples,
                steps: meta.map(|m| m.steps).unwrap_or(0),
                batch: u.batch,
                final_loss: meta.map(|m| m.final_loss),
                duration_ms,
                upload_bytes: bytes,
                engine: meta
                    .map(|m| m.engine)
                    .unwrap_or(cav_studio_proto::EngineKind::Native),
                device: meta.and_then(|m| m.device.clone()),
                tokens_per_sec: None,
                examples_per_sec: if duration_ms > 0 {
                    examples as f64 * 1000.0 / duration_ms as f64
                } else {
                    0.0
                },
            }
        })
        .collect();
    let done: Vec<&RoundMember> = members
        .iter()
        .filter(|m| m.outcome == MemberOutcome::Done)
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
        engine: cav_studio_proto::EngineKind::Native,
        device: None,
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

pub fn control_run(app: &App, id: &str, action: Action) -> ApiResult<Run> {
    let now = now_ms();
    let mut g = app.lock();
    let rt = g
        .runs
        .get_mut(id)
        .ok_or_else(|| ApiErr::not_found(format!("run {id}")))?;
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
    g.save_run(id);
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
    let rt = g
        .runs
        .get_mut(id)
        .ok_or_else(|| ApiErr::not_found(format!("run {id}")))?;
    if matches!(
        rt.run.state,
        RunState::Completed | RunState::Failed | RunState::Stopped
    ) {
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
    g.save_run(id);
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
        .filter(|r| {
            !matches!(
                r.run.state,
                RunState::Completed | RunState::Failed | RunState::Stopped
            ) && r.member(id).is_some()
        })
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
                .filter(|m| m.outcome == MemberOutcome::Done)
            {
                rt.speeds.insert(m.node_id.clone(), m.examples_per_sec);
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
