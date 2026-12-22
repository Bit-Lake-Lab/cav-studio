//! Coordinator tests without agents: the test plays the nodes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use cav_studio_proto::*;

use super::*;
use crate::toy::{ToyEngine, decode, encode};
use crate::{Config, Control};

struct Fixture {
    _dir: tempfile::TempDir,
    control: Control,
    dataset: Dataset,
}

impl Fixture {
    async fn new() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::new(dir.path().join("control"), "127.0.0.1:0".parse().unwrap());
        cfg.heartbeat_secs = 60;
        cfg.lease_secs = 1;
        cfg.tick_ms = 20;
        let control = crate::start(cfg, Arc::new(ToyEngine)).await.unwrap();
        let dataset = crate::data::create(
            &control.app,
            CreateDataset {
                name: "d".into(),
                kind: DatasetKind::Text,
                source: DatasetSource::Synthetic {
                    generator: "semantic_toy".into(),
                    records: 50,
                    seed: 1,
                },
            },
        )
        .await
        .unwrap();
        Fixture {
            _dir: dir,
            control,
            dataset,
        }
    }

    fn app(&self) -> &SharedApp {
        &self.control.app
    }

    async fn node(&self, name: &str) -> String {
        self.node_with(name, vec![], None).await
    }

    async fn node_with(
        &self,
        name: &str,
        engines: Vec<EngineInfo>,
        calibration: Option<Calibration>,
    ) -> String {
        let code = crate::nodes::create_code(self.app(), CreateEnrollCode::default()).unwrap();
        let req = EnrollRequest {
            code: code.enroll.code,
            name: name.into(),
            hardware: Hardware {
                os: "linux".into(),
                arch: "x86_64".into(),
                hostname: name.into(),
                cpus: 1,
                mem_total_bytes: 1,
                gpus: vec![],
                container: true,
            },
            calibration,
            agent_version: "t".into(),
            engines,
            labels: vec![],
        };
        crate::nodes::enroll(self.app(), req).await.unwrap().node_id
    }

    async fn run(&self, nodes: &[&str], f: impl FnOnce(&mut Recipe)) -> Run {
        let mut recipe = Recipe {
            rounds: 3,
            inner_steps: 4,
            global_batch: 10,
            warmup_rounds: 0,
            schedule: Schedule::Constant,
            outer: OuterOptimizer {
                lr: 1.0,
                momentum: 0.0,
                nesterov: false,
            },
            ..defaults::recipe(Task::EmbeddingSgns)
        };
        f(&mut recipe);
        crate::runs::create(
            self.app(),
            CreateRun {
                name: "r".into(),
                dataset_version: self.dataset.first.as_ref().unwrap().id.clone(),
                architecture: ArchitectureRef::Template { id: "toy".into() },
                recipe,
                nodes: NodeSelection {
                    ids: nodes.iter().map(|s| s.to_string()).collect(),
                    auto: false,
                    max: None,
                },
                parent: None,
                hypothesis: None,
            },
            crate::engine::Lang::En,
        )
        .await
        .unwrap()
    }

    fn get(&self, id: &str) -> Run {
        crate::runs::get(self.app(), id).unwrap()
    }

    async fn wait<T>(&self, what: &str, mut f: impl FnMut() -> Option<T>) -> T {
        let start = Instant::now();
        loop {
            tick_once(self.app());
            if let Some(v) = f() {
                return v;
            }
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "timed out: {what}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// The units of the open round: (node, work id, batch, shard index).
    fn units(&self, run: &str) -> Vec<(String, String, u32, u32)> {
        let g = self.app().lock();
        g.runs[run]
            .round()
            .map(|r| {
                r.units
                    .iter()
                    .map(|u| (u.node_id.clone(), u.id.clone(), u.batch, u.shard.index))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Uploads `weights` as `node`'s result for `work`.
    async fn upload(
        &self,
        node: &str,
        work: &str,
        weights: &[f32],
        examples: u64,
    ) -> ApiResult<()> {
        let meta = WorkResultMeta {
            examples,
            steps: 4,
            final_loss: 0.5,
            duration_ms: 100,
            engine: cav_studio_proto::EngineKind::Native,
            device: None,
            tokens: None,
            train_ms: None,
        };
        self.upload_meta(node, work, weights, meta).await
    }

    async fn upload_meta(
        &self,
        node: &str,
        work: &str,
        weights: &[f32],
        meta: WorkResultMeta,
    ) -> ApiResult<()> {
        let (run, sig) = result_target(self.app(), node, work)?;
        assert_eq!(
            self.app()
                .engine
                .weights_signature(&encode(weights))
                .unwrap(),
            sig
        );
        write_atomic(&self.app().paths.work_result(&run, work), &encode(weights)).unwrap();
        accept_result(self.app(), node, work, meta, 64)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_waits_for_min_nodes_free_members() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let b = f.node("b").await;
    crate::nodes::update(
        f.app(),
        &b,
        UpdateNode {
            drain: Some(true),
            ..Default::default()
        },
    )
    .unwrap();
    let run = f.run(&[&a, &b], |r| r.min_nodes = 2).await;
    for _ in 0..5 {
        tick_once(f.app());
    }
    assert_eq!(
        f.get(&run.id).state,
        RunState::Queued,
        "b is draining: only 1 of 2 free"
    );
    crate::nodes::update(
        f.app(),
        &b,
        UpdateNode {
            drain: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    let units = f
        .wait("round 1 with both", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2)
        })
        .await;
    assert_eq!(f.get(&run.id).state, RunState::Running);
    assert_eq!(
        units.iter().map(|u| u.2).sum::<u32>(),
        10,
        "global batch split"
    );
    let mut shards: Vec<u32> = units.iter().map(|u| u.3).collect();
    shards.sort();
    assert_eq!(shards, vec![0, 1]);
}

#[tokio::test(flavor = "multi_thread")]
async fn leases_are_reissued_renewed_and_lost() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let run = f.run(&[&a], |_| {}).await;
    let units = f
        .wait("round 1", || {
            Some(f.units(&run.id)).filter(|u| !u.is_empty())
        })
        .await;
    let unit = claim(f.app(), &a).expect("a unit for a");
    assert_eq!(unit.id, units[0].1);
    assert_eq!(unit.round, 1);
    assert_eq!(unit.batch, 10);
    assert_eq!(unit.global_step_base, 0);
    // An agent that restarted claims the same unit again.
    assert_eq!(claim(f.app(), &a).unwrap().id, unit.id);
    assert!(renew(f.app(), &a, &unit.id));
    assert!(
        !renew(f.app(), "someone-else", &unit.id),
        "only its node renews a unit"
    );
    // Silence past the lease: the unit times out and the round is retried.
    tokio::time::sleep(Duration::from_millis(1200)).await;
    let retried = f
        .wait("a new attempt of round 1", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 1 && u[0].1 != unit.id)
        })
        .await;
    assert!(!renew(f.app(), &a, &unit.id), "the old lease is gone");
    assert!(
        f.upload(&a, &unit.id, &[0.0; 16], 40).await.is_err(),
        "late result refused"
    );
    let fresh = claim(f.app(), &a).unwrap();
    assert_eq!(fresh.id, retried[0].1);
    assert_eq!(fresh.round, 1, "same round, new attempt");
    assert_eq!(f.get(&run.id).round, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_outer_step_weights_results_by_examples() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let b = f.node("b").await;
    let run = f.run(&[&a, &b], |r| r.rounds = 1).await;
    let units = f
        .wait("round 1", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2)
        })
        .await;
    let global = decode(&std::fs::read(f.app().paths.checkpoint(&run.id, 0)).unwrap()).unwrap();
    for (node, work, ..) in &units {
        claim(f.app(), node).unwrap();
        let (value, examples) = if node == &a { (1.0f32, 30) } else { (3.0, 10) };
        f.upload(node, work, &[value; 16], examples).await.unwrap();
    }
    let done = f
        .wait("round 1 closed", || {
            Some(f.get(&run.id)).filter(|r| r.round == 1)
        })
        .await;
    assert_eq!(done.state, RunState::Completed);
    // lr 1, no momentum: θ₁ = Σ wᵢ θᵢ with wᵢ = examplesᵢ / Σ examples.
    let theta = decode(&std::fs::read(f.app().paths.checkpoint(&run.id, 1)).unwrap()).unwrap();
    for (k, t) in theta.iter().enumerate() {
        assert!((t - 1.5).abs() < 1e-6, "θ[{k}] = {t} (θ₀ = {})", global[k]);
    }
    let rounds = f.app().lock().store.list_rounds(&run.id).unwrap();
    assert_eq!(rounds[0].members.len(), 2);
    assert!(
        rounds[0]
            .members
            .iter()
            .all(|m| m.outcome == MemberOutcome::Done)
    );
    assert_eq!(rounds[0].train_loss, Some(0.5));
    // The record says what each result weighed and how far it was from the mean.
    let member = |n: &str| rounds[0].members.iter().find(|m| m.node_id == n).unwrap();
    assert_eq!(member(&a).weight, Some(0.75));
    assert_eq!(member(&b).weight, Some(0.25));
    let norm = (16.0f64 * 1.5 * 1.5).sqrt();
    assert!((member(&a).drift.unwrap() - (16.0f64 * 0.25).sqrt() / norm).abs() < 1e-9);
    assert!((member(&b).drift.unwrap() - (16.0f64 * 2.25).sqrt() / norm).abs() < 1e-9);
    assert!(rounds[0].members.iter().all(|m| m.rejected.is_none()));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_result_that_moved_too_far_is_left_out_of_the_round() {
    let f = Fixture::new().await;
    let mut nodes = Vec::new();
    for n in ["a", "b", "c", "d"] {
        nodes.push(f.node(n).await);
    }
    let refs: Vec<&str> = nodes.iter().map(String::as_str).collect();
    let run = f
        .run(&refs, |r| {
            r.rounds = 1;
            r.aggregation.max_distance_ratio = 3.0;
            r.aggregation.max_weight = Some(0.5);
        })
        .await;
    let units = f
        .wait("round 1", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 4)
        })
        .await;
    let global = decode(&std::fs::read(f.app().paths.checkpoint(&run.id, 0)).unwrap()).unwrap();
    let bad = units[3].0.clone();
    for (i, (node, work, ..)) in units.iter().enumerate() {
        claim(f.app(), node).unwrap();
        // Three results a short way from the start, one a hundred times
        // further that says it saw a thousand times more.
        let (step, examples) = if node == &bad {
            (-10.0f32, 10_000)
        } else {
            (0.1 * (i as f32 + 1.0), 10)
        };
        let w: Vec<f32> = global.iter().map(|g| g + step).collect();
        f.upload(node, work, &w, examples).await.unwrap();
    }
    let done = f
        .wait("round 1 closed", || {
            Some(f.get(&run.id)).filter(|r| r.round == 1)
        })
        .await;
    assert_eq!(done.state, RunState::Completed);
    let theta = decode(&std::fs::read(f.app().paths.checkpoint(&run.id, 1)).unwrap()).unwrap();
    for (t, g) in theta.iter().zip(&global) {
        assert!((t - (g + 0.2)).abs() < 1e-5, "the mean of the three: {t}");
    }
    let rounds = f.app().lock().store.list_rounds(&run.id).unwrap();
    for m in &rounds[0].members {
        if m.node_id == bad {
            assert_eq!(m.rejected, Some(Rejection::TooFar));
            assert_eq!((m.weight, m.drift), (Some(0.0), None));
            assert_eq!(m.outcome, MemberOutcome::Done);
        } else {
            assert_eq!(m.rejected, None);
            assert!((m.weight.unwrap() - 1.0 / 3.0).abs() < 1e-12);
            assert!(m.drift.unwrap() > 0.0);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_round_under_the_quorum_is_run_again_and_then_the_run_stops() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let b = f.node("b").await;
    let run = f
        .run(&[&a, &b], |r| {
            r.rounds = 2;
            r.round_timeout_secs = 1;
            r.aggregation.quorum = 2;
        })
        .await;
    let start = std::fs::read(f.app().paths.checkpoint(&run.id, 0)).unwrap();
    // Round 1, three times over: only a reports, b lets the round time out.
    let mut seen = Vec::new();
    for attempt in 1..=MAX_FAILED_ATTEMPTS {
        let units = f
            .wait("a new attempt of round 1", || {
                Some(f.units(&run.id))
                    .filter(|u| u.len() == 2 && u.iter().all(|x| !seen.contains(&x.1)))
            })
            .await;
        seen.extend(units.iter().map(|u| u.1.clone()));
        let (_, wa, ..) = units.iter().find(|u| u.0 == a).unwrap().clone();
        claim(f.app(), &a).unwrap();
        f.upload(&a, &wa, &[1.0; 16], 10).await.unwrap();
        if attempt < MAX_FAILED_ATTEMPTS {
            assert_eq!(f.get(&run.id).state, RunState::Running);
        }
    }
    let failed = f
        .wait("the run stops", || {
            Some(f.get(&run.id)).filter(|r| r.state == RunState::Failed)
        })
        .await;
    assert_eq!(failed.round, 0, "no round was published");
    let error = failed.error.unwrap();
    assert!(
        error.contains("1 usable results") && error.contains("quorum is 2"),
        "{error}"
    );
    // Every short round is a line of the activity feed, the last one too.
    let mut raw = std::collections::HashMap::new();
    raw.insert("kind".to_string(), "round_short".to_string());
    let short = crate::lists::activity(f.app(), &crate::page::ListParams::new(raw).unwrap())
        .unwrap()
        .items;
    assert_eq!(short.len(), MAX_FAILED_ATTEMPTS as usize);
    let mut attempts: Vec<(u64, bool)> = short
        .iter()
        .map(|i| {
            assert_eq!(i.run_id.as_deref(), Some(run.id.as_str()));
            assert_eq!(
                (&i.data["round"], &i.data["usable"]),
                (&json!(1), &json!(1))
            );
            assert_eq!(i.data["quorum"], json!(2));
            (
                i.data["attempt"].as_u64().unwrap(),
                i.data["retrying"].as_bool().unwrap(),
            )
        })
        .collect();
    attempts.sort();
    assert_eq!(attempts, vec![(1, true), (2, true), (3, false)]);
    assert!(
        f.app()
            .lock()
            .store
            .list_rounds(&run.id)
            .unwrap()
            .is_empty()
    );
    assert!(!f.app().paths.checkpoint(&run.id, 1).exists());
    assert_eq!(
        std::fs::read(f.app().paths.checkpoint(&run.id, 0)).unwrap(),
        start
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_round_does_not_start_with_fewer_members_than_its_aggregation_needs() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let b = f.node("b").await;
    // min_nodes is 1, but two results could never be a quorum of 3 nor
    // survive a trimmed mean that drops one from each end.
    let quorum = f.run(&[&a, &b], |r| r.aggregation.quorum = 3).await;
    let trimmed = f
        .run(&[&a, &b], |r| {
            r.aggregation.rule = CombineRule::TrimmedMean { trim: 1 };
        })
        .await;
    for _ in 0..5 {
        tick_once(f.app());
    }
    for run in [&quorum, &trimmed] {
        assert_eq!(f.get(&run.id).state, RunState::Queued);
        assert!(f.units(&run.id).is_empty(), "nobody was given work");
    }
    // A third member makes the first of them possible.
    let c = f.node("c").await;
    let three = f.run(&[&a, &b, &c], |r| r.aggregation.quorum = 3).await;
    let units = f
        .wait("round 1 with three", || {
            Some(f.units(&three.id)).filter(|u| u.len() == 3)
        })
        .await;
    assert_eq!(units.len(), 3);
}

#[test]
fn a_short_round_names_what_it_fell_short_of() {
    let mut a = Aggregation {
        quorum: 2,
        ..Default::default()
    };
    assert_eq!(
        short_round_text(4, 1, &a),
        "round 4: 1 usable results, the recipe's quorum is 2"
    );
    a.rule = CombineRule::TrimmedMean { trim: 2 };
    // Under the quorum it is the quorum; over it, the trim.
    assert!(short_round_text(4, 1, &a).contains("quorum is 2"));
    assert_eq!(
        short_round_text(4, 4, &a),
        "round 4: 4 usable results, a trimmed mean that drops 2 from each end needs at least 5"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_round_that_meets_the_quorum_after_a_short_one_goes_on() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let b = f.node("b").await;
    let run = f
        .run(&[&a, &b], |r| {
            r.rounds = 1;
            r.round_timeout_secs = 1;
            r.aggregation.quorum = 2;
        })
        .await;
    let first = f
        .wait("round 1", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2)
        })
        .await;
    let (_, wa, ..) = first.iter().find(|u| u.0 == a).unwrap().clone();
    claim(f.app(), &a).unwrap();
    f.upload(&a, &wa, &[1.0; 16], 10).await.unwrap();
    let again = f
        .wait("round 1 again", || {
            Some(f.units(&run.id))
                .filter(|u| u.len() == 2 && u.iter().all(|x| first.iter().all(|y| y.1 != x.1)))
        })
        .await;
    for (node, work, ..) in &again {
        claim(f.app(), node).unwrap();
        f.upload(node, work, &[2.0; 16], 10).await.unwrap();
    }
    let done = f
        .wait("round 1 closed", || {
            Some(f.get(&run.id)).filter(|r| r.round == 1)
        })
        .await;
    assert_eq!(done.state, RunState::Completed);
    let theta = decode(&std::fs::read(f.app().paths.checkpoint(&run.id, 1)).unwrap()).unwrap();
    assert!(theta.iter().all(|t| (t - 2.0).abs() < 1e-6), "{theta:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn bad_aggregation_settings_are_refused_when_the_run_is_created() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    for (bad, what) in [
        (
            Aggregation {
                max_weight: Some(1.5),
                ..Aggregation::default()
            },
            "max_weight",
        ),
        (
            Aggregation {
                max_distance_ratio: -1.0,
                ..Aggregation::default()
            },
            "max_distance_ratio",
        ),
        (
            Aggregation {
                rule: CombineRule::TrimmedMean { trim: 0 },
                ..Aggregation::default()
            },
            "trim",
        ),
    ] {
        let mut recipe = defaults::recipe(Task::EmbeddingSgns);
        recipe.aggregation = bad;
        let e = crate::runs::create(
            f.app(),
            CreateRun {
                name: "r".into(),
                dataset_version: f.dataset.first.as_ref().unwrap().id.clone(),
                architecture: ArchitectureRef::Template { id: "toy".into() },
                recipe,
                nodes: NodeSelection {
                    ids: vec![a.clone()],
                    auto: false,
                    max: None,
                },
                parent: None,
                hypothesis: None,
            },
            crate::engine::Lang::En,
        )
        .await
        .unwrap_err();
        assert!(e.message.contains(what), "{}", e.message);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_round_timeout_closes_with_whoever_reported() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let b = f.node("b").await;
    let run = f
        .run(&[&a, &b], |r| {
            r.rounds = 1;
            r.round_timeout_secs = 1;
        })
        .await;
    let units = f
        .wait("round 1", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2)
        })
        .await;
    let (_, wa, ..) = units.iter().find(|u| u.0 == a).unwrap().clone();
    let (_, wb, ..) = units.iter().find(|u| u.0 == b).unwrap().clone();
    claim(f.app(), &a).unwrap();
    claim(f.app(), &b).unwrap();
    f.upload(&a, &wa, &[1.0; 16], 10).await.unwrap();
    // b keeps its lease alive but never finishes.
    let keep_alive = {
        let app = f.app().clone();
        let (b, wb) = (b.clone(), wb.clone());
        tokio::spawn(async move {
            while renew(&app, &b, &wb) {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        })
    };
    let done = f
        .wait("round 1 closed by the timeout", || {
            Some(f.get(&run.id)).filter(|r| r.round == 1)
        })
        .await;
    keep_alive.await.unwrap();
    assert_eq!(done.state, RunState::Completed);
    let rounds = f.app().lock().store.list_rounds(&run.id).unwrap();
    let outcome = |n: &str| {
        rounds[0]
            .members
            .iter()
            .find(|m| m.node_id == n)
            .unwrap()
            .outcome
    };
    assert_eq!(outcome(&a), MemberOutcome::Done);
    assert_eq!(outcome(&b), MemberOutcome::Timeout);
    assert!(!renew(f.app(), &b, &wb), "keep_going=false after the close");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_removed_member_is_dropped_and_leaves_at_the_boundary() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let b = f.node("b").await;
    let run = f.run(&[&a, &b], |r| r.rounds = 2).await;
    let units = f
        .wait("round 1", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2)
        })
        .await;
    for (n, ..) in &units {
        claim(f.app(), n).unwrap();
    }
    let changed = change_members(
        f.app(),
        &run.id,
        MembershipChange {
            add: vec![],
            remove: vec![b.clone()],
        },
    )
    .unwrap();
    assert!(
        changed
            .members
            .iter()
            .any(|m| m.node_id == b && m.pending == Some(Pending::Leave))
    );
    let wb = units.iter().find(|u| u.0 == b).unwrap().1.clone();
    assert!(
        !renew(f.app(), &b, &wb),
        "the removed member is told to stop"
    );
    let wa = units.iter().find(|u| u.0 == a).unwrap().1.clone();
    f.upload(&a, &wa, &[0.5; 16], 10).await.unwrap();
    f.wait("round 1 closed", || {
        Some(f.get(&run.id)).filter(|r| r.round == 1)
    })
    .await;
    let rounds = f.app().lock().store.list_rounds(&run.id).unwrap();
    assert_eq!(
        rounds[0]
            .members
            .iter()
            .find(|m| m.node_id == b)
            .unwrap()
            .outcome,
        MemberOutcome::Dropped
    );
    // Round 2 starts with a alone and the full batch; b's membership ended there.
    let units2 = f
        .wait("round 2", || {
            Some(f.units(&run.id)).filter(|u| !u.is_empty())
        })
        .await;
    assert_eq!(units2.len(), 1);
    assert_eq!(units2[0].0, a);
    assert_eq!(units2[0].2, 10);
    let run2 = f.get(&run.id);
    let mb = run2.members.iter().find(|m| m.node_id == b).unwrap();
    assert_eq!(mb.left_round, Some(2));
    assert_eq!(mb.pending, None);
    // Added back while round 2 is open: a new stint from round 3.
    let changed = change_members(
        f.app(),
        &run.id,
        MembershipChange {
            add: vec![b.clone()],
            remove: vec![],
        },
    )
    .unwrap();
    let stints: Vec<_> = changed.members.iter().filter(|m| m.node_id == b).collect();
    assert_eq!(stints.len(), 2);
    assert_eq!(stints[1].joined_round, 3);
    assert_eq!(stints[1].pending, Some(Pending::Join));
    // The run ends after round 2: the join that never happened is dropped.
    f.upload(&a, &units2[0].1, &[0.5; 16], 10).await.unwrap();
    let done = f
        .wait("completed", || {
            Some(f.get(&run.id)).filter(|r| r.state == RunState::Completed)
        })
        .await;
    assert_eq!(done.members.iter().filter(|m| m.node_id == b).count(), 1);
    assert!(done.members.iter().all(|m| m.pending.is_none()));
}

fn cuda(tflops: f64) -> EngineInfo {
    EngineInfo {
        kind: EngineKind::Pytorch,
        version: "torch 2.9.0+cu128".into(),
        devices: vec![
            Device {
                kind: DeviceKind::Cpu,
                id: "cpu".into(),
                name: "CPU".into(),
                mem_bytes: None,
                tflops: Some(0.2),
            },
            Device {
                kind: DeviceKind::Cuda,
                id: "cuda:0".into(),
                name: "RTX".into(),
                mem_bytes: Some(12 << 30),
                tflops: Some(tflops),
            },
        ],
    }
}

fn calibration(cpu_gflops: f64) -> Calibration {
    Calibration {
        cpu_gflops,
        accelerator_tflops: None,
        download_mbps: None,
        latency_ms: None,
        measured_at: 0,
    }
}

fn result(examples: u64, duration_ms: u64, engine: EngineKind, device: &str) -> WorkResultMeta {
    WorkResultMeta {
        examples,
        steps: 4,
        final_loss: 0.5,
        duration_ms,
        engine,
        device: Some(device.into()),
        tokens: None,
        train_ms: None,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn members_train_with_their_engine_and_share_the_batch_by_speed() {
    let f = Fixture::new().await;
    // a: CPU only (native). b: PyTorch on a GPU about 300× a's CPU.
    let a = f.node_with("a", vec![], Some(calibration(100.0))).await;
    let b = f
        .node_with("b", vec![cuda(30.0)], Some(calibration(100.0)))
        .await;
    assert_eq!(
        crate::nodes::get(f.app(), &a).unwrap().engines[0].kind,
        EngineKind::Native,
        "v1-style agents get the native engine"
    );
    let run = f
        .run(&[&a, &b], |r| {
            r.rounds = 2;
            r.global_batch = 40;
            r.balance = Balance::BySpeed;
        })
        .await;
    let units = f
        .wait("round 1", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2)
        })
        .await;
    // The first split follows the priors: the GPU takes almost everything.
    let batch = |n: &str, u: &[(String, String, u32, u32)]| u.iter().find(|x| x.0 == n).unwrap().2;
    assert_eq!(batch(&a, &units), 1);
    assert_eq!(batch(&b, &units), 39);
    let ua = claim(f.app(), &a).unwrap();
    let ub = claim(f.app(), &b).unwrap();
    assert_eq!(
        (ua.engine, ua.device.as_deref()),
        (EngineKind::Native, Some("cpu"))
    );
    assert_eq!(
        (ub.engine, ub.device.as_deref()),
        (EngineKind::Pytorch, Some("cuda:0"))
    );
    // Measured: a 2 examples/s, b 78 examples/s.
    f.upload_meta(
        &a,
        &ua.id,
        &[1.0; 16],
        result(1, 500, EngineKind::Native, "cpu"),
    )
    .await
    .unwrap();
    f.upload_meta(
        &b,
        &ub.id,
        &[1.0; 16],
        result(39, 500, EngineKind::Pytorch, "cuda:0"),
    )
    .await
    .unwrap();
    let units2 = f
        .wait("round 2", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2 && u[0].1 != ua.id && u[1].1 != ua.id)
        })
        .await;
    assert_eq!(batch(&a, &units2), 1);
    assert_eq!(batch(&b, &units2), 39);
    let rounds = f.app().lock().store.list_rounds(&run.id).unwrap();
    let mb = rounds[0].members.iter().find(|m| m.node_id == b).unwrap();
    assert_eq!(mb.engine, EngineKind::Pytorch);
    assert_eq!(mb.device.as_deref(), Some("cuda:0"));
    assert!((mb.examples_per_sec - 78.0).abs() < 1e-9);
    assert_eq!(mb.tokens_per_sec, None, "not a language model");
}

#[tokio::test(flavor = "multi_thread")]
async fn by_speed_follows_the_time_of_the_steps_not_of_the_unit() {
    let f = Fixture::new().await;
    let a = f.node_with("a", vec![], Some(calibration(100.0))).await;
    let b = f.node_with("b", vec![], Some(calibration(100.0))).await;
    let run = f
        .run(&[&a, &b], |r| {
            r.rounds = 2;
            r.global_batch = 40;
            r.balance = Balance::BySpeed;
        })
        .await;
    let units = f
        .wait("round 1", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2)
        })
        .await;
    let batch = |n: &str, u: &[(String, String, u32, u32)]| u.iter().find(|x| x.0 == n).unwrap().2;
    assert_eq!((batch(&a, &units), batch(&b, &units)), (20, 20));
    let ua = claim(f.app(), &a).unwrap();
    let ub = claim(f.app(), &b).unwrap();
    // a spent 3 s starting its engine and 1 s on its steps: 20 examples/s.
    // b (an agent that does not say) took 2 s in all: 10 examples/s.
    let mut ra = result(20, 4000, EngineKind::Native, "cpu");
    ra.train_ms = Some(1000);
    f.upload_meta(&a, &ua.id, &[1.0; 16], ra).await.unwrap();
    f.upload_meta(
        &b,
        &ub.id,
        &[1.0; 16],
        result(20, 2000, EngineKind::Native, "cpu"),
    )
    .await
    .unwrap();
    let units2 = f
        .wait("round 2", || {
            Some(f.units(&run.id)).filter(|u| u.len() == 2 && u[0].1 != ua.id && u[1].1 != ua.id)
        })
        .await;
    assert_eq!((batch(&a, &units2), batch(&b, &units2)), (27, 13));
    let rounds = f.app().lock().store.list_rounds(&run.id).unwrap();
    let ma = rounds[0].members.iter().find(|m| m.node_id == a).unwrap();
    assert_eq!((ma.duration_ms, ma.train_ms), (4000, Some(1000)));
    assert!((ma.examples_per_sec - 20.0).abs() < 1e-9);
    let mb = rounds[0].members.iter().find(|m| m.node_id == b).unwrap();
    assert_eq!((mb.duration_ms, mb.train_ms), (2000, None));
    assert!((mb.examples_per_sec - 10.0).abs() < 1e-9);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_pytorch_recipe_waits_for_a_node_with_pytorch() {
    let f = Fixture::new().await;
    let a = f.node("a").await;
    let run = f.run(&[&a], |r| r.engine = EngineChoice::Pytorch).await;
    let waiting = f
        .wait("the reason to wait", || {
            Some(f.get(&run.id)).filter(|r| r.error.is_some())
        })
        .await;
    assert_eq!(waiting.state, RunState::Queued);
    assert!(
        waiting
            .error
            .as_deref()
            .unwrap()
            .contains("no PyTorch engine"),
        "{:?}",
        waiting.error
    );
    // The agent installs PyTorch (CPU only) and says so.
    crate::nodes::set_engines(
        f.app(),
        &a,
        AgentEngines {
            engines: vec![EngineInfo {
                kind: EngineKind::Pytorch,
                version: "torch 2.9.0".into(),
                devices: vec![Device {
                    kind: DeviceKind::Cpu,
                    id: "cpu".into(),
                    name: "CPU".into(),
                    mem_bytes: None,
                    tflops: None,
                }],
            }],
            calibration: None,
        },
    );
    f.wait("round 1", || {
        Some(f.units(&run.id)).filter(|u| !u.is_empty())
    })
    .await;
    let unit = claim(f.app(), &a).unwrap();
    assert_eq!(
        (unit.engine, unit.device.as_deref()),
        (EngineKind::Pytorch, Some("cpu"))
    );
    let r = f.get(&run.id);
    assert_eq!(r.state, RunState::Running);
    assert_eq!(r.error, None, "the reason to wait is cleared");
    let node = crate::nodes::get(f.app(), &a).unwrap();
    assert_eq!(
        node.engines.iter().map(|e| e.kind).collect::<Vec<_>>(),
        vec![EngineKind::Native, EngineKind::Pytorch]
    );
}
