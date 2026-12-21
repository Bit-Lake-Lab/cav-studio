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
            calibration: None,
            agent_version: "t".into(),
            engines: vec![],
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
        let (run, sig) = result_target(self.app(), node, work)?;
        assert_eq!(
            self.app()
                .engine
                .weights_signature(&encode(weights))
                .unwrap(),
            sig
        );
        write_atomic(&self.app().paths.work_result(&run, work), &encode(weights)).unwrap();
        let meta = WorkResultMeta {
            examples,
            steps: 4,
            final_loss: 0.5,
            duration_ms: 100,
            engine: cav_studio_proto::EngineKind::Native,
            device: None,
            tokens: None,
        };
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
