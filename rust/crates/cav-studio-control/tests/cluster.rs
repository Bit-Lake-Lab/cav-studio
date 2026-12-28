//! Control + in-process agents with the toy trainer: whole runs, elastic
//! membership, a node lost mid-round, a control restart, enrollment, revoke.

mod common;

use std::time::Duration;

use std::sync::Arc;

use cav_studio_agent::toy::ToyTrainer;
use cav_studio_agent::{Exit, Trainer};
use cav_studio_proto::*;
use common::*;
use futures_util::StreamExt;
use reqwest::{Method, StatusCode};

const T: Duration = Duration::from_secs(60);

fn toy(step_ms: u64) -> Arc<dyn Trainer> {
    Arc::new(ToyTrainer {
        step_delay: Duration::from_millis(step_ms),
        fail: None,
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn full_run_with_two_agents() {
    let h = Harness::start().await;
    // Watch the event stream from the start.
    let sse = h
        .http
        .get(h.path("/v1/events"))
        .bearer_auth(&h.token)
        .send()
        .await
        .unwrap();
    assert_eq!(sse.status(), StatusCode::OK);
    let events = tokio::spawn(async move {
        let mut seen = std::collections::BTreeSet::new();
        let mut stream = sse.bytes_stream();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        while let Ok(Some(Ok(chunk))) = tokio::time::timeout_at(deadline, stream.next()).await {
            for line in String::from_utf8_lossy(&chunk).lines() {
                if let Some(kind) = line.strip_prefix("event: ") {
                    seen.insert(kind.to_string());
                }
            }
            if [
                "node_updated",
                "run_updated",
                "round_completed",
                "metrics",
                "enroll_code_used",
            ]
            .iter()
            .all(|k| seen.contains(*k))
            {
                break;
            }
        }
        seen
    });

    let a = h.spawn_agent("a", toy(2)).await;
    let b = h.spawn_agent("b", toy(2)).await;
    h.wait_online(&[&a.node_id, &b.node_id]).await;
    let ds = h.toy_dataset().await;
    assert!(ds.first.as_ref().unwrap().has_categories);
    let run = h
        .create_run(&ds, toy_recipe(6, 10), ids(&[&a.node_id, &b.node_id]))
        .await;
    assert_eq!(run.state, RunState::Queued);
    let run = h.wait_state(&run.id, RunState::Completed, T).await;
    assert_eq!(run.round, 6);

    let rounds = h.rounds(&run.id).await;
    assert_eq!(
        rounds.iter().map(|r| r.round).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5, 6]
    );
    for r in &rounds {
        assert_eq!(r.members.len(), 2, "round {}", r.round);
        assert!(r.members.iter().all(|m| m.outcome == MemberOutcome::Done));
        assert_eq!(
            r.members.iter().map(|m| m.batch).sum::<u32>(),
            64,
            "global batch is kept"
        );
        assert!(r.eval.is_some());
        assert!(r.outer_update_norm > 0.0);
    }
    let first = rounds[0].eval.as_ref().unwrap().holdout_loss;
    let last = run.last_eval.as_ref().unwrap().holdout_loss;
    assert!(last < first * 0.5, "the toy converges: {first} → {last}");
    assert!(run.best.is_some());

    // Per-node metrics.
    for node in [&a.node_id, &b.node_id] {
        let page: MetricsPage = h
            .get(&format!(
                "/v1/runs/{}/metrics?names=train/loss&node={node}",
                run.id
            ))
            .await;
        assert_eq!(page.points.len(), 60, "every step of every round");
        assert!(
            page.points
                .iter()
                .all(|p| p.node_id.as_deref() == Some(node.as_str()))
        );
        assert_eq!(page.points.last().unwrap().step, 60);
    }
    let all: MetricsPage = h.get(&format!("/v1/runs/{}/metrics", run.id)).await;
    let newer: MetricsPage = h
        .get(&format!(
            "/v1/runs/{}/metrics?since={}",
            run.id, all.next_seq
        ))
        .await;
    assert!(newer.points.is_empty());
    let evals: MetricsPage = h
        .get(&format!(
            "/v1/runs/{}/metrics?names=eval/neighbor_accuracy",
            run.id
        ))
        .await;
    assert_eq!(evals.points.len(), 6);

    // Checkpoints, promotion, inference, export.
    let ckpts: Vec<Checkpoint> = h
        .all(&format!("/v1/runs/{}/checkpoints?sort=round", run.id))
        .await;
    assert_eq!(
        ckpts.iter().map(|c| c.round).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5, 6]
    );
    let promoted: Run = h
        .post(
            &format!("/v1/runs/{}/promote", run.id),
            Promote { round: None },
        )
        .await;
    assert_eq!(promoted.champion, Some(run.best.as_ref().unwrap().round));
    let inf: InferResponse = h
        .post(
            &format!("/v1/runs/{}/infer", run.id),
            serde_json::json!({"op": "neighbors", "query": "cat", "k": 3}),
        )
        .await;
    assert!(matches!(inf, InferResponse::Neighbors { items, .. } if items.len() == 3));
    let (status, zip_bytes) = h
        .send(Method::GET, &format!("/v1/runs/{}/export", run.id), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(zip_bytes)).unwrap();
    let mut names: Vec<String> = (0..zip.len())
        .map(|i| zip.by_index(i).unwrap().name().unwrap().to_string())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "architecture.json",
            "embeddings.tsv",
            "metadata.tsv",
            "model.safetensors",
            "recipe.json",
            "vocab.json"
        ]
    );

    // Each agent kept its inner state across the 6 rounds (toy counter = steps).
    for agent in [&a, &b] {
        let state =
            std::fs::read(agent.data_dir.join("state").join(format!("{}.bin", run.id))).unwrap();
        assert_eq!(u32::from_le_bytes(state[..4].try_into().unwrap()), 6);
        assert_eq!(u64::from_le_bytes(state[4..12].try_into().unwrap()), 60);
    }

    let seen = events.await.unwrap();
    for k in [
        "node_updated",
        "run_updated",
        "round_completed",
        "metrics",
        "enroll_code_used",
    ] {
        assert!(seen.contains(k), "event {k} seen: {seen:?}");
    }
    // A finished run can be deleted; a dataset in use cannot.
    let (s, _) = h
        .send(Method::DELETE, &format!("/v1/datasets/{}", ds.id), None)
        .await;
    assert_eq!(s, StatusCode::CONFLICT);
    let (s, _) = h
        .send(Method::DELETE, &format!("/v1/runs/{}", run.id), None)
        .await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    let (s, _) = h
        .send(Method::DELETE, &format!("/v1/datasets/{}", ds.id), None)
        .await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    assert_eq!(a.stop().await.unwrap(), Exit::Shutdown);
    assert_eq!(b.stop().await.unwrap(), Exit::Shutdown);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn membership_changes_at_round_boundaries() {
    let h = Harness::start().await;
    let a = h.spawn_agent("a", toy(10)).await;
    let b = h.spawn_agent("b", toy(10)).await;
    h.wait_online(&[&a.node_id, &b.node_id]).await;
    let ds = h.toy_dataset().await;
    let run = h
        .create_run(&ds, toy_recipe(9, 10), ids(&[&a.node_id]))
        .await;

    h.wait_round(&run.id, 2, T).await;
    let changed: Run = h
        .put(
            &format!("/v1/runs/{}/members", run.id),
            MembershipChange {
                add: vec![b.node_id.clone()],
                remove: vec![],
            },
        )
        .await;
    let pending = changed
        .members
        .iter()
        .find(|m| m.node_id == b.node_id)
        .unwrap();
    assert_eq!(
        pending.pending,
        Some(Pending::Join),
        "joins wait for the boundary"
    );

    // Wait until B has trained in a round, then remove A.
    h.wait("a round with both members", T, || async {
        h.rounds(&run.id)
            .await
            .iter()
            .any(|r| r.members.len() == 2)
            .then_some(())
    })
    .await;
    let removed: Run = h
        .put(
            &format!("/v1/runs/{}/members", run.id),
            MembershipChange {
                add: vec![],
                remove: vec![a.node_id.clone()],
            },
        )
        .await;
    assert_eq!(
        removed
            .members
            .iter()
            .find(|m| m.node_id == a.node_id && m.left_round.is_none())
            .unwrap()
            .pending,
        Some(Pending::Leave)
    );
    let run = h.wait_state(&run.id, RunState::Completed, T).await;
    let rounds = h.rounds(&run.id).await;
    assert_eq!(rounds.len(), 9);
    fn who(r: &RoundRecord) -> Vec<&str> {
        let mut v: Vec<&str> = r
            .members
            .iter()
            .filter(|m| m.outcome == MemberOutcome::Done)
            .map(|m| m.node_id.as_str())
            .collect();
        v.sort();
        v
    }
    let mut both = [a.node_id.as_str(), b.node_id.as_str()];
    both.sort();
    assert_eq!(who(&rounds[0]), vec![a.node_id.as_str()]);
    assert_eq!(who(&rounds[1]), vec![a.node_id.as_str()]);
    assert!(
        rounds.iter().any(|r| who(r) == both.to_vec()),
        "a round with A and B"
    );
    assert_eq!(
        who(rounds.last().unwrap()),
        vec![b.node_id.as_str()],
        "A left"
    );
    for r in &rounds {
        // The global batch is split among whoever is in the round.
        let total: u32 = r.members.iter().map(|m| m.batch).sum();
        assert_eq!(total, 64, "round {}", r.round);
    }
    let ma = run.members.iter().find(|m| m.node_id == a.node_id).unwrap();
    let mb = run.members.iter().find(|m| m.node_id == b.node_id).unwrap();
    assert_eq!(ma.joined_round, 1);
    assert!(ma.left_round.is_some());
    assert!(
        mb.joined_round >= 3,
        "B joined at a boundary after round 2: {}",
        mb.joined_round
    );
    // A's last round is before its left_round; B's first round is its joined_round.
    let a_last = rounds
        .iter()
        .filter(|r| who(r).contains(&a.node_id.as_str()))
        .map(|r| r.round)
        .max()
        .unwrap();
    assert!(a_last < ma.left_round.unwrap());
    let b_first = rounds
        .iter()
        .filter(|r| r.members.iter().any(|m| m.node_id == b.node_id))
        .map(|r| r.round)
        .min()
        .unwrap();
    assert_eq!(b_first, mb.joined_round);
    a.stop().await.unwrap();
    b.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_lost_mid_round_does_not_block_the_run() {
    let h = Harness::start().await;
    let a = h.spawn_agent("a", toy(40)).await;
    let b = h.spawn_agent("b", toy(40)).await;
    h.wait_online(&[&a.node_id, &b.node_id]).await;
    let ds = h.toy_dataset().await;
    let run = h
        .create_run(&ds, toy_recipe(4, 25), ids(&[&a.node_id, &b.node_id]))
        .await;
    h.wait_round(&run.id, 1, T).await;
    // Kill B while it holds a unit of round 2.
    h.wait("B working on round 2", T, || async {
        let n = h.node(&b.node_id).await;
        n.work.filter(|w| w.round == 2).map(|_| ())
    })
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    b.kill();

    let run = h.wait_state(&run.id, RunState::Completed, T).await;
    let rounds = h.rounds(&run.id).await;
    let r2 = &rounds[1];
    let mb = r2.members.iter().find(|m| m.node_id == b.node_id).unwrap();
    let ma = r2.members.iter().find(|m| m.node_id == a.node_id).unwrap();
    assert_eq!(mb.outcome, MemberOutcome::Timeout, "B's lease broke");
    assert_eq!(ma.outcome, MemberOutcome::Done);
    for r in &rounds[2..] {
        // The round right after may still have offered B a unit before its
        // heartbeats were missed; it timed out there too.
        let a_done = r
            .members
            .iter()
            .any(|m| m.node_id == a.node_id && m.outcome == MemberOutcome::Done);
        assert!(a_done, "round {}", r.round);
        assert!(
            r.members
                .iter()
                .filter(|m| m.node_id == b.node_id)
                .all(|m| m.outcome == MemberOutcome::Timeout)
        );
    }
    let last = rounds.last().unwrap();
    assert_eq!(
        last.members.len(),
        1,
        "B is offline, the run goes on with A alone"
    );
    assert_eq!(last.members[0].batch, 64);
    assert_eq!(h.node(&b.node_id).await.state, NodeState::Offline);
    assert!(
        run.members
            .iter()
            .any(|m| m.node_id == b.node_id && m.left_round.is_none()),
        "B stays a member"
    );
    a.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_control_restart_resumes_the_run() {
    let mut h = Harness::start().await;
    let a = h.spawn_agent("a", toy(5)).await;
    let b = h.spawn_agent("b", toy(5)).await;
    h.wait_online(&[&a.node_id, &b.node_id]).await;
    let ds = h.toy_dataset().await;
    let run = h
        .create_run(&ds, toy_recipe(8, 20), ids(&[&a.node_id, &b.node_id]))
        .await;
    let before = h.wait_round(&run.id, 3, T).await;
    h.restart().await;
    // The token survives the restart.
    let resumed = h.run(&run.id).await;
    assert!(resumed.round >= before.round);
    assert_eq!(resumed.state, RunState::Running);
    let run = h.wait_state(&run.id, RunState::Completed, T).await;
    let rounds = h.rounds(&run.id).await;
    assert_eq!(
        rounds.iter().map(|r| r.round).collect::<Vec<_>>(),
        (1..=8).collect::<Vec<_>>()
    );
    assert!(
        rounds
            .iter()
            .all(|r| r.members.iter().any(|m| m.outcome == MemberOutcome::Done))
    );
    let last = run.last_eval.unwrap().holdout_loss;
    assert!(last < rounds[0].eval.as_ref().unwrap().holdout_loss);
    a.stop().await.unwrap();
    b.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn enrollment_codes_expire_and_run_out() {
    let h = Harness::start().await;
    let enroll = |code: String| {
        let http = h.http.clone();
        let url = h.path("/v1/agent/enroll");
        async move {
            let req = EnrollRequest {
                code,
                name: "n".into(),
                hardware: fake_hardware(),
                calibration: None,
                agent_version: "test".into(),
                engines: vec![],
                labels: vec!["x".into()],
            };
            let r = http.post(url).json(&req).send().await.unwrap();
            let s = r.status();
            (s, r.bytes().await.unwrap())
        }
    };
    // Admin routes need the admin token.
    let r = h.http.get(h.path("/v1/nodes")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
    let r = h
        .http
        .get(h.path("/v1/nodes"))
        .bearer_auth("nope")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
    let r = h.http.get(h.path("/v1/status")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);

    // Format.
    let created: EnrollCodeCreated = h
        .post(
            "/v1/enroll-codes",
            CreateEnrollCode {
                labels: vec!["lab".into()],
                ttl_secs: None,
                max_uses: None,
            },
        )
        .await;
    let code = created.enroll.code.clone();
    assert_eq!(code.len(), 9);
    assert!(code.chars().enumerate().all(|(i, c)| if i == 4 {
        c == '-'
    } else {
        "BCDFGHJKLMNPQRSTVWXZ".contains(c)
    }));
    assert!(created.join_command.contains(&code));
    assert!(created.docker_command.contains("CAV_STUDIO_CODE="));

    // Single use by default; lowercase works.
    let (s, body) = enroll(code.to_lowercase()).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let resp: EnrollResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp.token.len(), 64);
    let node = h.node(&resp.node_id).await;
    assert_eq!(node.labels, vec!["lab".to_string(), "x".to_string()]);
    let (s, _) = enroll(code.clone()).await;
    assert_eq!(s, StatusCode::CONFLICT);

    // max_uses.
    let two = h.code(Some(2), None).await;
    assert_eq!(enroll(two.clone()).await.0, StatusCode::OK);
    assert_eq!(enroll(two.clone()).await.0, StatusCode::OK);
    assert_eq!(enroll(two.clone()).await.0, StatusCode::CONFLICT);

    // Expiry.
    let short = h.code(None, Some(1)).await;
    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert_eq!(enroll(short).await.0, StatusCode::GONE);

    // Unknown and malformed codes.
    assert_eq!(enroll("BBBB-BBBB".into()).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(enroll("hello".into()).await.0, StatusCode::UNAUTHORIZED);

    // Listing masks codes; deleting by prefix disables a code.
    let fresh = h.code(None, None).await;
    let listed: Vec<EnrollCode> = h.all("/v1/enroll-codes").await;
    assert!(listed.iter().all(|c| c.code.ends_with("-****")));
    assert!(listed.iter().any(|c| c.code.starts_with(&fresh[..4])));
    let (s, _) = h
        .send(
            Method::DELETE,
            &format!("/v1/enroll-codes/{}", &fresh[..4]),
            None,
        )
        .await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    assert_eq!(enroll(fresh).await.0, StatusCode::UNAUTHORIZED);
    // Bad parameters.
    let (s, _) = h
        .send(
            Method::POST,
            "/v1/enroll-codes",
            Some(serde_json::json!({"ttl_secs": 999999999})),
        )
        .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn revoking_a_node_stops_its_agent() {
    let h = Harness::start().await;
    let a = h.spawn_agent("a", toy(1)).await;
    h.wait_online(&[&a.node_id]).await;
    let creds = cav_studio_agent::creds::load(&a.data_dir).unwrap().unwrap();
    let (s, _) = h
        .send(Method::DELETE, &format!("/v1/nodes/{}", a.node_id), None)
        .await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    let exit = tokio::time::timeout(Duration::from_secs(10), a.task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(exit, Exit::Revoked);
    assert!(
        cav_studio_agent::creds::load(&a.data_dir)
            .unwrap()
            .is_none(),
        "credentials deleted"
    );
    assert_eq!(h.node(&a.node_id).await.state, NodeState::Revoked);
    // The old token no longer works.
    let r = h
        .http
        .post(h.path("/v1/agent/claim"))
        .bearer_auth(&creds.token)
        .json(&serde_json::json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    // Deleting a revoked node forgets it.
    let (s, _) = h
        .send(Method::DELETE, &format!("/v1/nodes/{}", a.node_id), None)
        .await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    let (s, _) = h
        .send(Method::GET, &format!("/v1/nodes/{}", a.node_id), None)
        .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let r = h
        .http
        .post(h.path("/v1/agent/claim"))
        .bearer_auth(&creds.token)
        .json(&serde_json::json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pause_resume_stop_fork_and_drain() {
    let h = Harness::start().await;
    let a = h.spawn_agent("a", toy(10)).await;
    let b = h.spawn_agent("b", toy(10)).await;
    h.wait_online(&[&a.node_id, &b.node_id]).await;
    let ds = h.toy_dataset().await;
    let run = h
        .create_run(&ds, toy_recipe(8, 10), ids(&[&a.node_id, &b.node_id]))
        .await;
    h.wait_round(&run.id, 2, T).await;

    // Pause aborts the open round; nothing advances while paused.
    let paused: Run = h
        .post(&format!("/v1/runs/{}/pause", run.id), serde_json::json!({}))
        .await;
    assert_eq!(paused.state, RunState::Paused);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let r1 = h.run(&run.id).await.round;
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(h.run(&run.id).await.round, r1, "paused");
    let (s, _) = h
        .send(Method::DELETE, &format!("/v1/runs/{}", run.id), None)
        .await;
    assert_eq!(s, StatusCode::NO_CONTENT, "a paused run can be deleted");

    // Drain: a drained node takes no units; the run goes on with the other.
    let run = h
        .create_run(&ds, toy_recipe(6, 10), ids(&[&a.node_id, &b.node_id]))
        .await;
    h.wait_round(&run.id, 1, T).await;
    let drained: Node = h
        .send_json(
            Method::PATCH,
            &format!("/v1/nodes/{}", b.node_id),
            UpdateNode {
                drain: Some(true),
                ..Default::default()
            },
        )
        .await;
    assert_eq!(drained.state, NodeState::Draining);
    let now = h.run(&run.id).await.round;
    h.wait_round(&run.id, now + 2, T).await;
    let rounds = h.rounds(&run.id).await;
    assert_eq!(
        rounds.last().unwrap().members.len(),
        1,
        "drained node skipped"
    );
    let _: Node = h
        .send_json(
            Method::PATCH,
            &format!("/v1/nodes/{}", b.node_id),
            UpdateNode {
                drain: Some(false),
                ..Default::default()
            },
        )
        .await;
    let run = h.wait_state(&run.id, RunState::Completed, T).await;
    let rounds = h.rounds(&run.id).await;
    assert_eq!(
        rounds.last().unwrap().members.len(),
        2,
        "undrained node is back"
    );

    // Fork from round 3: the branch starts from that checkpoint.
    let fork: Run = h
        .post(
            "/v1/runs",
            CreateRun {
                name: "fork".into(),
                dataset_version: ds.first.as_ref().unwrap().id.clone(),
                architecture: ArchitectureRef::Template { id: "toy".into() },
                recipe: toy_recipe(2, 5),
                nodes: ids(&[&a.node_id]),
                parent: Some(ParentRef {
                    run_id: run.id.clone(),
                    round: 3,
                    reset_head: false,
                }),
                hypothesis: None,
            },
        )
        .await;
    assert_eq!(fork.parent.as_ref().unwrap().round, 3);
    let control = h.control.as_ref().unwrap();
    let parent_ckpt = std::fs::read(control.app.paths.checkpoint(&run.id, 3)).unwrap();
    let fork_start = std::fs::read(control.app.paths.checkpoint(&fork.id, 0)).unwrap();
    assert_eq!(parent_ckpt, fork_start);
    let fork = h.wait_state(&fork.id, RunState::Completed, T).await;
    assert_eq!(fork.round, 2);
    let bad = h
        .send(
            Method::POST,
            "/v1/runs",
            Some(serde_json::json!({
                "name": "bad fork", "dataset_version": ds.first.as_ref().unwrap().id,
                "architecture": {"type": "template", "id": "toy"},
                "recipe": toy_recipe(2, 5), "parent": {"run_id": run.id, "round": 99}
            })),
        )
        .await;
    assert_eq!(bad.0, StatusCode::BAD_REQUEST);

    // Stop.
    let run3 = h
        .create_run(&ds, toy_recipe(50, 10), ids(&[&a.node_id]))
        .await;
    h.wait_round(&run3.id, 1, T).await;
    let stopped: Run = h
        .post(&format!("/v1/runs/{}/stop", run3.id), serde_json::json!({}))
        .await;
    assert_eq!(stopped.state, RunState::Stopped);
    let (s, _) = h
        .send(Method::POST, &format!("/v1/runs/{}/resume", run3.id), None)
        .await;
    assert_eq!(s, StatusCode::CONFLICT);
    a.stop().await.unwrap();
    b.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn members_that_always_fail_fail_the_run() {
    let h = Harness::start().await;
    let a = h
        .spawn_agent(
            "a",
            Arc::new(ToyTrainer {
                step_delay: Duration::ZERO,
                fail: Some("boom".into()),
            }),
        )
        .await;
    h.wait_online(&[&a.node_id]).await;
    let ds = h.toy_dataset().await;
    let run = h
        .create_run(&ds, toy_recipe(3, 5), ids(&[&a.node_id]))
        .await;
    let run = h.wait_state(&run.id, RunState::Failed, T).await;
    assert!(
        run.error.as_deref().unwrap_or("").contains("boom"),
        "{:?}",
        run.error
    );
    assert_eq!(run.round, 0);
    a.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auto_selection_and_datasets() {
    let h = Harness::start().await;
    let a = h.spawn_agent("a", toy(1)).await;
    let b = h.spawn_agent("b", toy(1)).await;
    h.wait_online(&[&a.node_id, &b.node_id]).await;
    let ds = h.toy_dataset().await;
    // Versions: same content → same id.
    let v2: DatasetVersion = h
        .post(
            &format!("/v1/datasets/{}/versions", ds.id),
            CreateVersion {
                from: ds.first.as_ref().unwrap().id.clone(),
                ops: vec![DatasetOp::Shuffle { seed: 1 }],
                label: None,
            },
        )
        .await;
    assert_ne!(v2.id, ds.first.as_ref().unwrap().id);
    assert_eq!(v2.label, "v2");
    let again: DatasetVersion = h
        .post(
            &format!("/v1/datasets/{}/versions", ds.id),
            CreateVersion {
                from: ds.first.as_ref().unwrap().id.clone(),
                ops: vec![DatasetOp::Shuffle { seed: 1 }],
                label: None,
            },
        )
        .await;
    assert_eq!(again.id, v2.id);
    let full: Dataset = h.get(&format!("/v1/datasets/{}", ds.id)).await;
    assert_eq!(full.version_count, 2);
    let preview: DatasetPreview = h
        .get(&format!(
            "/v1/datasets/{}/versions/{}/preview?limit=5",
            ds.id, v2.id
        ))
        .await;
    assert_eq!(preview.records.len(), 5);
    assert!(!preview.categories.is_empty());

    // Architectures.
    let arch: Architecture = h
        .post(
            "/v1/architectures",
            CreateArchitecture {
                name: "mine".into(),
                spec: cav_studio_control::toy::toy_spec(),
                source: None,
            },
        )
        .await;
    assert_eq!(arch.source, "user");
    let (s, _) = h
        .send(Method::POST, "/v1/architectures", Some(serde_json::json!({"name": "bad", "spec": {"schema": 1, "name": "x", "task": "embedding_sgns", "layers": [{"type": "mean_pool"}]}})))
        .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let analysis: Analysis = h
        .post(
            "/v1/architectures/analyze",
            AnalyzeRequest {
                spec: cav_studio_control::toy::toy_spec(),
                vocab_size: 10,
                num_labels: None,
                recipe: None,
            },
        )
        .await;
    assert!(analysis.valid);
    let templates: Vec<Template> = h.all("/v1/templates").await;
    assert_eq!(templates[0].id, "toy");

    // Auto: every free online node.
    let run: Run = h
        .post(
            "/v1/runs",
            CreateRun {
                name: "auto".into(),
                dataset_version: v2.id.clone(),
                architecture: ArchitectureRef::Saved {
                    id: arch.id.clone(),
                },
                recipe: toy_recipe(2, 5),
                nodes: NodeSelection {
                    ids: vec![],
                    auto: true,
                    max: None,
                },
                parent: None,
                hypothesis: None,
            },
        )
        .await;
    let run = h.wait_state(&run.id, RunState::Completed, T).await;
    assert_eq!(run.members.len(), 2);
    assert_eq!(run.architecture_id.as_deref(), Some(arch.id.as_str()));
    let status: Status = h.get("/v1/status").await;
    assert_eq!(status.nodes_online, 2);
    assert_eq!(status.api_version, API_VERSION);
    a.stop().await.unwrap();
    b.stop().await.unwrap();
}
