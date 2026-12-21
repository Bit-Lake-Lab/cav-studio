//! The control and two agents with the real engine: word2vec on the
//! `semantic_toy` data, with a member leaving and coming back mid-run.

mod common;

use std::sync::Arc;
use std::time::Duration;

use cav_studio_agent::trainer_real::RealTrainer;
use cav_studio_control::engine_real::RealEngine;
use cav_studio_proto::*;
use common::*;
use reqwest::{Method, StatusCode};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn word2vec_on_two_agents_with_a_membership_change() {
    let h = Harness::start_with(Arc::new(RealEngine::default())).await;
    let a = h.spawn_agent("a", Arc::new(RealTrainer::default())).await;
    let b = h.spawn_agent("b", Arc::new(RealTrainer::default())).await;
    h.wait_online(&[&a.node_id, &b.node_id]).await;
    let node = h.node(&a.node_id).await;
    assert!(
        node.calibration.as_ref().unwrap().cpu_gflops > 0.0,
        "calibrated at join"
    );
    assert!(node.calibration.as_ref().unwrap().download_mbps.is_some());

    let ds: Dataset = h
        .post(
            "/v1/datasets",
            CreateDataset {
                name: "semantic toy".into(),
                kind: DatasetKind::Text,
                source: DatasetSource::Synthetic {
                    generator: "semantic_toy".into(),
                    records: 3000,
                    seed: 1,
                },
            },
        )
        .await;
    assert!(ds.first.as_ref().unwrap().has_categories);
    let templates: Vec<Template> = h.all("/v1/templates").await;
    let w2v = templates
        .iter()
        .find(|t| t.id == "word2vec")
        .expect("word2vec template");
    let recipe = Recipe {
        rounds: 8,
        eval_every_rounds: 1,
        ..w2v.presets["quick"].clone()
    };
    let run: Run = h
        .post(
            "/v1/runs",
            CreateRun {
                name: "w2v".into(),
                dataset_version: ds.first.as_ref().unwrap().id.clone(),
                architecture: ArchitectureRef::Template {
                    id: "word2vec".into(),
                },
                recipe: recipe.clone(),
                nodes: ids(&[&a.node_id, &b.node_id]),
                parent: None,
                hypothesis: Some("groups cluster together".into()),
            },
        )
        .await;
    assert!(run.vocab_size.unwrap() > 50);
    assert!(run.params.unwrap() > 0);

    let t = Duration::from_secs(120);
    h.wait_round(&run.id, 2, t).await;
    let _: Run = h
        .put(
            &format!("/v1/runs/{}/members", run.id),
            MembershipChange {
                add: vec![],
                remove: vec![b.node_id.clone()],
            },
        )
        .await;
    h.wait("a round without b", t, || async {
        h.rounds(&run.id)
            .await
            .iter()
            .any(|r| r.members.len() == 1)
            .then_some(())
    })
    .await;
    let _: Run = h
        .put(
            &format!("/v1/runs/{}/members", run.id),
            MembershipChange {
                add: vec![b.node_id.clone()],
                remove: vec![],
            },
        )
        .await;
    let run = h.wait_state(&run.id, RunState::Completed, t).await;

    let rounds = h.rounds(&run.id).await;
    assert_eq!(rounds.len(), 8);
    let sizes: Vec<usize> = rounds
        .iter()
        .map(|r| {
            r.members
                .iter()
                .filter(|m| m.outcome == MemberOutcome::Done)
                .count()
        })
        .collect();
    assert_eq!(sizes[0], 2);
    assert!(sizes.contains(&1), "b left: {sizes:?}");
    assert_eq!(*sizes.last().unwrap(), 2, "b came back: {sizes:?}");
    for r in &rounds {
        assert_eq!(
            r.members.iter().map(|m| m.batch).sum::<u32>(),
            recipe.global_batch
        );
        assert!(r.train_loss.unwrap().is_finite());
    }
    let acc = run.last_eval.as_ref().unwrap().neighbor_accuracy.unwrap();
    let first = rounds[0].eval.as_ref().unwrap().neighbor_accuracy.unwrap();
    println!(
        "neighbor accuracy: round 1 {first:.3} → round 8 {acc:.3} (chance ≈ 0.1); sizes {sizes:?}"
    );
    assert!(acc > 0.5, "the groups are learned: {acc}");

    for node in [&a.node_id, &b.node_id] {
        let page: MetricsPage = h
            .get(&format!(
                "/v1/runs/{}/metrics?names=train/loss&node={node}",
                run.id
            ))
            .await;
        assert!(!page.points.is_empty(), "metrics of {node}");
    }

    // Playground and export.
    let ckpts: Vec<Checkpoint> = h
        .all(&format!("/v1/runs/{}/checkpoints?sort=round", run.id))
        .await;
    assert_eq!(ckpts.len(), 9);
    let preview: DatasetPreview = h
        .get(&format!(
            "/v1/datasets/{}/versions/{}/preview",
            ds.id,
            ds.first.as_ref().unwrap().id
        ))
        .await;
    let word = preview.categories.keys().next().unwrap().clone();
    let inf: InferResponse = h
        .post(
            &format!("/v1/runs/{}/infer", run.id),
            serde_json::json!({"op": "neighbors", "query": word, "k": 5}),
        )
        .await;
    let InferResponse::Neighbors { items, round } = inf else {
        panic!("neighbors")
    };
    assert_eq!(round, 8);
    assert_eq!(items.len(), 5);
    let proj: InferResponse = h
        .post(
            &format!("/v1/runs/{}/infer", run.id),
            serde_json::json!({"op": "project", "limit": 20}),
        )
        .await;
    assert!(matches!(proj, InferResponse::Project { points, .. } if points.len() == 20));
    let (status, bytes) = h
        .send(Method::GET, &format!("/v1/runs/{}/export", run.id), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
    let mut emb = String::new();
    std::io::Read::read_to_string(&mut zip.by_name("embeddings.tsv").unwrap(), &mut emb).unwrap();
    assert_eq!(emb.lines().count() as u32, run.vocab_size.unwrap() - 1);
    let mut meta = String::new();
    std::io::Read::read_to_string(&mut zip.by_name("metadata.tsv").unwrap(), &mut meta).unwrap();
    assert!(meta.starts_with("word\tgroup\n"));
    let model = {
        let mut f = zip.by_name("model.safetensors").unwrap();
        let mut b = Vec::new();
        std::io::Read::read_to_end(&mut f, &mut b).unwrap();
        b
    };
    let w = cav_studio_engine::model::Weights::from_safetensors(&model).unwrap();
    assert!(w.get(cav_studio_engine::model::EMBEDDING).is_some());

    // Both agents kept AdamW state for the run.
    for agent in [&a, &b] {
        assert!(
            agent
                .data_dir
                .join("state")
                .join(format!("{}.bin", run.id))
                .exists()
        );
    }
    a.stop().await.unwrap();
    b.stop().await.unwrap();
}
