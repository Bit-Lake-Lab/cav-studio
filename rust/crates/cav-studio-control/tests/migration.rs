//! A data dir written by the v1 control opens with this one: every table is
//! migrated in place, old rows show in the pages, charts and filters, and
//! old runs still answer inference.

mod common;

use std::path::Path;
use std::sync::Arc;

use cav_studio_control::engine_real::RealEngine;
use cav_studio_proto::*;
use common::*;

const NODE: &str = "nd_68feb7773cfa9dd5";
const TOY: &str = "ds_ba25f79dd61e1992";
const FIRST: &str = "v_ed910adf50ff3dfb";
const SHUFFLED: &str = "v_9edc7ce09e53a178";
const PROMOTED: &str = "run_3e05f9572894e679";
const OTHER: &str = "run_5127cfdcb2ee9afc";
const LEFT_RUNNING: &str = "run_daedb2ddd659e713";

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let target = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &target);
        } else {
            std::fs::copy(e.path(), target).unwrap();
        }
    }
}

/// A temp dir holding `control/` as the v1 control left it.
fn v1_data_dir() -> tempfile::TempDir {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1");
    let dir = tempfile::Builder::new()
        .prefix("cav-studio-v1")
        .tempdir()
        .unwrap();
    let control = dir.path().join("control");
    copy_dir(&fixture.join("datasets"), &control.join("datasets"));
    copy_dir(&fixture.join("runs"), &control.join("runs"));
    let conn = rusqlite::Connection::open(control.join("control.db")).unwrap();
    conn.execute_batch(&std::fs::read_to_string(fixture.join("control.sql")).unwrap())
        .unwrap();
    dir
}

fn schema_version(h: &Harness) -> i64 {
    let conn = rusqlite::Connection::open(h.dir.path().join("control").join("control.db")).unwrap();
    conn.query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_v1_data_dir_opens_and_reads_as_v2() {
    let mut h = Harness::start_in(v1_data_dir(), Arc::new(RealEngine::default())).await;
    assert_eq!(schema_version(&h), 2);
    check(&h).await;
    // A second start finds the schema current and changes nothing.
    h.restart().await;
    assert_eq!(schema_version(&h), 2);
    check(&h).await;

    // New writes on old data.
    let v3: DatasetVersion = h
        .post(
            &format!("/v1/datasets/{TOY}/versions"),
            CreateVersion {
                from: FIRST.into(),
                ops: vec![DatasetOp::Shuffle { seed: 9 }],
                label: None,
            },
        )
        .await;
    assert_eq!(v3.label, "v3");
    let toy: Dataset = h.get(&format!("/v1/datasets/{TOY}")).await;
    assert_eq!(toy.version_count, 3);
    assert_eq!(toy.latest.unwrap().id, v3.id);
    let feed: Page<ActivityItem> = h.get("/v1/activity").await;
    assert_eq!(feed.items[0].kind, "version_created");
    let promoted: Run = h
        .post(
            &format!("/v1/runs/{OTHER}/promote"),
            Promote { round: Some(2) },
        )
        .await;
    assert_eq!(promoted.champion, Some(2));
}

async fn check(h: &Harness) {
    let status: Status = h.get("/v1/status").await;
    assert_eq!(status.api_version, API_VERSION);

    // The node gets the native engine v1 agents did not list.
    let nodes: Page<Node> = h.get("/v1/nodes").await;
    assert_eq!(nodes.items.len(), 1);
    let node = &nodes.items[0];
    assert_eq!(node.id, NODE);
    assert_eq!(node.engines.len(), 1);
    assert_eq!(node.engines[0].kind, EngineKind::Native);
    assert_eq!(node.engines[0].devices[0].id, "cpu");
    let native: Page<Node> = h.get("/v1/nodes?engine=native&label=lab").await;
    assert_eq!(native.items.len(), 1);

    // Datasets carry their versions' count, first and latest.
    let datasets: Page<Dataset> = h.get("/v1/datasets?sort=name").await;
    assert_eq!(
        datasets
            .items
            .iter()
            .map(|d| d.name.as_str())
            .collect::<Vec<_>>(),
        ["v1 notes", "v1 toy"]
    );
    let toy: Dataset = h.get(&format!("/v1/datasets/{TOY}")).await;
    assert!(toy.version_count >= 2);
    assert_eq!(toy.first.as_ref().unwrap().id, FIRST);
    let versions: Vec<DatasetVersion> = h.all(&format!("/v1/datasets/{TOY}/versions")).await;
    assert!(versions.iter().any(|v| v.id == SHUFFLED && v.label == "v2"));
    // Preview: the offset index is built on first use.
    let page: DatasetPreview = h
        .get(&format!(
            "/v1/datasets/{TOY}/versions/{SHUFFLED}/preview?limit=200"
        ))
        .await;
    assert_eq!(page.records.len(), 200);
    assert_eq!(page.total, Some(300));
    let rest: DatasetPreview = h
        .get(&format!(
            "/v1/datasets/{TOY}/versions/{SHUFFLED}/preview?limit=200&cursor={}",
            page.next_cursor.unwrap()
        ))
        .await;
    assert_eq!(rest.records.len(), 100);
    assert_eq!(rest.records[0].index, 200);
    assert!(!rest.categories.is_empty());

    // The saved architecture: name, task and a parameter count.
    let archs: Page<Architecture> = h
        .get("/v1/architectures?task=embedding_sgns&source=user")
        .await;
    assert_eq!(archs.items.len(), 1);
    assert_eq!(archs.items[0].name, "my w2v");
    assert!(archs.items[0].params.unwrap() > 0);

    // Runs: listed, filtered by state, node, dataset and search.
    let runs: Page<Run> = h.get("/v1/runs").await;
    assert_eq!(runs.total, Some(3));
    let done: Page<Run> = h.get("/v1/runs?state=completed").await;
    assert_eq!(done.items.len(), 2);
    let of_node: Vec<Run> = h.all(&format!("/v1/runs?node={NODE}")).await;
    assert_eq!(of_node.len(), 3);
    let of_toy: Vec<Run> = h.all(&format!("/v1/runs?dataset={TOY}")).await;
    assert_eq!(of_toy.len(), 3);
    let found: Page<Run> = h.get("/v1/runs?q=survives").await;
    assert_eq!(found.items.len(), 1);
    assert_eq!(found.items[0].id, PROMOTED);
    let left: Run = h.run(LEFT_RUNNING).await;
    assert!(matches!(left.state, RunState::Running | RunState::Queued));

    // Rounds, members and checkpoints of an old run.
    let rounds: Page<RoundRecord> = h.get(&format!("/v1/runs/{PROMOTED}/rounds")).await;
    assert_eq!(rounds.total, Some(4));
    assert_eq!(rounds.items[0].round, 4);
    let of_node: Vec<RoundRecord> = h
        .all(&format!(
            "/v1/runs/{PROMOTED}/rounds?node={NODE}&outcome=done"
        ))
        .await;
    assert_eq!(of_node.len(), 4);
    let best: Page<Checkpoint> = h
        .get(&format!(
            "/v1/runs/{PROMOTED}/checkpoints?sort=-score&limit=1"
        ))
        .await;
    let run: Run = h.run(PROMOTED).await;
    assert_eq!(best.items[0].round, run.best.as_ref().unwrap().round);

    // Charts from the metrics v1 wrote.
    let set: SeriesSet = h
        .get(&format!(
            "/v1/runs/{PROMOTED}/series?names=train/loss&node=all"
        ))
        .await;
    assert_eq!(set.series.len(), 1);
    assert_eq!(set.series[0].node_id.as_deref(), Some(NODE));
    assert_eq!(set.series[0].total_points, 40);
    let small: SeriesSet = h
        .get(&format!(
            "/v1/runs/{PROMOTED}/series?names=train/loss&node=all&max_points=5"
        ))
        .await;
    assert!(small.series[0].points.len() <= 5);
    let evals: SeriesSet = h
        .get(&format!(
            "/v1/runs/{PROMOTED}/series?names=eval/holdout_loss&node=run"
        ))
        .await;
    assert_eq!(evals.series[0].points.len(), 4);

    // The champion's checkpoint still answers.
    let inf: InferResponse = h
        .post(
            &format!("/v1/runs/{PROMOTED}/infer"),
            serde_json::json!({"op": "neighbors", "query": "cat", "k": 3}),
        )
        .await;
    assert!(matches!(inf, InferResponse::Neighbors { round: 3, items } if items.len() == 3));
}
