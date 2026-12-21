//! The v2 contract end to end: pages, preview paging, series, the activity
//! feed and a language model on the toy engine.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use cav_studio_agent::toy::ToyTrainer;
use cav_studio_proto::*;
use common::*;
use futures_util::StreamExt;
use reqwest::{Method, StatusCode};

const T: Duration = Duration::from_secs(30);

fn toy(step_ms: u64) -> Arc<ToyTrainer> {
    Arc::new(ToyTrainer {
        step_delay: Duration::from_millis(step_ms),
        fail: None,
    })
}

fn text_dataset(name: &str, text: String) -> CreateDataset {
    CreateDataset {
        name: name.into(),
        kind: DatasetKind::Text,
        source: DatasetSource::Text {
            text,
            split: TextSplit::Lines,
        },
    }
}

async fn status_of(
    h: &Harness,
    method: Method,
    p: &str,
    body: Option<serde_json::Value>,
) -> (StatusCode, String) {
    let (s, b) = h.send(method, p, body).await;
    (s, String::from_utf8_lossy(&b).into_owned())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lists_page_stably_and_filter() {
    let h = Harness::start().await;
    for i in 0..25 {
        let _: Dataset = h
            .post(
                "/v1/datasets",
                text_dataset(&format!("set {i:02}"), format!("a b c {i}\nd e f\n")),
            )
            .await;
    }
    // Pages by name; rows inserted while paging do not shift the pages.
    let first: Page<Dataset> = h.get("/v1/datasets?sort=name&limit=7").await;
    assert_eq!(first.items.len(), 7);
    assert_eq!(first.total, Some(25));
    let mut names: Vec<String> = first.items.iter().map(|d| d.name.clone()).collect();
    let _: Dataset = h
        .post("/v1/datasets", text_dataset("aaa", "x\n".into()))
        .await;
    let many: String = (0..50).map(|i| format!("row {i}\n")).collect();
    let _: Dataset = h.post("/v1/datasets", text_dataset("zzz", many)).await;
    let mut cursor = first.next_cursor.clone();
    while let Some(c) = cursor {
        let page: Page<Dataset> = h
            .get(&format!("/v1/datasets?sort=name&limit=7&cursor={c}"))
            .await;
        assert!(page.items.len() <= 7);
        names.extend(page.items.iter().map(|d| d.name.clone()));
        cursor = page.next_cursor;
    }
    let mut want: Vec<String> = (0..25).map(|i| format!("set {i:02}")).collect();
    want.push("zzz".into());
    assert_eq!(names, want, "no row twice, none skipped");
    // Newest first by default; a dataset carries its first and latest version.
    let newest: Page<Dataset> = h.get("/v1/datasets?limit=2").await;
    assert_eq!(newest.items[0].name, "zzz");
    assert_eq!(newest.total, Some(27));
    let d = &newest.items[0];
    assert_eq!(d.version_count, 1);
    assert_eq!(d.first.as_ref().unwrap().id, d.latest.as_ref().unwrap().id);
    // Search and filters.
    let found: Vec<Dataset> = h.all("/v1/datasets?q=SET%201").await;
    assert_eq!(found.len(), 10);
    let none: Page<Dataset> = h.get("/v1/datasets?kind=pairs").await;
    assert!(none.items.is_empty());
    for bad in [
        "/v1/datasets?sort=size",
        "/v1/datasets?cursor=nope",
        "/v1/datasets?kind=images",
        "/v1/datasets?limit=x",
    ] {
        assert_eq!(
            status_of(&h, Method::GET, bad, None).await.0,
            StatusCode::BAD_REQUEST,
            "{bad}"
        );
    }
    let big: Page<Dataset> = h.get("/v1/datasets?limit=100000").await;
    assert_eq!(big.items.len(), 27, "limit is capped, not refused");
    // A cursor is tied to its sort.
    let by_created: Page<Dataset> = h.get("/v1/datasets?limit=1").await;
    let c = by_created.next_cursor.unwrap();
    assert_eq!(
        status_of(
            &h,
            Method::GET,
            &format!("/v1/datasets?sort=name&cursor={c}"),
            None
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );

    // Versions of a dataset, newest first.
    let v2: DatasetVersion = h
        .post(
            &format!("/v1/datasets/{}/versions", d.id),
            CreateVersion {
                from: d.first.as_ref().unwrap().id.clone(),
                ops: vec![DatasetOp::Shuffle { seed: 3 }],
                label: Some("shuffled".into()),
            },
        )
        .await;
    let versions: Page<DatasetVersion> = h.get(&format!("/v1/datasets/{}/versions", d.id)).await;
    assert_eq!(versions.total, Some(2));
    assert_eq!(versions.items[0].id, v2.id);
    assert_eq!(versions.items[0].label, "shuffled");
    let one: DatasetVersion = h
        .get(&format!("/v1/datasets/{}/versions/{}", d.id, v2.id))
        .await;
    assert_eq!(
        one.parent.as_deref(),
        Some(d.first.as_ref().unwrap().id.as_str())
    );
    let again: Dataset = h.get(&format!("/v1/datasets/{}", d.id)).await;
    assert_eq!(again.version_count, 2);
    assert_eq!(again.latest.as_ref().unwrap().id, v2.id);

    // Templates: filters, sort, one by id, localized titles.
    let lm: Page<Template> = h.get("/v1/templates?family=llm").await;
    assert_eq!(
        lm.items.iter().map(|t| t.id.as_str()).collect::<Vec<_>>(),
        ["toy_lm"]
    );
    let by_task: Page<Template> = h.get("/v1/templates?task=causal_lm&trainable=true").await;
    assert_eq!(by_task.items.len(), 1);
    let q: Page<Template> = h.get("/v1/templates?q=quadratic").await;
    assert_eq!(q.items[0].id, "toy");
    let by_params: Page<Template> = h.get("/v1/templates?sort=-params").await;
    assert_eq!(by_params.items[0].id, "toy_lm");
    let t: Template = h.get("/v1/templates/toy_lm").await;
    assert_eq!(t.title, "Toy language model");
    assert_eq!(
        status_of(&h, Method::GET, "/v1/templates/nope", None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    let es: Page<Template> = h
        .http
        .get(h.path("/v1/templates"))
        .bearer_auth(&h.token)
        .header("Accept-Language", "es-ES,es;q=0.9,en;q=0.5")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(es.items[0].title, "Juguete");

    // Architectures: parameters counted, sorted and filtered.
    for name in ["beta", "Alpha", "gamma"] {
        let _: Architecture = h
            .post(
                "/v1/architectures",
                CreateArchitecture {
                    name: name.into(),
                    spec: cav_studio_control::toy::toy_spec(),
                    source: None,
                },
            )
            .await;
    }
    let archs: Page<Architecture> = h.get("/v1/architectures?sort=name").await;
    assert_eq!(
        archs
            .items
            .iter()
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>(),
        ["Alpha", "beta", "gamma"]
    );
    assert!(archs.items.iter().all(|a| a.params.is_some()));
    assert_eq!(archs.total, Some(3));
    let user: Page<Architecture> = h
        .get("/v1/architectures?source=user&task=embedding_sgns")
        .await;
    assert_eq!(user.items.len(), 3);
    let none: Page<Architecture> = h.get("/v1/architectures?task=causal_lm").await;
    assert!(none.items.is_empty());

    // Labels: of nodes and of active codes.
    let _: EnrollCodeCreated = h
        .post(
            "/v1/enroll-codes",
            CreateEnrollCode {
                labels: vec!["gpu-box".into(), "lab".into()],
                ttl_secs: None,
                max_uses: None,
            },
        )
        .await;
    let labels: Page<String> = h.get("/v1/labels").await;
    assert_eq!(labels.items, ["gpu-box", "lab"]);
    let codes: Page<EnrollCode> = h.get("/v1/enroll-codes?state=active").await;
    assert_eq!(codes.total, Some(1));
    let used: Page<EnrollCode> = h.get("/v1/enroll-codes?state=used").await;
    assert!(used.items.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn preview_pages_through_a_version() {
    let h = Harness::start().await;
    let text: String = (0..1000).map(|i| format!("line {i}\n")).collect();
    let ds: Dataset = h.post("/v1/datasets", text_dataset("lines", text)).await;
    let v = ds.first.clone().unwrap();
    assert_eq!(v.stats.records, 1000);
    let base = format!("/v1/datasets/{}/versions/{}/preview", ds.id, v.id);
    // Every record once, in order, 128 at a time (pages cross index strides).
    let mut seen = Vec::new();
    let mut url = format!("{base}?limit=128");
    loop {
        let page: DatasetPreview = h.get(&url).await;
        assert_eq!(page.total, Some(1000));
        seen.extend(page.records.iter().map(|r| r.index));
        match page.next_cursor {
            Some(c) => url = format!("{base}?limit=128&cursor={c}"),
            None => break,
        }
    }
    assert_eq!(seen, (0..1000).collect::<Vec<u64>>());
    let first: DatasetPreview = h.get(&base).await;
    assert_eq!(first.records.len(), 20, "20 by default");
    assert_eq!(first.records[0].record["text"], "line 0");
    // One split.
    let mut holdout = 0;
    let mut url = format!("{base}?split=holdout&limit=500");
    loop {
        let page: DatasetPreview = h.get(&url).await;
        assert_eq!(page.total, Some(v.stats.holdout_records));
        assert!(page.records.iter().all(|r| r.holdout));
        holdout += page.records.len() as u64;
        match page.next_cursor {
            Some(c) => url = format!("{base}?split=holdout&limit=500&cursor={c}"),
            None => break,
        }
    }
    assert_eq!(holdout, v.stats.holdout_records);
    assert!(holdout > 0);
    // Search: "line 99" and "line 990".."line 999".
    let mut found = Vec::new();
    let mut url = format!("{base}?q=LINE%2099&limit=5");
    loop {
        let page: DatasetPreview = h.get(&url).await;
        assert_eq!(page.total, None);
        found.extend(page.records.iter().map(|r| r.index));
        match page.next_cursor {
            Some(c) => url = format!("{base}?q=LINE%2099&limit=5&cursor={c}"),
            None => break,
        }
    }
    let mut want = vec![99];
    want.extend(990..1000);
    assert_eq!(found, want);
    for bad in [format!("{base}?split=test"), format!("{base}?cursor=zz")] {
        assert_eq!(
            status_of(&h, Method::GET, &bad, None).await.0,
            StatusCode::BAD_REQUEST
        );
    }
    // Past the end: an empty last page.
    let end = h
        .get::<DatasetPreview>(&format!("{base}?cursor=eyJwIjo1MDAwfQ"))
        .await;
    assert!(end.records.is_empty() && end.next_cursor.is_none());

    // A path on the control's machine: files read sorted, split into lines.
    let src = h.dir.path().join("corpus");
    std::fs::create_dir_all(src.join("sub")).unwrap();
    std::fs::write(src.join("b.txt"), "beta one\nbeta two\n").unwrap();
    std::fs::write(src.join("a.md"), "alpha\n").unwrap();
    std::fs::write(src.join("sub/c.txt"), "gamma\n").unwrap();
    std::fs::write(src.join("skip.bin"), [0u8, 1, 2]).unwrap();
    let ds: Dataset = h
        .post(
            "/v1/datasets",
            CreateDataset {
                name: "path".into(),
                kind: DatasetKind::Text,
                source: DatasetSource::Path {
                    path: src.to_string_lossy().into_owned(),
                    split: TextSplit::Lines,
                },
            },
        )
        .await;
    assert_eq!(ds.first.as_ref().unwrap().stats.records, 4);
    let page: DatasetPreview = h
        .get(&format!(
            "/v1/datasets/{}/versions/{}/preview",
            ds.id,
            ds.first.as_ref().unwrap().id
        ))
        .await;
    let texts: Vec<&str> = page
        .records
        .iter()
        .map(|r| r.record["text"].as_str().unwrap())
        .collect();
    assert_eq!(texts, ["alpha", "beta one", "beta two", "gamma"]);
    let (s, body) = status_of(
        &h,
        Method::POST,
        "/v1/datasets",
        Some(serde_json::json!({
            "name": "missing", "kind": "text",
            "source": {"type": "path", "path": src.join("nope").to_string_lossy()}
        })),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("nope"), "{body}");

    // Only dataset creation takes bodies past 16 MiB.
    let line = format!("{}word\n", "word ".repeat(99));
    let big = line.repeat((20 << 20) / line.len());
    let (s, body) = status_of(
        &h,
        Method::POST,
        "/v1/datasets",
        Some(serde_json::json!({"name": "big", "kind": "text", "source": {"type": "text", "text": big}})),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{}", &body[..body.len().min(300)]);
    let other = h
        .http
        .post(h.path("/v1/architectures/analyze"))
        .bearer_auth(&h.token)
        .json(&serde_json::json!({"spec": cav_studio_control::toy::toy_spec(), "vocab_size": 10, "padding": big}))
        .send()
        .await;
    match other {
        Ok(r) => assert_eq!(r.status(), StatusCode::PAYLOAD_TOO_LARGE),
        // The control may answer 413 and close before the client is done writing.
        Err(e) => assert!(e.is_request(), "{e}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn series_activity_and_paged_rounds() {
    let h = Harness::start().await;
    let sse = h
        .http
        .get(h.path("/v1/events"))
        .bearer_auth(&h.token)
        .send()
        .await
        .unwrap();
    let events = tokio::spawn(async move {
        let mut kinds = BTreeSet::new();
        let mut stream = sse.bytes_stream();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let mut buf = String::new();
        while let Ok(Some(Ok(chunk))) = tokio::time::timeout_at(deadline, stream.next()).await {
            buf.push_str(&String::from_utf8_lossy(&chunk));
            for line in buf.lines() {
                if let Some(data) = line.strip_prefix("data: ")
                    && let Ok(v) = serde_json::from_str::<serde_json::Value>(data)
                    && let Some(k) = v
                        .get("item")
                        .and_then(|i| i.get("kind"))
                        .and_then(|k| k.as_str())
                {
                    kinds.insert(k.to_string());
                }
            }
            if kinds.contains("round_completed") && kinds.contains("run_created") {
                break;
            }
        }
        kinds
    });
    let a = h.spawn_agent("a", toy(1)).await;
    let b = h.spawn_agent("b", toy(1)).await;
    h.wait_online(&[&a.node_id, &b.node_id]).await;
    let ds = h.toy_dataset().await;
    let run = h
        .create_run(&ds, toy_recipe(6, 10), ids(&[&a.node_id, &b.node_id]))
        .await;
    let run = h.wait_state(&run.id, RunState::Completed, T).await;

    // Series: one per node for a per-step metric, every point when they fit.
    let set: SeriesSet = h
        .get(&format!(
            "/v1/runs/{}/series?names=train/loss&node=all",
            run.id
        ))
        .await;
    assert_eq!(set.series.len(), 2);
    for s in &set.series {
        assert_eq!(s.total_points, 60);
        assert_eq!(s.points.len(), 60);
        assert!(!s.downsampled);
        assert!(s.last_seq > 0);
        assert!(s.node_id.is_some());
    }
    // Bounded: buckets of steps, each with its mean, min and max.
    let small: SeriesSet = h
        .get(&format!(
            "/v1/runs/{}/series?names=train/loss&node={}&max_points=8",
            run.id, a.node_id
        ))
        .await;
    let s = &small.series[0];
    assert!(
        s.points.len() <= 8 && s.points.len() >= 4,
        "{}",
        s.points.len()
    );
    assert!(s.downsampled);
    assert!(
        s.points
            .iter()
            .all(|p| p.min <= p.value && p.value <= p.max)
    );
    // A step range.
    let range: SeriesSet = h
        .get(&format!(
            "/v1/runs/{}/series?names=train/loss&node={}&from_step=11&to_step=20",
            run.id, a.node_id
        ))
        .await;
    let steps: Vec<u64> = range.series[0].points.iter().map(|p| p.step).collect();
    assert_eq!(steps, (11..=20).collect::<Vec<_>>());
    // Run-wide metrics.
    let evals: SeriesSet = h
        .get(&format!(
            "/v1/runs/{}/series?names=eval/holdout_loss&node=run",
            run.id
        ))
        .await;
    assert_eq!(evals.series.len(), 1);
    assert_eq!(evals.series[0].node_id, None);
    assert_eq!(evals.series[0].points.len(), 6);
    let all: SeriesSet = h.get(&format!("/v1/runs/{}/series", run.id)).await;
    assert!(all.series.len() >= 4);
    // The raw metrics keep their own page size.
    let raw: MetricsPage = h.get(&format!("/v1/runs/{}/metrics?limit=5", run.id)).await;
    assert_eq!(raw.points.len(), 5);

    // Rounds, newest first, by page; one round; a node's rounds.
    let page: Page<RoundRecord> = h.get(&format!("/v1/runs/{}/rounds?limit=4", run.id)).await;
    assert_eq!(page.total, Some(6));
    assert_eq!(
        page.items.iter().map(|r| r.round).collect::<Vec<_>>(),
        [6, 5, 4, 3]
    );
    let rest: Page<RoundRecord> = h
        .get(&format!(
            "/v1/runs/{}/rounds?limit=4&cursor={}",
            run.id,
            page.next_cursor.unwrap()
        ))
        .await;
    assert_eq!(
        rest.items.iter().map(|r| r.round).collect::<Vec<_>>(),
        [2, 1]
    );
    assert!(rest.next_cursor.is_none());
    let r3: RoundRecord = h.get(&format!("/v1/runs/{}/rounds/3", run.id)).await;
    assert_eq!(r3.round, 3);
    assert_eq!(
        status_of(
            &h,
            Method::GET,
            &format!("/v1/runs/{}/rounds/9", run.id),
            None
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    let of_a: Vec<RoundRecord> = h
        .all(&format!("/v1/runs/{}/rounds?node={}", run.id, a.node_id))
        .await;
    assert_eq!(of_a.len(), 6);
    let failed: Page<RoundRecord> = h
        .get(&format!("/v1/runs/{}/rounds?outcome=failed", run.id))
        .await;
    assert!(failed.items.is_empty());
    let best: Page<Checkpoint> = h
        .get(&format!(
            "/v1/runs/{}/checkpoints?sort=-score&limit=1",
            run.id
        ))
        .await;
    assert_eq!(best.items[0].round, run.best.as_ref().unwrap().round);

    // Runs: filters by state, node, dataset and search.
    let other = h
        .create_run(&ds, toy_recipe(1, 2), ids(&[&a.node_id]))
        .await;
    h.wait_state(&other.id, RunState::Completed, T).await;
    let of_b: Vec<Run> = h.all(&format!("/v1/runs?node={}", b.node_id)).await;
    assert_eq!(
        of_b.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
        [run.id.as_str()]
    );
    let of_a: Vec<Run> = h.all(&format!("/v1/runs?node={}", a.node_id)).await;
    assert_eq!(of_a.len(), 2);
    let done: Page<Run> = h.get("/v1/runs?state=completed").await;
    assert_eq!(done.items.len(), 2);
    let by_ds: Page<Run> = h.get(&format!("/v1/runs?dataset={}", ds.id)).await;
    assert_eq!(by_ds.items.len(), 2);
    let q: Page<Run> = h.get("/v1/runs?q=CONVERGES").await;
    assert_eq!(q.items.len(), 2, "the hypothesis is searched");
    let updated: Page<Run> = h.get("/v1/runs?sort=-updated&limit=1").await;
    assert_eq!(updated.items[0].id, other.id);
    let all_runs: Page<Run> = h.get("/v1/runs").await;
    assert_eq!(all_runs.total, Some(2));

    // Nodes: filters and sorts.
    let nodes: Page<Node> = h.get("/v1/nodes?engine=native&sort=-name").await;
    assert_eq!(
        nodes
            .items
            .iter()
            .map(|n| n.name.as_str())
            .collect::<Vec<_>>(),
        ["b", "a"]
    );
    let gpus: Page<Node> = h.get("/v1/nodes?accelerator=true").await;
    assert!(gpus.items.is_empty());
    let torch: Page<Node> = h.get("/v1/nodes?engine=pytorch").await;
    assert!(torch.items.is_empty());

    // The activity feed: newest first, by run, kind and node.
    let feed: Vec<ActivityItem> = h.all(&format!("/v1/activity?run={}", run.id)).await;
    assert!(feed.windows(2).all(|w| w[0].seq > w[1].seq));
    let kinds: BTreeSet<&str> = feed.iter().map(|i| i.kind.as_str()).collect();
    for k in [
        "run_created",
        "run_state",
        "member_joined",
        "round_completed",
    ] {
        assert!(kinds.contains(k), "{k} in {kinds:?}");
    }
    assert!(
        feed.iter()
            .all(|i| i.run_name.as_deref() == Some("test run"))
    );
    assert_eq!(
        feed.iter().filter(|i| i.kind == "round_completed").count(),
        6
    );
    let completed = feed
        .iter()
        .find(|i| i.kind == "run_state" && i.data["state"] == "completed")
        .expect("the run's completion");
    assert_eq!(completed.data["from"], "running");
    let enrolled: Page<ActivityItem> = h.get("/v1/activity?kind=node_enrolled").await;
    assert_eq!(enrolled.items.len(), 2);
    assert!(enrolled.items.iter().all(|i| i.node_name.is_some()));
    let of_node: Vec<ActivityItem> = h.all(&format!("/v1/activity?node={}", b.node_id)).await;
    assert!(of_node.iter().any(|i| i.kind == "member_joined"));
    let created: Page<ActivityItem> = h.get("/v1/activity?kind=dataset_created").await;
    assert_eq!(created.items.len(), 1);
    // Paging the whole feed: every line once.
    let mut seqs = Vec::new();
    let mut url = "/v1/activity?limit=3".to_string();
    loop {
        let page: Page<ActivityItem> = h.get(&url).await;
        seqs.extend(page.items.iter().map(|i| i.seq));
        match page.next_cursor {
            Some(c) => url = format!("/v1/activity?limit=3&cursor={c}"),
            None => break,
        }
    }
    let distinct: BTreeSet<u64> = seqs.iter().copied().collect();
    assert_eq!(distinct.len(), seqs.len());
    // 2 enrolled, 1 dataset, 2 runs created and 2 × 2 states, 3 joins, 7 rounds.
    assert_eq!(seqs.len(), 19, "{seqs:?}");
    // Activity lines also arrive as events.
    let kinds = events.await.unwrap();
    assert!(kinds.contains("round_completed"), "{kinds:?}");
    a.stop().await.unwrap();
    b.stop().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_language_model_trains_on_text() {
    let h = Harness::start().await;
    let a = h.spawn_agent("a", toy(1)).await;
    h.wait_online(&[&a.node_id]).await;
    let text: String = (0..200)
        .map(|i| format!("the cat sat on mat number {i}\n"))
        .collect();
    let ds: Dataset = h.post("/v1/datasets", text_dataset("prose", text)).await;
    let version = ds.first.as_ref().unwrap().id.clone();
    let lm_run = |recipe: Recipe| CreateRun {
        name: "lm".into(),
        dataset_version: version.clone(),
        architecture: ArchitectureRef::Template {
            id: "toy_lm".into(),
        },
        recipe,
        nodes: ids(&[&a.node_id]),
        parent: None,
        hypothesis: None,
    };
    // Validation: the window must fit the model, labeled data does not train it.
    let mut long = defaults::lm_recipe();
    long.lm.as_mut().unwrap().seq_len = 4096;
    let (s, body) = status_of(
        &h,
        Method::POST,
        "/v1/runs",
        Some(serde_json::to_value(lm_run(long)).unwrap()),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(body.contains("seq_len"), "{body}");
    let mut small_vocab = defaults::lm_recipe();
    small_vocab.tokenizer.vocab_size = 100;
    assert_eq!(
        status_of(
            &h,
            Method::POST,
            "/v1/runs",
            Some(serde_json::to_value(lm_run(small_vocab)).unwrap())
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    let labeled: Dataset = h
        .post(
            "/v1/datasets",
            CreateDataset {
                name: "labels".into(),
                kind: DatasetKind::Labeled,
                source: DatasetSource::Synthetic {
                    generator: "semantic_toy".into(),
                    records: 50,
                    seed: 1,
                },
            },
        )
        .await;
    let mut wrong = lm_run(defaults::lm_recipe());
    wrong.dataset_version = labeled.first.as_ref().unwrap().id.clone();
    assert_eq!(
        status_of(
            &h,
            Method::POST,
            "/v1/runs",
            Some(serde_json::to_value(wrong).unwrap())
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );

    // A recipe without `lm` gets the defaults.
    let mut recipe = Recipe {
        rounds: 4,
        inner_steps: 5,
        global_batch: 8,
        warmup_rounds: 0,
        eval_every_rounds: 1,
        round_timeout_secs: 30,
        ..defaults::lm_recipe()
    };
    recipe.lm = None;
    let run: Run = h.post("/v1/runs", lm_run(recipe)).await;
    assert_eq!(run.recipe.lm.as_ref().unwrap().seq_len, 256);
    let run = h.wait_state(&run.id, RunState::Completed, T).await;
    // The best round is the lowest held-out loss.
    let rounds = h.rounds(&run.id).await;
    let lowest = rounds
        .iter()
        .filter_map(|r| r.eval.as_ref())
        .min_by(|x, y| x.holdout_loss.total_cmp(&y.holdout_loss))
        .unwrap();
    assert_eq!(run.best.as_ref().unwrap().round, lowest.round);
    assert!(lowest.perplexity.is_some());
    let m = &rounds[0].members[0];
    assert!(m.tokens_per_sec.unwrap() > 0.0, "tokens/s per member");
    assert_eq!(m.engine, EngineKind::Native);
    // Language-model metrics.
    let set: SeriesSet = h
        .get(&format!(
            "/v1/runs/{}/series?names=eval/perplexity,train/tokens_per_sec",
            run.id
        ))
        .await;
    let names: BTreeSet<&str> = set.series.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        BTreeSet::from(["eval/perplexity", "train/tokens_per_sec"])
    );
    // Playground.
    let generated: InferResponse = h
        .post(
            &format!("/v1/runs/{}/infer", run.id),
            serde_json::json!({"op": "generate", "prompt": "the cat", "max_tokens": 4, "temperature": 0.0, "top_k": 1}),
        )
        .await;
    let InferResponse::Generate { text, .. } = generated else {
        panic!("generate: {generated:?}")
    };
    assert!(text.starts_with("the cat"), "{text}");
    let ppl: InferResponse = h
        .post(
            &format!("/v1/runs/{}/infer", run.id),
            serde_json::json!({"op": "perplexity", "text": "the cat sat"}),
        )
        .await;
    assert!(matches!(ppl, InferResponse::Perplexity { value, .. } if value > 0.0));
    let tasks: Page<Run> = h.get("/v1/runs?task=causal_lm").await;
    assert_eq!(tasks.items.len(), 1);
    a.stop().await.unwrap();
}
