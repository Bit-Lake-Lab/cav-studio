//! Runs that start from a pretrained base: import, train, use, continue as
//! another task. The base is a tiny random model of the engine's fixtures.

mod common;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use cav_studio_agent::trainer_real::RealTrainer;
use cav_studio_control::engine_real::RealEngine;
use cav_studio_proto::*;
use common::*;
use reqwest::{Method, StatusCode};
use serde_json::{Value, json};

const WAIT: Duration = Duration::from_secs(60);

fn fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../cav-studio-engine/tests/fixtures/pretrained")
        .join(name)
        .to_str()
        .unwrap()
        .to_string()
}

async fn import(h: &Harness, name: &str) -> PretrainedBase {
    let source = BaseSource::Path {
        path: fixture(name),
    };
    h.post(
        "/v1/bases",
        CreateBase {
            name: format!("tiny {name}"),
            source,
        },
    )
    .await
}

async fn dataset(h: &Harness, kind: DatasetKind, rows: Vec<Value>) -> String {
    let jsonl = rows.iter().map(|r| format!("{r}\n")).collect();
    let ds: Dataset = h
        .post(
            "/v1/datasets",
            CreateDataset {
                name: "d".into(),
                kind,
                source: DatasetSource::Jsonl { jsonl },
            },
        )
        .await;
    ds.first.unwrap().id
}

fn animals_or_boats(yes: &str, no: &str) -> Vec<Value> {
    (0..40)
        .map(|i| match i % 2 {
            0 => json!({"text": format!("the red cat {i}"), "label": yes}),
            _ => json!({"text": format!("a boat on the river {i}"), "label": no}),
        })
        .collect()
}

fn recipe(task: Task) -> Recipe {
    Recipe {
        rounds: 3,
        inner_steps: 12,
        global_batch: 8,
        inner_lr: 5e-3,
        warmup_rounds: 0,
        eval_every_rounds: 1,
        ..defaults::recipe(task)
    }
}

fn run(node: &str, data: &str, architecture: ArchitectureRef, task: Task) -> CreateRun {
    CreateRun {
        name: "from a base".into(),
        dataset_version: data.into(),
        architecture,
        recipe: recipe(task),
        nodes: ids(&[node]),
        parent: None,
        hypothesis: None,
    }
}

async fn refused(h: &Harness, path: &str, body: Value) -> String {
    let (status, e) = h.send(Method::POST, path, Some(body)).await;
    let e: Value = serde_json::from_slice(&e).unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST, "{e}");
    e["message"].as_str().unwrap().to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_starts_from_a_base_and_goes_on_as_another_task() {
    let h = Harness::start_with(Arc::new(RealEngine::default())).await;
    let a = h.spawn_agent("a", Arc::new(RealTrainer::default())).await;
    h.wait_online(&[&a.node_id]).await;

    let base = import(&h, "xlm-roberta").await;
    assert_eq!(base.model_type, "xlm-roberta");
    assert_eq!(base.max_len, 32);
    assert_eq!(base.labels, ["sea", "house", "cat"]);
    let lm = import(&h, "llama").await;
    let all: Vec<PretrainedBase> = h.all("/v1/bases?sort=name").await;
    assert_eq!(all, [lm.clone(), base.clone()]);
    let lms: Vec<PretrainedBase> = h.all("/v1/bases?task=causal_lm").await;
    assert_eq!(lms, std::slice::from_ref(&lm));
    let one: PretrainedBase = h.get(&format!("/v1/bases/{}", base.id)).await;
    assert_eq!(one, base);

    // A sentence encoder from the base.
    let pairs = dataset(
        &h,
        DatasetKind::Pairs,
        (0..40)
            .map(|i| json!({"a": format!("the red cat {i}"), "b": format!("red cat {i}")}))
            .collect(),
    )
    .await;
    let start = |task, max_len| ArchitectureRef::Pretrained {
        id: base.id.clone(),
        task,
        max_len,
    };
    let task = Task::EmbeddingContrastive;
    let enc: Run = h
        .post(
            "/v1/runs",
            run(&a.node_id, &pairs, start(Some(task), Some(16)), task),
        )
        .await;
    assert_eq!(enc.recipe.tokenizer.kind, TokenizerKind::Pretrained);
    assert_eq!(enc.vocab_size, Some(base.vocab_size));
    assert_eq!(enc.base.as_ref().unwrap().id, base.id);
    assert_eq!(
        enc.architecture.input,
        Some(InputSpec::Tokens { max_len: 16 })
    );
    h.wait_state(&enc.id, RunState::Completed, WAIT).await;

    // The base is gone; its runs are not.
    let (status, _) = h
        .send(Method::DELETE, &format!("/v1/bases/{}", base.id), None)
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);

    // Its body goes on as a classifier.
    let labels = dataset(&h, DatasetKind::Labeled, animals_or_boats("cat", "boat")).await;
    let task = Task::Classifier;
    let next = CreateRun {
        parent: Some(ParentRef {
            run_id: enc.id.clone(),
            round: 3,
            reset_head: true,
        }),
        ..run(
            &a.node_id,
            &labels,
            ArchitectureRef::Parent { task: Some(task) },
            task,
        )
    };
    let cls: Run = h.post("/v1/runs", &next).await;
    let cls = h.wait_state(&cls.id, RunState::Completed, WAIT).await;
    assert!(cls.last_eval.unwrap().accuracy.unwrap() > 0.9);
    let out: InferResponse = h
        .post(
            &format!("/v1/runs/{}/infer", cls.id),
            json!({"op": "classify", "text": "red cat"}),
        )
        .await;
    let InferResponse::Classify { labels: scores, .. } = out else {
        panic!("{out:?}")
    };
    assert_eq!(scores[0].item, "cat");
    let (_, zip) = h
        .send(Method::GET, &format!("/v1/runs/{}/export", cls.id), None)
        .await;
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(zip)).unwrap();
    let tokenizer: Value = serde_json::from_reader(zip.by_name("tokenizer.json").unwrap()).unwrap();
    assert_eq!(tokenizer["model"]["type"], "BPE");

    // And that one as a classifier of other labels.
    let other = dataset(&h, DatasetKind::Labeled, animals_or_boats("yes", "no")).await;
    let again = CreateRun {
        dataset_version: other.clone(),
        parent: Some(ParentRef {
            run_id: cls.id.clone(),
            round: 3,
            reset_head: true,
        }),
        architecture: ArchitectureRef::Parent { task: None },
        ..next.clone()
    };
    let yes: Run = h.post("/v1/runs", &again).await;
    let yes = h.wait_state(&yes.id, RunState::Completed, WAIT).await;
    assert!(yes.last_eval.unwrap().accuracy.unwrap() > 0.9);

    // A language model from the other base.
    let text = dataset(
        &h,
        DatasetKind::Text,
        (0..40)
            .map(|i| json!({"text": format!("the cat runs to the house {i}")}))
            .collect(),
    )
    .await;
    let task = Task::CausalLm;
    let mut req = run(
        &a.node_id,
        &text,
        ArchitectureRef::Pretrained {
            id: lm.id.clone(),
            task: None,
            max_len: None,
        },
        task,
    );
    req.recipe.lm = Some(LmParams { seq_len: 16 });
    let gen_run: Run = h.post("/v1/runs", &req).await;
    let done = h.wait_state(&gen_run.id, RunState::Completed, WAIT).await;
    let rounds = h.rounds(&gen_run.id).await;
    let loss = |r: &RoundRecord| r.eval.as_ref().unwrap().holdout_loss;
    assert!(loss(&rounds[2]) < loss(&rounds[0]));
    assert!(done.last_eval.unwrap().perplexity.is_some());

    // What cannot be done says why.
    let body = |r: &CreateRun| serde_json::to_value(r).unwrap();
    let mut keep = next.clone();
    keep.parent.as_mut().unwrap().reset_head = false;
    assert!(
        refused(&h, "/v1/runs", body(&keep))
            .await
            .contains("reset_head")
    );
    let mut both = req.clone();
    both.parent = Some(ParentRef {
        run_id: gen_run.id.clone(),
        round: 1,
        reset_head: false,
    });
    assert!(
        refused(&h, "/v1/runs", body(&both))
            .await
            .contains("not both")
    );
    let mut orphan = next.clone();
    orphan.parent = None;
    assert!(
        refused(&h, "/v1/runs", body(&orphan))
            .await
            .contains("parent run")
    );
    let gone = run(&a.node_id, &labels, start(None, None), Task::Classifier);
    assert!(
        refused(&h, "/v1/runs", body(&gone))
            .await
            .contains("unknown pretrained base")
    );
    for path in ["relative/folder", "/no/such/folder"] {
        let body = json!({"name": "x", "source": {"type": "path", "path": path}});
        assert!(refused(&h, "/v1/bases", body).await.contains("folder"));
    }
    for id in [&base.id, "..", "ba_", "ba_..%2f"] {
        let (status, _) = h.send(Method::GET, &format!("/v1/bases/{id}"), None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{id}");
    }
}

/// A ranker: two records per question, one of them the answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_ranker_chooses_its_round_by_what_it_finds() {
    let h = Harness::start_with(Arc::new(RealEngine::default())).await;
    let a = h.spawn_agent("a", Arc::new(RealTrainer::default())).await;
    h.wait_online(&[&a.node_id]).await;
    let base = import(&h, "xlm-roberta").await;
    let rows = |query: bool| {
        (0..40)
            .map(|i| {
                let (text, label) = match i % 2 {
                    0 => (format!("the red cat {i}"), "yes"),
                    _ => (format!("a boat on the river {i}"), "no"),
                };
                let split = if i < 30 { "train" } else { "holdout" };
                let mut row = json!({"text": text, "label": label, "split": split});
                if query {
                    row["query"] = json!(i / 2);
                }
                row
            })
            .collect::<Vec<_>>()
    };
    let ranked = dataset(&h, DatasetKind::Labeled, rows(true)).await;
    let loose = dataset(&h, DatasetKind::Labeled, rows(false)).await;
    let start = || ArchitectureRef::Pretrained {
        id: base.id.clone(),
        task: Some(Task::Classifier),
        max_len: Some(16),
    };
    let with = |data: &str, positive: Option<&str>, best_by| {
        let mut r = run(&a.node_id, data, start(), Task::Classifier);
        r.recipe.selection = Selection {
            best_by,
            positive: positive.map(String::from),
            top_k: 1,
        };
        r
    };
    let refuse = |r: CreateRun| refused(&h, "/v1/runs", serde_json::to_value(r).unwrap());
    let e = refuse(with(&ranked, None, BestBy::TopK)).await;
    assert!(e.contains("needs selection.positive"), "{e}");
    let e = refuse(with(&ranked, Some("maybe"), BestBy::F1)).await;
    assert!(e.contains("no label \"maybe\""), "{e}");
    let e = refuse(with(&loose, Some("yes"), BestBy::TopK)).await;
    assert!(e.contains("to be ranked in"), "{e}");

    let r: Run = h
        .post("/v1/runs", with(&ranked, Some("yes"), BestBy::TopK))
        .await;
    let r = h
        .wait_state(&r.id, RunState::Completed, Duration::from_secs(120))
        .await;
    let evals: Vec<EvalReport> = h
        .rounds(&r.id)
        .await
        .into_iter()
        .filter_map(|r| r.eval)
        .collect();
    assert_eq!(evals.len(), 3);
    for e in &evals {
        // Five held-out questions.
        let lists = e.top_k.unwrap() * 5.0;
        assert!((lists - lists.round()).abs() < 1e-9, "{e:?}");
        assert!((0.0..=1.0).contains(&e.f1.unwrap()), "{e:?}");
    }
    let best = r.best.unwrap();
    let most = evals.iter().filter_map(|e| e.top_k).fold(0.0, f64::max);
    assert_eq!(best.top_k, Some(most));
    assert_eq!(
        best.top_k,
        Some(1.0),
        "the two sorts are easy to tell apart"
    );
}
