//! Parity of the PyTorch worker with the native engine (docs/ARCHITECTURE.md
//! § "Tensor names and math"): for every template both engines can train,
//! the worker's `loss` (first-batch loss in the canonical order, fp32) must
//! equal the engine's `train::first_batch_loss` within 1e-4 relative, at the
//! initial weights and at weights the native engine trained for a few steps
//! (so the forward pass is compared away from near-uniform outputs). Runs on
//! the CPU and, when the probe lists it, on the first accelerator.
//!
//! Opt-in: it runs when `CAV_STUDIO_PYTHON` names a Python with PyTorch
//! (`cav-studio-agent setup-torch` makes one) and is skipped otherwise:
//!
//! ```text
//! CAV_STUDIO_PYTHON=… cargo test --release -p cav-studio-agent --test torch_parity -- --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::process::Command;

use cav_studio_agent::torch::{TorchTrainer, install_worker};
use cav_studio_engine::data;
use cav_studio_engine::model;
use cav_studio_engine::pretrained::{self, Source};
use cav_studio_engine::proto::{
    DatasetKind, DatasetSource, DeviceKind, EngineKind, Precision, Shard, Task, TextSplit,
};
use cav_studio_engine::train::{self, InnerJob};
use cav_studio_engine::{Lang, Tokenizer, shard, templates};
use serde_json::{Value, json};

const BATCH: u32 = 8;
const TOLERANCE: f64 = 1e-4;

fn python() -> Option<PathBuf> {
    std::env::var_os("CAV_STUDIO_PYTHON")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

fn stories() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../samples/llm/stories/en/stories.txt"
    );
    let text = std::fs::read_to_string(path).expect("samples/llm/stories/en/stories.txt");
    // Enough for a tokenizer and many windows; the whole file only slows the test.
    let mut end = 200_000.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn source(task: Task, kind: Option<DatasetKind>, stories: &str) -> (DatasetKind, DatasetSource) {
    let synthetic = DatasetSource::Synthetic {
        generator: "semantic_toy".into(),
        records: 600,
        seed: 1,
    };
    match (task, kind) {
        (Task::CausalLm, _) => (
            DatasetKind::Text,
            DatasetSource::Text {
                text: stories.to_string(),
                split: TextSplit::Paragraphs,
            },
        ),
        (_, Some(k)) => (k, synthetic),
        (_, None) => (DatasetKind::Text, synthetic),
    }
}

/// The worker's first-batch loss of `weights` on `device`.
fn worker_loss(
    python: &Path,
    worker: &Path,
    dir: &Path,
    job: &Value,
    weights: &Path,
    device: &str,
) -> f64 {
    let mut job = job.clone();
    job["weights_in"] = json!(weights);
    job["device"] = json!(device);
    let path = dir.join(format!("job-{device}.json"));
    std::fs::write(&path, serde_json::to_vec(&job).unwrap()).unwrap();
    let out = Command::new(python)
        .args(["-m", "cav_studio_torch", "loss", "--job"])
        .arg(&path)
        .env("PYTHONPATH", worker)
        .output()
        .expect("running the worker");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let last: Value = stdout
        .lines()
        .rev()
        .find_map(|l| serde_json::from_str(l).ok())
        .unwrap_or_else(|| panic!("no output: {}", String::from_utf8_lossy(&out.stderr)));
    assert_eq!(last["type"], "loss", "{last}");
    last["value"].as_f64().expect("a loss")
}

#[test]
fn the_worker_computes_the_engines_first_batch_loss_for_every_template() {
    let Some(py) = python() else {
        eprintln!(
            "torch_parity skipped: CAV_STUDIO_PYTHON is not set (point it at a Python with \
             PyTorch, e.g. the venv `cav-studio-agent setup-torch` makes)"
        );
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let probe = TorchTrainer::with_python(tmp.path(), py.clone())
        .probe()
        .expect("the worker's probe");
    let mut devices = vec!["cpu".to_string()];
    if let Some(d) = probe.devices.iter().find(|d| d.kind != DeviceKind::Cpu) {
        devices.push(d.id.clone());
    }
    let worker = install_worker(tmp.path()).unwrap();
    let text = stories();
    let mut checked = 0;
    let mut failures = Vec::new();
    for t in templates::all(Lang::En) {
        if !(t.trainable_with.contains(&EngineKind::Native)
            && t.trainable_with.contains(&EngineKind::Pytorch))
        {
            continue;
        }
        let task = t.spec.task;
        let mut recipe = t.presets.get("quick").cloned().expect("a quick preset");
        recipe.precision = Precision::Fp32;
        let (kind, src) = source(task, t.dataset_kind, &text);
        let content = data::from_source(kind, &src, 0.1, 1).unwrap();
        let tok = Tokenizer::build(&content, &recipe.tokenizer, &recipe.vocab, task).unwrap();
        let init = model::init(&t.spec, &tok, None, 3).unwrap();
        let shard_id = Shard { index: 0, count: 1 };
        let job = InnerJob {
            spec: &t.spec,
            recipe: &recipe,
            vocab: &tok,
            data: &content,
            shard: shard_id.clone(),
            steps: 10,
            batch: 16,
            lr: 1e-3,
            seed: 5,
        };
        let trained = train::run_inner(&job, &init, None, &mut |_| true)
            .unwrap()
            .weights;
        let first = InnerJob {
            batch: BATCH,
            ..job
        };

        let dir = tmp.path().join(&t.id);
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, bytes: Vec<u8>| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p
        };
        let shard_path = file(
            "shard.safetensors",
            shard::export(&t.spec, &recipe, &tok, &content, shard_id, None).unwrap(),
        );
        let init_path = file("init.safetensors", init.to_safetensors());
        let trained_path = file("trained.safetensors", trained.to_safetensors());
        let worker_job = json!({
            "spec": t.spec, "recipe": recipe, "steps": 1, "batch": BATCH, "lr": 1e-3,
            "seed": 5, "num_labels": null, "shard": shard_path, "state_in": null,
            "weights_out": dir.join("out.safetensors"), "state_out": dir.join("state.pt"),
            "threads": null,
        });
        for (what, w, path) in [
            ("initial", &init, &init_path),
            ("trained", &trained, &trained_path),
        ] {
            let native = train::first_batch_loss(&first, w).unwrap();
            for device in &devices {
                let torch = worker_loss(&py, &worker, &dir, &worker_job, path, device);
                let rel = (torch - native).abs() / native.abs().max(1e-12);
                eprintln!(
                    "{:24} {what:8} {device:6} native {native:.6}  pytorch {torch:.6}  rel {rel:.1e}",
                    t.id
                );
                if rel.is_nan() || rel >= TOLERANCE {
                    failures.push(format!("{} {what} on {device}: {native} vs {torch}", t.id));
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no template is trainable by both engines");
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The same for models imported from other people's weights, with their
/// tokenizers (the engine's own tests compare them with `transformers`).
#[test]
fn the_worker_computes_the_engines_loss_for_pretrained_bases() {
    let Some(py) = python() else {
        eprintln!("torch_parity skipped: CAV_STUDIO_PYTHON is not set");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let probe = TorchTrainer::with_python(tmp.path(), py.clone())
        .probe()
        .expect("the worker's probe");
    let devices: Vec<String> = probe.devices.iter().map(|d| d.id.clone()).collect();
    let worker = install_worker(tmp.path()).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../cav-studio-engine/tests/fixtures/pretrained");
    // Texts longer than the 24 tokens the runs read, and a short one.
    let words = "the red cat runs to the house by the sea and a boat on the river at night ";
    let rows: String = (0..8)
        .map(|i| {
            let long = words.repeat(1 + i % 3);
            let text = if i == 0 { "a cat" } else { long.as_str() };
            let label = if i % 2 == 0 { "no" } else { "yes" };
            json!({"text": text, "label": label, "a": long, "b": format!("boat {i}")})
        })
        .map(|v| v.to_string() + "\n")
        .collect();
    let failures = std::sync::Mutex::new(Vec::new());
    let check = |name: &str| {
        let base = pretrained::import(&fixtures.join(name), name).unwrap();
        // What a decoder starts besides a language model shares its body.
        for s in base.specs.iter().take(2) {
            let spec = pretrained::spec_for(&base.specs, Some(s.task), Some(24)).unwrap();
            let kind = match spec.task {
                Task::Classifier => DatasetKind::Labeled,
                Task::EmbeddingContrastive => DatasetKind::Pairs,
                _ => DatasetKind::Text,
            };
            let src = DatasetSource::Jsonl {
                jsonl: rows.clone(),
            };
            let content = data::from_source(kind, &src, 0.0, 1).unwrap();
            let tok = base.tokenizer.retarget(&content, spec.task);
            let from = Source {
                spec: &base.specs[0],
                weights: &base.weights,
                labels: &base.labels,
                reuse_head: true,
            };
            let w = pretrained::warm_start(&from, &spec, &tok, None, 3).unwrap();
            let mut recipe = cav_studio_engine::proto::defaults::recipe(spec.task);
            recipe.precision = Precision::Fp32;
            if let Some(lm) = &mut recipe.lm {
                lm.seq_len = 24;
            }
            let shard_id = Shard { index: 0, count: 1 };
            let job = InnerJob {
                spec: &spec,
                recipe: &recipe,
                vocab: &tok,
                data: &content,
                shard: shard_id.clone(),
                steps: 1,
                batch: 4,
                lr: 1e-3,
                seed: 5,
            };
            let native = train::first_batch_loss(&job, &w).unwrap();
            let dir = tmp.path().join(format!("{name}-{:?}", spec.task));
            std::fs::create_dir_all(&dir).unwrap();
            let bytes = shard::export(&spec, &recipe, &tok, &content, shard_id, None).unwrap();
            std::fs::write(dir.join("shard.safetensors"), bytes).unwrap();
            let weights = dir.join("w.safetensors");
            std::fs::write(&weights, w.to_safetensors()).unwrap();
            let worker_job = json!({
                "spec": spec, "recipe": recipe, "steps": 1, "batch": 4, "lr": 1e-3,
                "seed": 5, "num_labels": null, "shard": dir.join("shard.safetensors"),
                "state_in": null, "weights_out": dir.join("out.safetensors"),
                "state_out": dir.join("state.pt"), "threads": null,
            });
            for device in &devices {
                let torch = worker_loss(&py, &worker, &dir, &worker_job, &weights, device);
                let rel = (torch - native).abs() / native.abs().max(1e-12);
                eprintln!(
                    "{name:12} {:?} {device} native {native:.6} pytorch {torch:.6} rel {rel:.1e}",
                    spec.task
                );
                if rel.is_nan() || rel >= TOLERANCE {
                    failures.lock().unwrap().push(format!(
                        "{name} {:?} on {device}: {native} vs {torch}",
                        spec.task
                    ));
                }
            }
        }
    };
    let names = [
        "modernbert",
        "bert",
        "xlm-roberta",
        "llama",
        "mistral",
        "qwen2",
        "qwen3",
    ];
    // Most of the time goes to starting Python: a few at once.
    let check = &check;
    std::thread::scope(|scope| {
        for part in names.chunks(2) {
            scope.spawn(move || part.iter().for_each(|n| check(n)));
        }
    });
    let failures = failures.into_inner().unwrap();
    assert!(failures.is_empty(), "{failures:#?}");
}
