//! The real PyTorch worker through the agent: opt-in, run when
//! `CAV_STUDIO_PYTHON` names a Python with PyTorch (`setup-torch` makes one),
//! skipped otherwise.
//!
//! A template of every task (the language model on text and on
//! prompt/answer pairs) runs a unit on the native engine and on the worker,
//! through [`EngineTrainer`] as the agent does: the shard comes from the
//! engine's `shard::export`, the worker must accept the native weights, learn
//! (loss falls), hand back weights of the same names and shapes, keep its
//! optimizer state across rounds, and agree with the CPU on MPS; all those
//! units go to one `serve` process, as an agent's would. SGNS starts
//! from zero context vectors, so both engines' first loss is exactly
//! (1 + k)·ln 2. Exact first-batch parity of every template is
//! `torch_parity.rs`.

use std::path::PathBuf;
use std::sync::Arc;

use cav_studio_agent::torch::{EngineTrainer, TorchTrainer};
use cav_studio_agent::trainer::{InnerInput, InnerResult, Trainer};
use cav_studio_agent::trainer_real::RealTrainer;
use cav_studio_engine::model::{self, Weights};
use cav_studio_engine::proto::{DatasetKind, DatasetSource, Precision, TextSplit};
use cav_studio_engine::{Lang, Tokenizer, data, templates};
use cav_studio_proto::{EngineKind, Shard, StepPoint, Task, Template, WorkUnit};

const STEPS: u32 = 30;

fn python() -> Option<PathBuf> {
    let p = std::env::var_os("CAV_STUDIO_PYTHON").filter(|p| !p.is_empty())?;
    Some(PathBuf::from(p))
}

/// Template id and the dataset it trains on (`None`: the template's kind,
/// synthetic).
const CASES: &[(&str, Option<DatasetKind>)] = &[
    ("word2vec", None),
    ("sentence-encoder", None),
    ("bow-classifier", None),
    ("transformer-classifier", None),
    ("llama-tiny", Some(DatasetKind::Text)),
    ("llama-tiny", Some(DatasetKind::Pairs)),
    ("mamba-tiny", Some(DatasetKind::Text)),
];

struct Case {
    name: String,
    unit: WorkUnit,
    dataset: Vec<u8>,
    vocab: Vec<u8>,
    global: Vec<u8>,
}

fn stories() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../samples/llm/stories/en/stories.txt"
    );
    let text = std::fs::read_to_string(path).expect("samples/llm/stories/en/stories.txt");
    let mut end = 100_000.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn case(t: &Template, kind: Option<DatasetKind>) -> Case {
    let task = t.spec.task;
    let synthetic = |records| DatasetSource::Synthetic {
        generator: "semantic_toy".into(),
        records,
        seed: 3,
    };
    let (kind, src) = match (task, kind) {
        (Task::CausalLm, Some(DatasetKind::Text)) => (
            DatasetKind::Text,
            DatasetSource::Text {
                text: stories(),
                split: TextSplit::Paragraphs,
            },
        ),
        (_, Some(k)) => (k, synthetic(400)),
        (_, None) => (t.dataset_kind.expect("a dataset kind"), synthetic(400)),
    };
    let content = data::from_source(kind, &src, 0.1, 1).unwrap();
    let mut recipe = t.presets.get("quick").cloned().unwrap();
    recipe.precision = Precision::Fp32;
    let tok = Tokenizer::build(&content, &recipe.tokenizer, &recipe.vocab, task).unwrap();
    let global = model::init(&t.spec, &tok, None, 7)
        .unwrap()
        .to_safetensors();
    let name = format!("{} ({kind:?})", t.id);
    let tag = format!("{}-{kind:?}", t.id).to_lowercase();
    let unit = WorkUnit {
        id: format!("w_{tag}"),
        run_id: format!("r_{tag}"),
        round: 1,
        lease_secs: 60,
        architecture: t.spec.clone(),
        recipe,
        dataset_version: format!("v_{tag}"),
        vocab_id: tok.id(),
        shard: Shard { index: 0, count: 1 },
        steps: STEPS,
        batch: if task == Task::CausalLm { 8 } else { 32 },
        lr: match task {
            Task::EmbeddingSgns => 0.02,
            _ => 0.003,
        },
        seed: 11,
        global_step_base: 0,
        num_labels: None,
        engine: EngineKind::Pytorch,
        device: Some("cpu".into()),
    };
    Case {
        name,
        unit,
        dataset: data::to_jsonl(&content),
        vocab: tok.to_json(),
        global,
    }
}

fn run(
    t: &dyn Trainer,
    c: &Case,
    unit: &WorkUnit,
    state: Option<&[u8]>,
) -> (InnerResult, Vec<StepPoint>) {
    let mut points = Vec::new();
    let out = t
        .run_inner(
            InnerInput {
                unit,
                dataset: &c.dataset,
                vocab: &c.vocab,
                global: &c.global,
                state,
                abort: None,
            },
            &mut |p| {
                points.push(p);
                true
            },
        )
        .unwrap_or_else(|e| panic!("{}: {e:?}", c.name));
    (out, points)
}

fn mean(p: &[StepPoint]) -> f64 {
    p.iter().map(|p| p.loss).sum::<f64>() / p.len() as f64
}

#[test]
fn templates_train_on_the_real_worker_like_on_the_native_engine() {
    let Some(py) = python() else {
        eprintln!(
            "torch_real skipped: CAV_STUDIO_PYTHON is not set (point it at a Python with \
             PyTorch, e.g. the venv `cav-studio-agent setup-torch` makes)"
        );
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let torch = TorchTrainer::with_python(dir.path(), py);
    let info = torch.probe().expect("the worker's probe");
    let mps = info.devices.iter().any(|d| d.id == "mps");
    let trainer = EngineTrainer::new(Arc::new(RealTrainer::default()), torch);

    let catalog = templates::all(Lang::En);
    let mut worker: Option<u32> = None;
    for &(id, kind) in CASES {
        let t = catalog
            .iter()
            .find(|t| t.id == id)
            .unwrap_or_else(|| panic!("no template {id}"));
        assert!(
            t.trainable_with.contains(&EngineKind::Native)
                && t.trainable_with.contains(&EngineKind::Pytorch),
            "{id}: {:?}",
            t.trainable_with
        );
        let c = case(t, kind);
        let mut native_unit = c.unit.clone();
        native_unit.engine = EngineKind::Native;
        let (native, native_points) = run(&trainer, &c, &native_unit, None);
        let (torch, points) = run(&trainer, &c, &c.unit, None);
        assert_eq!(points.len(), STEPS as usize, "{}", c.name);
        let g = Weights::from_safetensors(&c.global).unwrap();
        let w = Weights::from_safetensors(&torch.weights).unwrap();
        assert!(w.same_shapes(&g) && w.all_finite(), "{}", c.name);
        assert_ne!(torch.weights, c.global, "{}: the weights moved", c.name);
        let (first, last) = (mean(&points[..5]), mean(&points[points.len() - 5..]));
        let (nfirst, nlast) = (
            mean(&native_points[..5]),
            mean(&native_points[native_points.len() - 5..]),
        );
        eprintln!(
            "{}: pytorch {first:.4} -> {last:.4} (final {:.4}); native {nfirst:.4} -> {nlast:.4} (final {:.4})",
            c.name, torch.final_loss, native.final_loss
        );
        assert!(last < first, "{}: the worker's loss did not fall", c.name);
        // Same math, same start: the losses keep the same scale.
        let rel = (first - nfirst).abs() / nfirst;
        assert!(rel < 0.25, "{}: first losses {first} vs {nfirst}", c.name);
        if t.spec.task == Task::EmbeddingSgns {
            let k = c.unit.recipe.sgns.as_ref().map_or(5, |s| s.negatives) as f64;
            let exact = (1.0 + k) * std::f64::consts::LN_2;
            assert!((points[0].loss - exact).abs() < 1e-5, "{}", points[0].loss);
            assert!(
                (native_points[0].loss - exact).abs() < 1e-5,
                "{}",
                native_points[0].loss
            );
        }

        // Round 2 continues from the worker's optimizer state.
        let state = torch.state.clone().expect("the worker's optimizer state");
        let mut next = c.unit.clone();
        next.round = 2;
        let (again, _) = run(&trainer, &c, &next, Some(&state));
        assert!(again.final_loss.is_finite());
        // Every unit, of every template and device, went to one worker.
        let pid = trainer.torch().worker_pid().expect("the worker is kept");
        assert_eq!(*worker.get_or_insert(pid), pid, "{}", c.name);

        if mps && t.spec.task != Task::EmbeddingSgns {
            let mut on_mps = c.unit.clone();
            on_mps.device = Some("mps".into());
            let (gpu, gpu_points) = run(&trainer, &c, &on_mps, None);
            let rel = (gpu_points[0].loss - points[0].loss).abs() / points[0].loss;
            eprintln!(
                "{}: mps first {:.5} vs cpu {:.5}, final {:.4}",
                c.name, gpu_points[0].loss, points[0].loss, gpu.final_loss
            );
            assert!(rel < 1e-3, "{}: MPS and CPU disagree", c.name);
        }
    }
}
