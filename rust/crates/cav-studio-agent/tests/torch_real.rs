//! The real PyTorch worker on the engine's templates: opt-in, run when
//! `CAV_STUDIO_PYTHON` names a Python with PyTorch (`setup-torch` makes one).
//!
//! Each trainable template runs a unit on the native engine and on the
//! worker from the same global weights; the worker must accept the native
//! weights, learn (loss falls), hand back weights of the same names and
//! shapes, and keep its optimizer state across rounds. SGNS starts from zero
//! context vectors, so both engines' first loss is exactly (1 + k)·ln 2.
//!
//! Exact first-batch parity (`train::first_batch_loss`) waits for the
//! engine's contract-v2 work.

use std::path::PathBuf;
use std::sync::Arc;

use cav_studio_agent::torch::{EngineTrainer, TorchTrainer};
use cav_studio_agent::trainer::{InnerInput, InnerResult, Trainer};
use cav_studio_agent::trainer_real::{RealTrainer, kind_for};
use cav_studio_engine::data::{self, synth};
use cav_studio_engine::model::{self, Weights};
use cav_studio_engine::templates;
use cav_studio_engine::vocab::Vocab;
use cav_studio_proto::{EngineKind, Shard, StepPoint, Task, Template, VocabParams, WorkUnit};

fn python() -> Option<PathBuf> {
    let p = std::env::var_os("CAV_STUDIO_PYTHON").filter(|p| !p.is_empty())?;
    Some(PathBuf::from(p))
}

struct Case {
    unit: WorkUnit,
    dataset: Vec<u8>,
    vocab: Vec<u8>,
    global: Vec<u8>,
}

fn case(t: &Template) -> Case {
    let task = t.spec.task;
    let content = synth::semantic_toy(kind_for(task), 400, 3);
    let vocab = Vocab::build(
        &content,
        &VocabParams {
            min_count: 1,
            max_size: 5000,
        },
    );
    let global = model::init(&t.spec, &vocab, None, 7)
        .unwrap()
        .to_safetensors();
    let mut recipe = t.presets.get("quick").cloned().unwrap();
    recipe.precision = cav_studio_proto::Precision::Fp32;
    let unit = WorkUnit {
        id: format!("w_{}", t.id),
        run_id: format!("r_{}", t.id),
        round: 1,
        lease_secs: 60,
        architecture: t.spec.clone(),
        recipe,
        dataset_version: format!("v_{}", t.id),
        vocab_id: vocab.id(),
        shard: Shard { index: 0, count: 1 },
        steps: 40,
        batch: 32,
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
        unit,
        dataset: data::to_jsonl(&content),
        vocab: vocab.to_json(),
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
        .unwrap_or_else(|e| panic!("{}: {e:?}", unit.id));
    (out, points)
}

fn mean(p: &[StepPoint]) -> f64 {
    p.iter().map(|p| p.loss).sum::<f64>() / p.len() as f64
}

#[test]
fn templates_train_on_the_real_worker_like_on_the_native_engine() {
    let Some(py) = python() else {
        eprintln!("skipped: set CAV_STUDIO_PYTHON to a Python with PyTorch");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let torch = TorchTrainer::with_python(dir.path(), py);
    let info = torch.probe().expect("the worker's probe");
    let mps = info.devices.iter().any(|d| d.id == "mps");
    let trainer = EngineTrainer::new(Arc::new(RealTrainer::default()), torch);

    for t in templates::all()
        .iter()
        .filter(|t| t.trainable_with.contains(&EngineKind::Native))
    {
        let c = case(t);
        let mut native_unit = c.unit.clone();
        native_unit.engine = EngineKind::Native;
        let (native, native_points) = run(&trainer, &c, &native_unit, None);
        let (torch, points) = run(&trainer, &c, &c.unit, None);
        assert_eq!(points.len(), 40, "{}", t.id);
        let g = Weights::from_safetensors(&c.global).unwrap();
        let w = Weights::from_safetensors(&torch.weights).unwrap();
        assert!(w.same_shapes(&g) && w.all_finite(), "{}", t.id);
        assert_ne!(torch.weights, c.global, "{}: the weights moved", t.id);
        let (first, last) = (mean(&points[..5]), mean(&points[35..]));
        let (nfirst, nlast) = (mean(&native_points[..5]), mean(&native_points[35..]));
        eprintln!(
            "{}: pytorch {first:.4} -> {last:.4} (final {:.4}); native {nfirst:.4} -> {nlast:.4} (final {:.4})",
            t.id, torch.final_loss, native.final_loss
        );
        assert!(last < first, "{}: the worker's loss did not fall", t.id);
        // Same math, same start: the losses keep the same scale.
        let rel = (first - nfirst).abs() / nfirst;
        assert!(rel < 0.25, "{}: first losses {first} vs {nfirst}", t.id);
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

        if mps && t.spec.task != Task::EmbeddingSgns {
            let mut on_mps = c.unit.clone();
            on_mps.device = Some("mps".into());
            let (gpu, gpu_points) = run(&trainer, &c, &on_mps, None);
            let rel = (gpu_points[0].loss - points[0].loss).abs() / points[0].loss;
            eprintln!(
                "{}: mps first {:.5} vs cpu {:.5}, final {:.4}",
                t.id, gpu_points[0].loss, points[0].loss, gpu.final_loss
            );
            assert!(rel < 1e-3, "{}: MPS and CPU disagree", t.id);
        }
    }
}
