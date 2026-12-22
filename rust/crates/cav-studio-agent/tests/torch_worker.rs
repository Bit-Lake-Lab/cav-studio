//! The agent's side of the PyTorch worker, with fake workers (shell scripts
//! that speak the protocol): lines, results, exit codes, stopping, probing.

#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cav_studio_agent::torch::{EngineTrainer, TorchTrainer, WORK_DIR, WORKER_DIR};
use cav_studio_agent::trainer::{InnerInput, TrainError, Trainer};
use cav_studio_agent::trainer_real::RealTrainer;
use cav_studio_engine::Tokenizer;
use cav_studio_engine::data::{self, synth};
use cav_studio_engine::model::Weights;
use cav_studio_engine::vocab::Vocab;
use cav_studio_proto::{
    ArchitectureSpec, DatasetKind, EngineKind, Layer, Shard, StepPoint, Task, TokenizerKind,
    TokenizerSpec, VocabParams, WorkUnit, defaults,
};

struct Fixture {
    dir: tempfile::TempDir,
    unit: WorkUnit,
    dataset: Vec<u8>,
    vocab: Vec<u8>,
    global: Vec<u8>,
}

fn fixture() -> Fixture {
    let content = synth::semantic_toy(DatasetKind::Text, 200, 1);
    let vocab = Vocab::build(
        &content,
        &VocabParams {
            min_count: 1,
            max_size: 1000,
        },
    );
    let spec = ArchitectureSpec {
        schema: 1,
        name: "w2v".into(),
        task: Task::EmbeddingSgns,
        input: None,
        layers: vec![Layer::Embedding {
            dim: 8,
            scale_by_sqrt_dim: false,
        }],
    };
    // SGNS weights by their contract names: the worker is faked, only names and shapes matter.
    let v = vocab.len();
    let mut w = Weights::new();
    w.insert("embedding.weight", vec![v, 8], vec![0.01; v * 8])
        .unwrap();
    w.insert("context.weight", vec![v, 8], vec![0.0; v * 8])
        .unwrap();
    let global = w.to_safetensors();
    let unit = WorkUnit {
        id: "w_1".into(),
        run_id: "r_1".into(),
        round: 1,
        lease_secs: 30,
        architecture: spec,
        recipe: defaults::recipe(Task::EmbeddingSgns),
        dataset_version: "v_1".into(),
        vocab_id: vocab.id(),
        shard: Shard { index: 0, count: 1 },
        steps: 3,
        batch: 4,
        lr: 0.01,
        seed: 5,
        global_step_base: 0,
        num_labels: None,
        engine: EngineKind::Pytorch,
        device: None,
    };
    Fixture {
        dir: tempfile::tempdir().unwrap(),
        unit,
        dataset: data::to_jsonl(&content),
        vocab: vocab.to_json(),
        global,
    }
}

impl Fixture {
    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// A fake `python` running `body` with `$cmd` (probe/train) and `$job`
    /// (the job file) set; `$T` is the test's directory.
    fn worker(&self, body: &str) -> PathBuf {
        let p = self.path().join("python");
        let script = format!(
            "#!/bin/sh\nT='{}'\ncmd=\"$3\"\njob=\"$5\"\ndir=$(dirname \"$job\")\n{body}\n",
            self.path().display()
        );
        std::fs::write(&p, script).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    fn trainer(&self, body: &str) -> TorchTrainer {
        TorchTrainer::with_python(&self.path().join("data"), self.worker(body))
    }

    fn input<'a>(&'a self, abort: Option<&'a AtomicBool>) -> InnerInput<'a> {
        InnerInput {
            unit: &self.unit,
            dataset: &self.dataset,
            vocab: &self.vocab,
            global: &self.global,
            state: Some(b"previous state"),
            abort,
        }
    }
}

const STEPS: &str = r#"
echo '{"type":"start","device":"mps","precision":"fp32","torch":"fake"}'
echo '{"type":"warning","message":"just so you know"}'
echo 'not json, ignored'
for i in 1 2 3; do
  echo "{\"type\":\"step\",\"step\":$i,\"loss\":$((4 - i)).5,\"lr\":0.01,\"examples_per_sec\":100.0,\"tokens_per_sec\":null,\"t\":17}"
done
"#;

const OK: &str = r#"
cp "$job" "$T/job.json"
echo "$PYTHONPATH" > "$T/pythonpath"
cp "$dir/state_in.pt" "$T/state_in"
cp "$dir/shard.safetensors" "$T/shard.safetensors"
cp "$dir/weights_in.safetensors" "$dir/weights_out.safetensors"
printf 'new state' > "$dir/state_out.pt"
echo '{"type":"done","examples":12,"steps":3,"final_loss":1.5,"tokens":null,"device":"mps","precision":"fp32"}'
"#;

#[test]
fn a_unit_runs_through_the_worker() {
    let f = fixture();
    let t = f.trainer(&format!("{STEPS}{OK}"));
    let mut points: Vec<StepPoint> = Vec::new();
    let out = t
        .run_unit(f.input(None), &mut |p| {
            points.push(p);
            true
        })
        .unwrap();
    assert_eq!(points.len(), 3);
    assert_eq!(points[0].step, 1);
    assert_eq!(points[2].loss, 1.5);
    assert_eq!(points[1].examples_per_sec, 100.0);
    assert_eq!(points[1].t, 17);
    assert_eq!(out.weights, f.global);
    assert_eq!((out.examples, out.steps, out.final_loss), (12, 3, 1.5));
    assert_eq!(out.state.as_deref(), Some(&b"new state"[..]));
    assert_eq!(
        std::fs::read(f.path().join("state_in")).unwrap(),
        b"previous state"
    );

    let job: serde_json::Value =
        serde_json::from_slice(&std::fs::read(f.path().join("job.json")).unwrap()).unwrap();
    assert_eq!(job["spec"]["task"], "embedding_sgns");
    assert_eq!(job["recipe"]["sgns"]["window"], 5);
    assert_eq!(
        (job["steps"].as_u64(), job["batch"].as_u64()),
        (Some(3), Some(4))
    );
    assert_eq!(
        (job["lr"].as_f64(), job["seed"].as_u64()),
        (Some(0.01), Some(5))
    );
    assert_eq!(
        job["device"], "cpu",
        "no probe yet and no device in the unit: cpu"
    );
    for k in [
        "shard",
        "weights_in",
        "state_in",
        "weights_out",
        "state_out",
    ] {
        assert!(job[k].as_str().is_some_and(|p| p.contains(WORK_DIR)), "{k}");
    }
    let pythonpath = std::fs::read_to_string(f.path().join("pythonpath")).unwrap();
    let worker = f.path().join("data").join(WORKER_DIR);
    assert!(
        pythonpath.starts_with(worker.to_str().unwrap()),
        "{pythonpath}"
    );
    assert!(worker.join("cav_studio_torch/train.py").exists());
    assert!(worker.join("cav_studio_torch/__main__.py").exists());
    // The work directory is removed afterwards.
    assert!(!f.path().join("data").join(WORK_DIR).join("w_1").exists());

    // The shard is the contract's file: tokens, offsets, counts and the metadata.
    let shard = std::fs::read(f.path().join("shard.safetensors")).unwrap();
    let (_, meta) = safetensors::SafeTensors::read_metadata(&shard).unwrap();
    let meta: serde_json::Value =
        serde_json::from_str(&meta.metadata().as_ref().unwrap()["cav-studio/shard"]).unwrap();
    assert_eq!(meta["task"], "embedding_sgns");
    assert_eq!(meta["max_tokens"], 256);
    let st = safetensors::SafeTensors::deserialize(&shard).unwrap();
    assert_eq!(
        st.tensor("tokens").unwrap().dtype(),
        safetensors::Dtype::I32
    );
    assert_eq!(
        st.tensor("offsets").unwrap().dtype(),
        safetensors::Dtype::I64
    );
    assert_eq!(
        st.tensor("counts").unwrap().shape(),
        &[meta["vocab_size"].as_u64().unwrap() as usize]
    );
    assert_eq!(
        st.tensor("offsets").unwrap().shape(),
        &[meta["records"].as_u64().unwrap() as usize + 1]
    );
}

#[test]
fn exit_code_2_is_the_users_message() {
    let f = fixture();
    let t = f.trainer(
        r#"echo '{"type":"error","message":"tensor layers.2.weight has shape [3, 8]; the architecture needs [4, 8]"}'; exit 2"#,
    );
    let err = t.run_unit(f.input(None), &mut |_| true).unwrap_err();
    assert_eq!(
        err,
        TrainError::Failed(
            "tensor layers.2.weight has shape [3, 8]; the architecture needs [4, 8]".into()
        )
    );
}

#[test]
fn other_failures_say_the_worker_failed() {
    let f = fixture();
    let t = f.trainer(
        "echo 'Traceback (most recent call last):' >&2\necho \"ModuleNotFoundError: No module named 'torch'\" >&2\nexit 1",
    );
    let err = t.run_unit(f.input(None), &mut |_| true).unwrap_err();
    assert_eq!(
        err,
        TrainError::Failed(
            "the PyTorch worker failed: ModuleNotFoundError: No module named 'torch'".into()
        )
    );
    let t = f.trainer(
        r#"echo '{"type":"error","message":"RuntimeError: MPS backend out of memory"}'; exit 1"#,
    );
    let err = t.run_unit(f.input(None), &mut |_| true).unwrap_err();
    assert_eq!(
        err,
        TrainError::Failed(
            "the PyTorch worker failed: RuntimeError: MPS backend out of memory".into()
        )
    );
    let t = f.trainer("echo boom >&2; exit 7");
    let err = t.run_unit(f.input(None), &mut |_| true).unwrap_err();
    assert_eq!(
        err,
        TrainError::Failed("the PyTorch worker exited with code 7: boom".into())
    );
    let t = f.trainer("echo 'killed by the OOM killer' >&2; kill -9 $$");
    let TrainError::Failed(m) = t.run_unit(f.input(None), &mut |_| true).unwrap_err() else {
        panic!("not a failure")
    };
    assert!(m.starts_with("the PyTorch worker was killed"), "{m}");
}

#[test]
fn a_worker_without_a_result_or_with_bad_weights_fails() {
    let f = fixture();
    let t = f.trainer(STEPS);
    let err = t.run_unit(f.input(None), &mut |_| true).unwrap_err();
    assert_eq!(
        err,
        TrainError::Failed("the PyTorch worker ended without a result".into())
    );
    let t = f.trainer(&format!(
        "{STEPS}printf 'junk' > \"$dir/weights_out.safetensors\"\necho '{{\"type\":\"done\",\"examples\":1,\"steps\":1,\"final_loss\":1.0}}'"
    ));
    let TrainError::Failed(m) = t.run_unit(f.input(None), &mut |_| true).unwrap_err() else {
        panic!("not a failure")
    };
    assert!(m.starts_with("the PyTorch worker's weights"), "{m}");
    // Weights of other shapes are refused before they reach the control.
    let mut w = Weights::new();
    w.insert("embedding.weight", vec![2, 2], vec![0.0; 4])
        .unwrap();
    std::fs::write(f.path().join("other.safetensors"), w.to_safetensors()).unwrap();
    let t = f.trainer(
        r#"cp "$T/other.safetensors" "$dir/weights_out.safetensors"
echo '{"type":"done","examples":1,"steps":1,"final_loss":1.0}'"#,
    );
    let TrainError::Failed(m) = t.run_unit(f.input(None), &mut |_| true).unwrap_err() else {
        panic!("not a failure")
    };
    assert!(m.contains("other names or shapes"), "{m}");
}

fn alive(pid: &str) -> bool {
    std::process::Command::new("kill")
        .args(["-0", pid])
        .status()
        .is_ok_and(|s| s.success())
}

#[test]
fn abort_terminates_the_worker() {
    let f = fixture();
    let t = f.trainer(&format!("echo $$ > \"$T/pid\"\n{STEPS}\nsleep 30\n{OK}"));
    let abort = Arc::new(AtomicBool::new(false));
    let steps = Arc::new(AtomicUsize::new(0));
    let (a2, s2) = (abort.clone(), steps.clone());
    // The lease is lost while the worker is busy (here: asleep after 3 steps).
    std::thread::spawn(move || {
        while s2.load(Ordering::SeqCst) < 3 {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(200));
        a2.store(true, Ordering::SeqCst);
    });
    // Timed from the first step: starting a new script can take seconds on
    // macOS (it is checked on first run); the worker sleeps 30 s after its steps.
    let mut first: Option<Instant> = None;
    let err = t
        .run_unit(f.input(Some(&abort)), &mut |_| {
            first.get_or_insert_with(Instant::now);
            steps.fetch_add(1, Ordering::SeqCst);
            true
        })
        .unwrap_err();
    assert_eq!(err, TrainError::Aborted);
    assert_eq!(steps.load(Ordering::SeqCst), 3);
    let took = first.unwrap().elapsed();
    assert!(took < Duration::from_secs(10), "{took:?}");
    let pid = std::fs::read_to_string(f.path().join("pid")).unwrap();
    assert!(!alive(pid.trim()), "the worker {pid} still runs");
    assert!(!f.path().join("data").join(WORK_DIR).join("w_1").exists());
}

#[test]
fn a_step_callback_saying_stop_terminates_the_worker() {
    let f = fixture();
    let t = f.trainer(&format!("{STEPS}\nsleep 30\n{OK}"));
    let mut seen = 0;
    let mut first: Option<Instant> = None;
    let err = t
        .run_unit(f.input(None), &mut |_| {
            first.get_or_insert_with(Instant::now);
            seen += 1;
            seen < 2
        })
        .unwrap_err();
    assert_eq!(err, TrainError::Aborted);
    assert_eq!(seen, 2);
    // Not the 30 s the worker would still sleep (timed from its first step).
    let took = first.unwrap().elapsed();
    assert!(took < Duration::from_secs(10), "{took:?}");
}

#[test]
fn a_missing_python_is_reported() {
    let f = fixture();
    let t = TorchTrainer::with_python(&f.path().join("data"), f.path().join("no-such-python"));
    let TrainError::Failed(m) = t.run_unit(f.input(None), &mut |_| true).unwrap_err() else {
        panic!("not a failure")
    };
    assert!(
        m.starts_with("the PyTorch engine is not available: cannot start"),
        "{m}"
    );
    assert!(t.probe().is_err());
}

const PROBE: &str = r#"
if [ "$cmd" = probe ]; then
  echo '{"kind":"pytorch","version":"torch 9.9.9","devices":[{"kind":"mps","id":"mps","name":"Apple GPU","mem_bytes":1000,"tflops":7.5,"tflops_bf16":13.0},{"kind":"cpu","id":"cpu","name":"CPU","mem_bytes":null,"tflops":0.5}]}'
  exit 0
fi
"#;

#[test]
fn engines_list_native_and_the_probed_pytorch() {
    let f = fixture();
    let torch = f.trainer(&format!("{PROBE}{STEPS}{OK}"));
    let et = EngineTrainer::new(Arc::new(RealTrainer::default()), torch);
    let engines = et.engines(120.0);
    assert_eq!(engines.len(), 2);
    assert_eq!(engines[0].kind, EngineKind::Native);
    assert!(engines[0].version.starts_with("candle "));
    assert_eq!(engines[0].devices[0].id, "cpu");
    assert_eq!(engines[0].devices[0].tflops, Some(0.12));
    assert_eq!(engines[1].kind, EngineKind::Pytorch);
    assert_eq!(engines[1].version, "torch 9.9.9");
    assert_eq!(
        cav_studio_agent::trainer::accelerator_tflops(&engines),
        Some(7.5)
    );
    // A unit without a device goes to the first accelerator of the probe.
    assert_eq!(et.device_for(&f.unit), "mps");
    let mut cpu_unit = f.unit.clone();
    cpu_unit.device = Some("cpu".into());
    assert_eq!(et.device_for(&cpu_unit), "cpu");
    let mut native = f.unit.clone();
    native.engine = EngineKind::Native;
    assert_eq!(et.device_for(&native), "cpu");
    // The unit is dispatched to the worker, which got the probed device.
    let out = et
        .run_inner(f.input(None), &mut |_| true)
        .expect("pytorch unit");
    assert_eq!(out.steps, 3);
    let job: serde_json::Value =
        serde_json::from_slice(&std::fs::read(f.path().join("job.json")).unwrap()).unwrap();
    assert_eq!(job["device"], "mps");
}

#[test]
fn without_pytorch_only_native_is_listed() {
    let f = fixture();
    let torch = f.trainer("echo \"ModuleNotFoundError: No module named 'torch'\" >&2; exit 1");
    let et = EngineTrainer::new(Arc::new(RealTrainer::default()), torch);
    let engines = et.engines(50.0);
    assert_eq!(engines.len(), 1);
    assert_eq!(engines[0].kind, EngineKind::Native);
    assert_eq!(
        cav_studio_agent::trainer::accelerator_tflops(&engines),
        None
    );
    assert_eq!(
        et.torch().probe().unwrap_err(),
        "ModuleNotFoundError: No module named 'torch'"
    );
}

#[test]
fn language_model_units_get_the_engines_shard() {
    let mut f = fixture();
    let content = synth::semantic_toy(DatasetKind::Text, 200, 1);
    let spec = TokenizerSpec {
        kind: TokenizerKind::Char,
        vocab_size: 0,
    };
    let params = VocabParams {
        min_count: 1,
        max_size: 1000,
    };
    let tok = Tokenizer::build(&content, &spec, &params, Task::CausalLm).unwrap();
    f.unit.architecture.task = Task::CausalLm;
    f.unit.recipe = defaults::recipe(Task::CausalLm);
    f.unit.vocab_id = tok.id();
    f.vocab = tok.to_json();
    let t = f.trainer(OK);
    t.run_unit(f.input(None), &mut |_| true).unwrap();
    let shard = std::fs::read(f.path().join("shard.safetensors")).unwrap();
    let (_, meta) = safetensors::SafeTensors::read_metadata(&shard).unwrap();
    let meta: serde_json::Value =
        serde_json::from_str(&meta.metadata().as_ref().unwrap()["cav-studio/shard"]).unwrap();
    assert_eq!(meta["task"], "causal_lm");
    assert_eq!(meta["seq_len"], 256);
    assert_eq!(meta["vocab_size"], tok.len());
    assert_eq!(meta["eos_id"], tok.eos_id());
}
