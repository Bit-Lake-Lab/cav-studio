//! The PyTorch engine: a Python worker process the agent drives.
//!
//! docs/ARCHITECTURE.md § "PyTorch worker". The worker package
//! (`torch/cav_studio_torch`) is embedded in this binary and written to
//! `<data-dir>/torch-worker/`, which goes on the worker's `PYTHONPATH`, so
//! the worker always matches the agent; only Python and PyTorch come from
//! the machine. Python is `CAV_STUDIO_PYTHON`, else
//! `<data-dir>/torch-venv/bin/python` (made by `setup-torch`), else
//! `python3`. PyTorch counts as present when `probe` succeeds.
//!
//! A unit runs as `python -m cav_studio_torch train --job job.json` in a
//! work directory of its own: the shard, the global weights and the
//! optimizer state go in, the new weights and state come out. Step lines
//! become step points; the process is killed when the unit must stop.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cav_studio_engine as eng;
use cav_studio_engine::model::Weights;
use cav_studio_proto::{DeviceKind, EngineInfo, EngineKind, StepPoint, Task, WorkUnit};
use serde_json::{Value, json};

use crate::trainer::{InnerInput, InnerResult, TrainError, Trainer, native_engine};
use crate::trainer_real::{Inputs, failed};
use crate::util::write_atomic;

/// The worker package, embedded so the worker always matches this agent.
pub const WORKER_FILES: &[(&str, &str)] = &[
    (
        "__init__.py",
        include_str!("../../../../torch/cav_studio_torch/__init__.py"),
    ),
    (
        "__main__.py",
        include_str!("../../../../torch/cav_studio_torch/__main__.py"),
    ),
    (
        "cli.py",
        include_str!("../../../../torch/cav_studio_torch/cli.py"),
    ),
    (
        "data.py",
        include_str!("../../../../torch/cav_studio_torch/data.py"),
    ),
    (
        "errors.py",
        include_str!("../../../../torch/cav_studio_torch/errors.py"),
    ),
    (
        "model.py",
        include_str!("../../../../torch/cav_studio_torch/model.py"),
    ),
    (
        "probe.py",
        include_str!("../../../../torch/cav_studio_torch/probe.py"),
    ),
    (
        "shard.py",
        include_str!("../../../../torch/cav_studio_torch/shard.py"),
    ),
    (
        "spec.py",
        include_str!("../../../../torch/cav_studio_torch/spec.py"),
    ),
    (
        "train.py",
        include_str!("../../../../torch/cav_studio_torch/train.py"),
    ),
    (
        "weights.py",
        include_str!("../../../../torch/cav_studio_torch/weights.py"),
    ),
];

/// `<data-dir>/torch-venv`: the virtual environment `setup-torch` makes.
pub const VENV_DIR: &str = "torch-venv";
/// `<data-dir>/torch-worker`: the embedded worker package, written out.
pub const WORKER_DIR: &str = "torch-worker";
/// `<data-dir>/torch-work/<work id>`: one directory per running unit.
pub const WORK_DIR: &str = "torch-work";
/// How long `probe` may take (the first `import torch` can be slow).
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(180);
/// Exit code of the worker for input it cannot use (the message is for a user).
pub const EXIT_INVALID: i32 = 2;

/// The Python of a virtual environment.
pub fn venv_python(venv: &Path) -> PathBuf {
    if cfg!(windows) {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

/// `CAV_STUDIO_PYTHON`, else the data dir's venv, else `python3`.
pub fn find_python(data_dir: &Path) -> PathBuf {
    if let Some(p) = std::env::var_os("CAV_STUDIO_PYTHON").filter(|v| !v.is_empty()) {
        return PathBuf::from(p);
    }
    let venv = venv_python(&data_dir.join(VENV_DIR));
    if venv.exists() {
        return venv;
    }
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

/// Writes the embedded worker under `<data-dir>/torch-worker` (only the
/// files that differ) and returns the directory to put on `PYTHONPATH`.
pub fn install_worker(data_dir: &Path) -> std::io::Result<PathBuf> {
    let root = data_dir.join(WORKER_DIR);
    let pkg = root.join("cav_studio_torch");
    std::fs::create_dir_all(&pkg)?;
    for (name, body) in WORKER_FILES {
        let path = pkg.join(name);
        if std::fs::read(&path).ok().as_deref() != Some(body.as_bytes()) {
            write_atomic(&path, body.as_bytes())?;
        }
    }
    Ok(root)
}

/// Why a worker process did not finish on its own.
#[derive(Debug, Clone, PartialEq)]
enum Stop {
    Spawn(String),
    Aborted,
    TimedOut,
}

/// What a worker process left behind.
#[derive(Debug)]
struct Finished {
    status: ExitStatus,
    /// The message of its last `error` line.
    error: Option<String>,
    /// The last lines it wrote to stderr.
    stderr: Vec<String>,
}

impl Finished {
    fn last_stderr(&self) -> String {
        self.stderr
            .iter()
            .rev()
            .find(|l| !l.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| "no output".into())
    }
}

/// Runs `cmd`, handing each JSON line of its stdout to `on_line` (returning
/// `false` stops it). Kills it when `abort` is set or after `timeout`.
fn run_process(
    mut cmd: Command,
    abort: Option<&AtomicBool>,
    timeout: Option<Duration>,
    on_line: &mut dyn FnMut(&Value) -> bool,
) -> Result<Finished, Stop> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| Stop::Spawn(format!("cannot start {program}: {e}")))?;
    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let (tx, rx) = mpsc::channel::<String>();
    let out = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let tail: Arc<Mutex<VecDeque<String>>> = Arc::default();
    let tail2 = tail.clone();
    let err = std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            tracing::debug!(target: "cav_studio_agent::torch_worker", "{line}");
            let mut t = tail2.lock().unwrap_or_else(|p| p.into_inner());
            if t.len() == 40 {
                t.pop_front();
            }
            t.push_back(line);
        }
    });
    let start = Instant::now();
    let mut error = None;
    let stop = loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => match serde_json::from_str::<Value>(&line) {
                Ok(v) => {
                    if v.get("type").and_then(Value::as_str) == Some("error") {
                        error = v.get("message").and_then(Value::as_str).map(String::from);
                    }
                    if !on_line(&v) {
                        break Some(Stop::Aborted);
                    }
                }
                Err(_) => tracing::debug!("PyTorch worker: {line}"),
            },
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break None,
        }
        if abort.is_some_and(|a| a.load(Ordering::SeqCst)) {
            break Some(Stop::Aborted);
        }
        if timeout.is_some_and(|t| start.elapsed() > t) {
            break Some(Stop::TimedOut);
        }
    };
    if let Some(stop) = stop {
        let _ = child.kill();
        let _ = child.wait();
        // The readers end when the pipes close; a process the worker started
        // may hold them a while longer, so they are not waited for.
        drop((out, err));
        return Err(stop);
    }
    let status = child
        .wait()
        .map_err(|e| Stop::Spawn(format!("waiting for {program}: {e}")))?;
    let _ = out.join();
    let _ = err.join();
    let stderr = tail
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .cloned()
        .collect();
    Ok(Finished {
        status,
        error,
        stderr,
    })
}

/// The failure of a worker that did not exit with 0. Exit code 2 carries a
/// message meant for the user; anything else is the worker's own failure.
fn failure(f: &Finished) -> TrainError {
    match f.status.code() {
        Some(EXIT_INVALID) => TrainError::Failed(
            f.error
                .clone()
                .unwrap_or_else(|| "the PyTorch worker refused the unit".into()),
        ),
        Some(1) => TrainError::Failed(format!(
            "the PyTorch worker failed: {}",
            f.error.clone().unwrap_or_else(|| f.last_stderr())
        )),
        Some(code) => TrainError::Failed(format!(
            "the PyTorch worker exited with code {code}: {}",
            f.error.clone().unwrap_or_else(|| f.last_stderr())
        )),
        None => TrainError::Failed(format!(
            "the PyTorch worker was killed ({}): {}",
            f.status,
            f.last_stderr()
        )),
    }
}

fn parse_step(v: &Value) -> Option<StepPoint> {
    Some(StepPoint {
        step: u32::try_from(v.get("step")?.as_u64()?).ok()?,
        loss: v.get("loss")?.as_f64()?,
        lr: v.get("lr")?.as_f64()?,
        examples_per_sec: v.get("examples_per_sec")?.as_f64().unwrap_or(0.0),
        t: v.get("t")?.as_i64()?,
    })
}

/// Removes a directory when dropped (the unit's work dir).
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        if std::env::var_os("CAV_STUDIO_KEEP_TORCH_WORK").is_none() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn threads() -> Option<usize> {
    ["CAV_STUDIO_TORCH_THREADS", "RAYON_NUM_THREADS"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .find_map(|v| v.trim().parse::<usize>().ok().filter(|n| *n > 0))
}

/// Runs work units with PyTorch through the worker.
pub struct TorchTrainer {
    data_dir: PathBuf,
    python: PathBuf,
    /// The last successful probe; `None` until one succeeded.
    probed: Mutex<Option<EngineInfo>>,
    /// The parsed dataset and tokenizer the shards are cut from.
    inputs: Inputs,
}

impl TorchTrainer {
    /// The worker on the Python [`find_python`] picks.
    pub fn new(data_dir: &Path) -> TorchTrainer {
        TorchTrainer::with_python(data_dir, find_python(data_dir))
    }

    pub fn with_python(data_dir: &Path, python: PathBuf) -> TorchTrainer {
        TorchTrainer {
            data_dir: data_dir.to_path_buf(),
            python,
            probed: Mutex::new(None),
            inputs: Inputs::default(),
        }
    }

    pub fn python(&self) -> &Path {
        &self.python
    }

    fn command(&self, worker: &Path, args: &[&str]) -> Command {
        let mut cmd = Command::new(&self.python);
        cmd.arg("-m").arg("cav_studio_torch").args(args);
        let mut path = std::ffi::OsString::from(worker.as_os_str());
        if let Some(old) = std::env::var_os("PYTHONPATH").filter(|p| !p.is_empty()) {
            path.push(if cfg!(windows) { ";" } else { ":" });
            path.push(old);
        }
        cmd.env("PYTHONPATH", path)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1");
        cmd
    }

    /// Runs `probe`: this Python's PyTorch and its devices, or why not.
    pub fn probe(&self) -> Result<EngineInfo, String> {
        let worker = install_worker(&self.data_dir)
            .map_err(|e| format!("writing the PyTorch worker: {e}"))?;
        let mut info = None;
        let n = threads().map(|n| n.to_string());
        let mut args = vec!["probe"];
        if let Some(n) = &n {
            args.extend(["--threads", n.as_str()]);
        }
        let run = run_process(
            self.command(&worker, &args),
            None,
            Some(PROBE_TIMEOUT),
            &mut |v| {
                if v.get("kind").and_then(Value::as_str) == Some("pytorch") {
                    info = serde_json::from_value::<EngineInfo>(v.clone()).ok();
                }
                true
            },
        );
        let finished = match run {
            Ok(f) => f,
            Err(Stop::Spawn(m)) => return Err(m),
            Err(Stop::TimedOut) => return Err("the PyTorch probe timed out".into()),
            Err(Stop::Aborted) => return Err("the PyTorch probe was stopped".into()),
        };
        match info {
            Some(i) if finished.status.success() && i.kind == EngineKind::Pytorch => {
                *self.probed.lock().unwrap_or_else(|p| p.into_inner()) = Some(i.clone());
                Ok(i)
            }
            _ => Err(finished
                .error
                .clone()
                .unwrap_or_else(|| finished.last_stderr())),
        }
    }

    /// The last successful probe, if any.
    pub fn last_probe(&self) -> Option<EngineInfo> {
        self.probed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// The unit's device, else the first accelerator of the last probe, else `cpu`.
    pub fn device_for(&self, unit: &WorkUnit) -> String {
        if let Some(d) = unit.device.as_ref().filter(|d| !d.is_empty()) {
            return d.clone();
        }
        self.last_probe()
            .and_then(|e| {
                e.devices
                    .into_iter()
                    .find(|d| d.kind != DeviceKind::Cpu)
                    .map(|d| d.id)
            })
            .unwrap_or_else(|| "cpu".into())
    }

    /// Trains one unit with the worker.
    pub fn run_unit(
        &self,
        input: InnerInput<'_>,
        on_step: &mut dyn FnMut(StepPoint) -> bool,
    ) -> Result<InnerResult, TrainError> {
        let unit = input.unit;
        let worker = install_worker(&self.data_dir)
            .map_err(|e| TrainError::Failed(format!("writing the PyTorch worker: {e}")))?;
        let safe: String = unit
            .id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        let dir = self.data_dir.join(WORK_DIR).join(safe);
        let _cleanup = RemoveOnDrop(dir.clone());
        let io = |what: &str, e: std::io::Error| TrainError::Failed(format!("{what}: {e}"));
        std::fs::create_dir_all(&dir).map_err(|e| io("making the work directory", e))?;
        let (data, tok) = self.inputs.load(&input)?;
        let shard = eng::shard::export(
            unit.architecture.task,
            &unit.recipe,
            &tok,
            &data,
            unit.shard.clone(),
            unit.num_labels,
        )
        .map_err(failed)?;
        std::fs::write(dir.join("shard.safetensors"), shard)
            .map_err(|e| io("writing the shard", e))?;
        std::fs::write(dir.join("weights_in.safetensors"), input.global)
            .map_err(|e| io("writing the weights", e))?;
        let state_in = match input.state {
            Some(s) => {
                std::fs::write(dir.join("state_in.pt"), s)
                    .map_err(|e| io("writing the optimizer state", e))?;
                Some(dir.join("state_in.pt"))
            }
            None => None,
        };
        let device = self.device_for(unit);
        let job = json!({
            "spec": unit.architecture,
            "recipe": unit.recipe,
            "steps": unit.steps,
            "batch": unit.batch,
            "lr": unit.lr,
            "seed": unit.seed,
            "device": device,
            "num_labels": unit.num_labels,
            "shard": dir.join("shard.safetensors"),
            "weights_in": dir.join("weights_in.safetensors"),
            "state_in": state_in,
            "weights_out": dir.join("weights_out.safetensors"),
            "state_out": dir.join("state_out.pt"),
            "threads": threads(),
        });
        let job_path = dir.join("job.json");
        std::fs::write(&job_path, serde_json::to_vec_pretty(&job).expect("json"))
            .map_err(|e| io("writing the job", e))?;

        let mut done: Option<Value> = None;
        let job_arg = job_path.to_string_lossy().into_owned();
        let run = run_process(
            self.command(&worker, &["train", "--job", &job_arg]),
            input.abort,
            None,
            &mut |v| match v.get("type").and_then(Value::as_str) {
                Some("step") => parse_step(v).is_none_or(&mut *on_step),
                Some("done") => {
                    done = Some(v.clone());
                    true
                }
                Some("start") => {
                    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("?");
                    let (dev, prec, torch) = (s("device"), s("precision"), s("torch"));
                    tracing::info!(
                        device = dev,
                        precision = prec,
                        torch,
                        "PyTorch worker started"
                    );
                    true
                }
                Some("warning") => {
                    let msg = v.get("message").and_then(|x| x.as_str()).unwrap_or("");
                    tracing::warn!("PyTorch worker: {msg}");
                    true
                }
                _ => true,
            },
        );
        let finished = match run {
            Ok(f) => f,
            Err(Stop::Aborted) => return Err(TrainError::Aborted),
            Err(Stop::TimedOut) => {
                return Err(TrainError::Failed("the PyTorch worker timed out".into()));
            }
            Err(Stop::Spawn(m)) => {
                return Err(TrainError::Failed(format!(
                    "the PyTorch engine is not available: {m}"
                )));
            }
        };
        if !finished.status.success() {
            return Err(failure(&finished));
        }
        let done = done.ok_or_else(|| {
            TrainError::Failed("the PyTorch worker ended without a result".into())
        })?;
        let weights = std::fs::read(dir.join("weights_out.safetensors"))
            .map_err(|e| io("reading the PyTorch worker's weights", e))?;
        check_weights(input.global, &weights)?;
        let state = std::fs::read(dir.join("state_out.pt")).ok();
        let num = |k: &str| done.get(k).and_then(Value::as_f64);
        Ok(InnerResult {
            weights,
            examples: num("examples").unwrap_or(0.0) as u64,
            steps: num("steps").unwrap_or(0.0) as u32,
            final_loss: num("final_loss").unwrap_or(f64::NAN),
            state,
        })
    }
}

/// The worker's weights must have the global weights' names and shapes, finite.
fn check_weights(global: &[u8], out: &[u8]) -> Result<(), TrainError> {
    let bad = |m: String| TrainError::Failed(format!("the PyTorch worker's weights: {m}"));
    let g = Weights::from_safetensors(global).map_err(|e| bad(e.to_string()))?;
    let w = Weights::from_safetensors(out).map_err(|e| bad(e.to_string()))?;
    if !w.same_shapes(&g) {
        return Err(bad("other names or shapes than the global weights".into()));
    }
    if !w.all_finite() {
        return Err(bad("not finite; lower the learning rate".into()));
    }
    Ok(())
}

/// The agent's trainer: each unit on the engine the control chose for it.
pub struct EngineTrainer {
    native: Arc<dyn Trainer>,
    torch: TorchTrainer,
    cpu: (Option<String>, Option<u64>),
}

impl EngineTrainer {
    pub fn new(native: Arc<dyn Trainer>, torch: TorchTrainer) -> EngineTrainer {
        EngineTrainer {
            native,
            torch,
            cpu: crate::sys::cpu_name_and_memory(),
        }
    }

    pub fn torch(&self) -> &TorchTrainer {
        &self.torch
    }
}

impl Trainer for EngineTrainer {
    fn cpu_gflops(&self, budget: Duration) -> f64 {
        self.native.cpu_gflops(budget)
    }

    fn run_inner(
        &self,
        input: InnerInput<'_>,
        on_step: &mut dyn FnMut(StepPoint) -> bool,
    ) -> Result<InnerResult, TrainError> {
        match input.unit.engine {
            EngineKind::Native => self.native.run_inner(input, on_step),
            EngineKind::Pytorch => self.torch.run_unit(input, on_step),
        }
    }

    fn engines(&self, cpu_gflops: f64) -> Vec<EngineInfo> {
        let mut out = vec![native_engine(cpu_gflops, self.cpu.0.clone(), self.cpu.1)];
        match self.torch.probe() {
            Ok(info) => out.push(info),
            Err(e) => {
                tracing::info!(python = %self.torch.python().display(), "no PyTorch engine: {e}")
            }
        }
        out
    }

    fn device_for(&self, unit: &WorkUnit) -> String {
        match unit.engine {
            EngineKind::Native => self.native.device_for(unit),
            EngineKind::Pytorch => self.torch.device_for(unit),
        }
    }
}

/// Tokens a language-model unit trained on (`examples × seq_len`).
pub fn lm_tokens(unit: &WorkUnit, examples: u64) -> Option<u64> {
    (unit.architecture.task == Task::CausalLm)
        .then(|| {
            unit.recipe
                .lm
                .as_ref()
                .map(|l| examples * u64::from(l.seq_len))
        })
        .flatten()
}
