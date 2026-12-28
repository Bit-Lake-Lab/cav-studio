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
//! The agent keeps one `python -m cav_studio_torch serve` process and sends
//! it its units, one JSON line each, so importing PyTorch and starting the
//! device are paid once, not per unit. It is started on the first PyTorch
//! unit, started again when it has exited (a crash, an unexpected failure,
//! idling for [`WORKER_IDLE_EXIT`]) and killed when the agent stops. A unit
//! runs in a work directory of its own: the shard, the global weights and
//! the optimizer state go in, the new weights and state come out. Step lines
//! become step points. When the unit must stop the worker is asked to cancel
//! it (it does between steps); one that does not answer in time is killed,
//! and the next unit gets a fresh one.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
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
        "serve.py",
        include_str!("../../../../torch/cav_studio_torch/serve.py"),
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
/// The `code` of a cancelled unit (and the worker's exit code when interrupted).
pub const EXIT_STOPPED: i32 = 130;
/// A worker that had no unit for this long exits, which frees the device's
/// memory; the next unit starts another.
pub const WORKER_IDLE_EXIT: Duration = Duration::from_secs(300);
/// How long a cancelled unit may take to end (the step it is in) before its
/// worker is killed: twice its longest step, within these bounds.
const CANCEL_GRACE_MIN: Duration = Duration::from_secs(3);
const CANCEL_GRACE_MAX: Duration = Duration::from_secs(30);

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

/// How a worker process, or one of its units, ended.
#[derive(Debug)]
struct Finished {
    /// The exit code, or the `code` of the unit's `end` line.
    code: Option<i32>,
    /// How it ended, for a process killed by a signal.
    status: String,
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

    fn success(&self) -> bool {
        self.code == Some(0)
    }
}

type Tail = Arc<Mutex<VecDeque<String>>>;

/// Reads a child's stdout into a channel of lines and keeps the last 40
/// lines of its stderr (also logged at debug).
fn read_output(child: &mut Child) -> (Receiver<String>, Tail, JoinHandle<()>, JoinHandle<()>) {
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
    let tail: Tail = Arc::default();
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
    (rx, tail, out, err)
}

fn tail_lines(tail: &Tail) -> Vec<String> {
    tail.lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .cloned()
        .collect()
}

/// Runs `cmd` to its end, handing each JSON line of its stdout to `on_line`
/// (returning `false` stops it). Kills it when `abort` is set or after
/// `timeout`. (`probe`; units go to the [`Worker`].)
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
    let (rx, tail, out, err) = read_output(&mut child);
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
    Ok(Finished {
        code: status.code(),
        status: status.to_string(),
        error,
        stderr: tail_lines(&tail),
    })
}

/// The failure of a worker, or of its unit, that did not end with 0. Code 2
/// carries a message meant for the user; anything else is the worker's own
/// failure.
fn failure(f: &Finished) -> TrainError {
    match f.code {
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

/// A `serve` process the agent keeps between units. Killed when dropped.
struct Worker {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    stderr: Tail,
    stderr_reader: Option<JoinHandle<()>>,
    started: Instant,
    /// Units sent to it so far.
    units: u32,
}

impl Worker {
    fn spawn(mut cmd: Command) -> Result<Worker, String> {
        let program = cmd.get_program().to_string_lossy().into_owned();
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start {program}: {e}"))?;
        let stdin = child.stdin.take().expect("piped stdin");
        let (lines, stderr, _out, err) = read_output(&mut child);
        Ok(Worker {
            child,
            stdin,
            lines,
            stderr,
            stderr_reader: Some(err),
            started: Instant::now(),
            units: 0,
        })
    }

    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn send(&mut self, msg: &Value) -> std::io::Result<()> {
        let mut line = serde_json::to_vec(msg).expect("json");
        line.push(b'\n');
        self.stdin.write_all(&line)?;
        self.stdin.flush()
    }

    /// What the process left once its stdout closed: waits a little for it
    /// to exit (and for the last stderr lines), then kills it.
    fn finish(&mut self, error: Option<String>) -> Finished {
        let deadline = Instant::now() + Duration::from_secs(5);
        let status = loop {
            match self.child.try_wait() {
                Ok(Some(s)) => break Some(s),
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                _ => {
                    let _ = self.child.kill();
                    break self.child.wait().ok();
                }
            }
        };
        if let Some(r) = self.stderr_reader.take() {
            let until = Instant::now() + Duration::from_secs(1);
            while !r.is_finished() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        Finished {
            code: status.and_then(|s| s.code()),
            status: status.map_or_else(|| "unknown status".into(), |s| s.to_string()),
            error,
            stderr: tail_lines(&self.stderr),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

/// How a unit sent to a worker ended.
enum Drive {
    /// Its `end` line came: the worker can take another unit unless the code
    /// says it is exiting (anything but 0, 2 and 130).
    Ended(Finished),
    /// It had to stop (aborted, or `on_step` said so). `kept`: the worker
    /// ended it when asked and can take another unit.
    Stopped { kept: bool },
    /// The worker's stdout closed before the unit ended. `answered`: it
    /// wrote a line for the unit first.
    Died { finished: Finished, answered: bool },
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
    /// The last shard exported, by what it was cut from: the rounds of a run
    /// that give this node the same shard reuse it.
    shard: Mutex<Option<(String, Arc<Vec<u8>>)>>,
    /// The `serve` process between units (taken out while a unit runs).
    worker: Mutex<Option<Worker>>,
    /// Set when the agent stops: units end at once, workers are killed.
    stopping: AtomicBool,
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
            shard: Mutex::new(None),
            worker: Mutex::new(None),
            stopping: AtomicBool::new(false),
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
            Some(i) if finished.success() && i.kind == EngineKind::Pytorch => {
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

    /// The process id of the worker kept between units, if one is.
    pub fn worker_pid(&self) -> Option<u32> {
        let mut slot = self.worker.lock().unwrap_or_else(|p| p.into_inner());
        let w = slot.as_mut()?;
        w.alive().then(|| w.child.id())
    }

    /// Kills the worker and ends the running unit at once (the agent stops).
    pub fn shutdown(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        drop(self.worker.lock().unwrap_or_else(|p| p.into_inner()).take());
    }

    /// The unit's shard file: exported from the dataset, or the last one when
    /// it is cut from the same inputs (`shard::export` is a function of
    /// them, and versions and vocabularies never change under their ids).
    fn shard_for(&self, input: &InnerInput<'_>) -> Result<Arc<Vec<u8>>, TrainError> {
        let unit = input.unit;
        let key = format!(
            "{}\n{}\n{:?}\n{}/{}\n{:?}\n{}",
            unit.dataset_version,
            unit.vocab_id,
            serde_json::to_string(&unit.architecture).expect("json"),
            unit.shard.index,
            unit.shard.count,
            unit.num_labels,
            serde_json::to_string(&unit.recipe).expect("json"),
        );
        let mut slot = self.shard.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((k, bytes)) = slot.as_ref()
            && *k == key
        {
            return Ok(bytes.clone());
        }
        let (data, tok) = self.inputs.load(input)?;
        let bytes = Arc::new(
            eng::shard::export(
                &unit.architecture,
                &unit.recipe,
                &tok,
                &data,
                unit.shard.clone(),
                unit.num_labels,
            )
            .map_err(failed)?,
        );
        *slot = Some((key, bytes.clone()));
        Ok(bytes)
    }

    /// The kept worker if it still runs, else a new one.
    fn worker(&self, dir: &Path) -> Result<Worker, TrainError> {
        let kept = self.worker.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(mut w) = kept {
            if w.alive() {
                return Ok(w);
            }
            tracing::info!("the PyTorch worker has exited: starting another");
        }
        let idle = WORKER_IDLE_EXIT.as_secs().to_string();
        let w = Worker::spawn(self.command(dir, &["serve", "--idle-exit-secs", &idle]))
            .map_err(|m| TrainError::Failed(format!("the PyTorch engine is not available: {m}")))?;
        tracing::info!(pid = w.child.id(), python = %self.python.display(), "PyTorch worker started");
        Ok(w)
    }

    /// Keeps `w` for the next unit, unless the agent is stopping (checked
    /// under the lock [`Self::shutdown`] takes after setting the flag).
    fn keep(&self, w: Worker) {
        let mut slot = self.worker.lock().unwrap_or_else(|p| p.into_inner());
        if !self.stopping.load(Ordering::SeqCst) {
            *slot = Some(w);
        }
    }

    /// Sends the unit to `w` and follows it to its end.
    fn drive(
        &self,
        w: &mut Worker,
        msg: &Value,
        abort: Option<&AtomicBool>,
        on_step: &mut dyn FnMut(StepPoint) -> bool,
        done: &mut Option<Value>,
    ) -> Drive {
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        if w.units > 0 {
            // What a reused worker said about earlier units is not this one's.
            w.stderr.lock().unwrap_or_else(|p| p.into_inner()).clear();
        }
        if w.send(msg).is_err() {
            return Drive::Died {
                finished: w.finish(None),
                answered: false,
            };
        }
        w.units += 1;
        let sent = Instant::now();
        let mut answered = false;
        let mut error: Option<String> = None;
        let mut first_step: Option<Duration> = None;
        let mut last = Instant::now();
        let mut longest = Duration::ZERO;
        loop {
            if self.stopping.load(Ordering::SeqCst)
                || abort.is_some_and(|a| a.load(Ordering::SeqCst))
            {
                return self.cancel(w, &id, longest);
            }
            let line = match w.lines.recv_timeout(Duration::from_millis(100)) {
                Ok(line) => line,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    return Drive::Died {
                        finished: w.finish(error),
                        answered,
                    };
                }
            };
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                tracing::debug!("PyTorch worker: {line}");
                continue;
            };
            let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("?").to_string();
            match v.get("type").and_then(Value::as_str) {
                Some("ready") => {
                    tracing::info!(
                        torch = s("torch"),
                        "PyTorch worker ready after {:.1} s",
                        w.started.elapsed().as_secs_f64()
                    );
                }
                Some("end") if v.get("id") == Some(&id) => {
                    let code = v.get("code").and_then(Value::as_i64).map(|c| c as i32);
                    tracing::info!(
                        status = s("status"),
                        unit = w.units,
                        first_step_ms = first_step.map(|d| d.as_millis() as u64),
                        "PyTorch unit ended"
                    );
                    return Drive::Ended(Finished {
                        code,
                        status: s("status"),
                        error,
                        stderr: tail_lines(&w.stderr),
                    });
                }
                Some("end") => tracing::debug!("PyTorch worker: an end for another unit: {line}"),
                Some(kind) => {
                    answered = true;
                    match kind {
                        "step" => {
                            let now = Instant::now();
                            if first_step.is_none() {
                                first_step = Some(now - sent);
                            } else {
                                longest = longest.max(now - last);
                            }
                            last = now;
                            if parse_step(&v).is_some_and(|p| !on_step(p)) {
                                return self.cancel(w, &id, longest);
                            }
                        }
                        "done" => *done = Some(v.clone()),
                        "error" => {
                            error = v.get("message").and_then(Value::as_str).map(String::from)
                        }
                        "start" => {
                            last = Instant::now();
                            tracing::info!(
                                device = s("device"),
                                precision = s("precision"),
                                torch = s("torch"),
                                "PyTorch unit started"
                            );
                        }
                        "warning" => tracing::warn!("PyTorch worker: {}", s("message")),
                        _ => {}
                    }
                }
                None => {}
            }
        }
    }

    /// Asks `w` to cancel the unit and waits for its `end` (one step, within
    /// the grace); a worker that does not answer, or an agent that stops,
    /// gets it killed.
    fn cancel(&self, w: &mut Worker, id: &Value, longest_step: Duration) -> Drive {
        if self.stopping.load(Ordering::SeqCst)
            || w.send(&json!({"type": "cancel", "id": id})).is_err()
        {
            return Drive::Stopped { kept: false };
        }
        let grace = (longest_step * 2).clamp(CANCEL_GRACE_MIN, CANCEL_GRACE_MAX);
        let deadline = Instant::now() + grace;
        while !self.stopping.load(Ordering::SeqCst) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            match w.lines.recv_timeout(left.min(Duration::from_millis(100))) {
                Ok(line) => {
                    let v = serde_json::from_str::<Value>(&line).unwrap_or(Value::Null);
                    if v.get("type").and_then(Value::as_str) == Some("end")
                        && v.get("id") == Some(id)
                    {
                        let code = v.get("code").and_then(Value::as_i64).map(|c| c as i32);
                        let kept = matches!(code, Some(0 | EXIT_INVALID | EXIT_STOPPED));
                        return Drive::Stopped { kept };
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        tracing::info!("the PyTorch worker did not stop the unit in {grace:?}: killing it");
        Drive::Stopped { kept: false }
    }

    /// Trains one unit with the worker.
    pub fn run_unit(
        &self,
        input: InnerInput<'_>,
        on_step: &mut dyn FnMut(StepPoint) -> bool,
    ) -> Result<InnerResult, TrainError> {
        if self.stopping.load(Ordering::SeqCst) {
            return Err(TrainError::Aborted);
        }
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
        let shard = self.shard_for(&input)?;
        std::fs::write(dir.join("shard.safetensors"), shard.as_slice())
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
        // The job is a file, as for `train --job`: a unit can be run again by hand.
        let job_path = dir.join("job.json");
        std::fs::write(&job_path, serde_json::to_vec_pretty(&job).expect("json"))
            .map_err(|e| io("writing the job", e))?;
        let msg = json!({"type": "train", "id": unit.id, "job": job_path});

        let stopped = || {
            self.stopping.load(Ordering::SeqCst)
                || input.abort.is_some_and(|a| a.load(Ordering::SeqCst))
        };
        let mut done: Option<Value> = None;
        // A kept worker may have exited between units (idle, killed): when it
        // dies before answering, the unit goes to a fresh one, once.
        let mut retry = true;
        let ended = loop {
            let mut w = self.worker(&worker)?;
            let reused = w.units > 0;
            match self.drive(&mut w, &msg, input.abort, on_step, &mut done) {
                Drive::Ended(f) => {
                    if matches!(f.code, Some(0 | EXIT_INVALID)) {
                        self.keep(w);
                    }
                    break f;
                }
                Drive::Stopped { kept } => {
                    if kept {
                        self.keep(w);
                    }
                    return Err(TrainError::Aborted);
                }
                Drive::Died { .. } if stopped() => return Err(TrainError::Aborted),
                Drive::Died {
                    answered: false, ..
                } if reused && retry => {
                    tracing::info!(
                        "the PyTorch worker exited before taking the unit: starting another"
                    );
                    retry = false;
                }
                Drive::Died { finished, .. } => return Err(failure(&finished)),
            }
        };
        if !ended.success() {
            return Err(failure(&ended));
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

    fn shutdown(&self) {
        self.native.shutdown();
        self.torch.shutdown();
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
