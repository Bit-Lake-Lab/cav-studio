//! Join, run, status and leave.
//!
//! `run` keeps two loops: heartbeats (with system samples and the control's
//! commands) and work (claim a unit, fetch its inputs, train, upload). Any
//! call that cannot reach the control is retried with backoff; training
//! continues meanwhile and its metrics wait in a bounded buffer.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use cav_studio_proto::{
    API_VERSION, AgentCommand, AgentEngines, AgentState, Calibration, EngineInfo, EngineKind,
    EnrollRequest, Heartbeat, StepPoint, WorkMetrics, WorkResultMeta, WorkUnit,
};
use tokio::sync::watch;

use crate::client::{Backoff, CallError, CallResult, Client};
use crate::creds::{self, Credentials};
use crate::sys::SysProbe;
use crate::trainer::{InnerInput, StepClock, TrainError, Trainer, accelerator_tflops};
use crate::util::{now_ms, write_atomic};

/// Bytes downloaded by the calibration's link test.
pub const CALIBRATION_BYTES: u64 = 4 << 20;
/// Step points kept while the control is unreachable.
const MAX_BUFFERED_POINTS: usize = 20_000;
/// Claim pace when idle (API.md: every 2 s).
const IDLE_CLAIM_POLL: Duration = Duration::from_secs(2);
/// Claim pace for a short window after finishing a unit.
const FAST_CLAIM_POLL: Duration = Duration::from_millis(200);
const FAST_CLAIM_WINDOW: Duration = Duration::from_secs(10);
/// Dataset versions kept in the cache.
const KEEP_DATASETS: usize = 8;

/// Why `run` returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Shutdown,
    /// The control revoked this node; its credentials were deleted.
    Revoked,
    /// The control does not know this node's token.
    Unknown,
}

pub struct JoinOptions {
    pub server: String,
    pub code: String,
    pub name: Option<String>,
    pub labels: Vec<String>,
}

fn api_major(v: &str) -> &str {
    v.split('.').next().unwrap_or(v)
}

/// Measures this machine and the link, enrolls with the code and stores
/// the credentials.
pub async fn join(
    data_dir: &Path,
    opts: JoinOptions,
    trainer: Arc<dyn Trainer>,
) -> anyhow::Result<Credentials> {
    if let Some(c) = creds::load(data_dir)? {
        bail!(
            "already joined {} as node {}; run `cav-studio-agent leave` first",
            c.server,
            c.node_id
        );
    }
    let client = Client::new(&opts.server, None);
    let mut latency = f64::INFINITY;
    let mut status = None;
    for _ in 0..3 {
        let t = Instant::now();
        match client.status().await {
            Ok(s) => {
                latency = latency.min(t.elapsed().as_secs_f64() * 1000.0);
                status = Some(s);
            }
            Err(e) if status.is_none() => {
                return Err(anyhow::anyhow!(
                    "cannot reach the control at {}: {e}",
                    opts.server
                ));
            }
            Err(_) => {}
        }
    }
    let status = status.expect("one status answered");
    if api_major(&status.api_version) != api_major(API_VERSION) {
        bail!(
            "the control speaks API {}, this agent speaks {}",
            status.api_version,
            API_VERSION
        );
    }
    let (gflops, engines) = measure(&trainer).await?;
    let probe = SysProbe::new();
    let hardware = probe.hardware();
    let name = opts
        .name
        .filter(|n| !n.trim().is_empty())
        .unwrap_or_else(|| hardware.hostname.clone());
    let req = EnrollRequest {
        code: opts.code.clone(),
        name: name.clone(),
        hardware,
        calibration: Some(Calibration {
            cpu_gflops: gflops,
            download_mbps: None,
            latency_ms: latency.is_finite().then_some(latency),
            measured_at: now_ms(),
            accelerator_tflops: accelerator_tflops(&engines),
        }),
        agent_version: env!("CARGO_PKG_VERSION").to_string(),
        engines,
        labels: opts.labels,
    };
    let resp = client.enroll(&req).await.map_err(|e| match e {
        CallError::Unauthorized(_) => anyhow::anyhow!("the enrollment code is not valid"),
        CallError::Gone(_) => anyhow::anyhow!("the enrollment code expired; create a new one"),
        CallError::Conflict(_) => anyhow::anyhow!("the enrollment code was already used"),
        e => anyhow::anyhow!("enrollment failed: {e}"),
    })?;
    let c = Credentials {
        server: client.server().to_string(),
        node_id: resp.node_id,
        token: resp.token,
        heartbeat_secs: resp.heartbeat_secs.max(1),
        name,
    };
    creds::save(data_dir, &c).context("saving credentials")?;
    tracing::info!(node = %c.node_id, server = %c.server, "joined");
    // Link test: needs the token, so it follows the enrollment.
    let authed = Client::new(&c.server, Some(c.token.clone()));
    let mut cal = req.calibration.expect("set above");
    if let Some(mbps) = download_mbps(&authed).await {
        cal.download_mbps = Some(mbps);
        cal.measured_at = now_ms();
        if let Err(e) = authed.calibration(&cal).await {
            tracing::warn!("sending calibration: {e}");
        }
    }
    Ok(c)
}

async fn download_mbps(client: &Client) -> Option<f64> {
    let t = Instant::now();
    match client.calibration_blob(CALIBRATION_BYTES).await {
        Ok(b) => Some(b.len() as f64 * 8.0 / 1e6 / t.elapsed().as_secs_f64().max(1e-6)),
        Err(e) => {
            tracing::warn!("download test: {e}");
            None
        }
    }
}

/// The native engine's throughput and every engine this trainer can run
/// (probing PyTorch takes a few seconds), off the async runtime.
pub async fn measure(trainer: &Arc<dyn Trainer>) -> anyhow::Result<(f64, Vec<EngineInfo>)> {
    let t = trainer.clone();
    Ok(tokio::task::spawn_blocking(move || {
        let gflops = t.cpu_gflops(Duration::from_secs(1));
        let engines = t.engines(gflops);
        (gflops, engines)
    })
    .await?)
}

async fn calibrate(
    client: &Client,
    trainer: &Arc<dyn Trainer>,
) -> Option<(Calibration, Vec<EngineInfo>)> {
    let (gflops, engines) = measure(trainer).await.ok()?;
    let start = Instant::now();
    let latency = client
        .status()
        .await
        .ok()
        .map(|_| start.elapsed().as_secs_f64() * 1000.0);
    Some((
        Calibration {
            cpu_gflops: gflops,
            download_mbps: download_mbps(client).await,
            latency_ms: latency,
            measured_at: now_ms(),
            accelerator_tflops: accelerator_tflops(&engines),
        },
        engines,
    ))
}

/// After `setup-torch`: when this agent has joined, tells its control the
/// engines now (a running agent also reports them at its next start).
pub async fn report_engines_now(data_dir: &Path, trainer: Arc<dyn Trainer>) {
    let Ok(Some(c)) = creds::load(data_dir) else {
        return;
    };
    let client = Client::new(&c.server, Some(c.token.clone()));
    let Some((cal, engines)) = calibrate(&client, &trainer).await else {
        return;
    };
    let body = AgentEngines {
        calibration: Some(cal),
        engines,
    };
    match client.engines(&body).await {
        Ok(()) => println!("reported the engines to {}", c.server),
        Err(e) => println!(
            "could not report the engines to {} ({e}); the agent reports them when it starts",
            c.server
        ),
    }
}

/// Prints what this agent holds and whether its control answers.
pub async fn status(data_dir: &Path) -> anyhow::Result<String> {
    let Some(c) = creds::load(data_dir)? else {
        return Ok(format!("not joined (data dir {})", data_dir.display()));
    };
    let client = Client::new(&c.server, None);
    let reach = match client.status().await {
        Ok(s) => format!(
            "reachable (control {}, API {}, {} nodes online, {} runs active)",
            s.control_version, s.api_version, s.nodes_online, s.runs_active
        ),
        Err(e) => format!("unreachable: {e}"),
    };
    Ok(format!(
        "node {} \"{}\"\nserver {}\ncontrol {}\ndata dir {}",
        c.node_id,
        c.name,
        c.server,
        reach,
        data_dir.display()
    ))
}

/// Tells the control this node leaves (best effort) and deletes the
/// credentials and caches.
pub async fn leave(data_dir: &Path) -> anyhow::Result<String> {
    let Some(c) = creds::load(data_dir)? else {
        return Ok("not joined".into());
    };
    let client = Client::new(&c.server, Some(c.token.clone()));
    let told = match client.leave().await {
        Ok(()) | Err(CallError::Forbidden(_)) | Err(CallError::Unauthorized(_)) => true,
        Err(e) => {
            tracing::warn!("telling the control: {e}");
            false
        }
    };
    creds::delete(data_dir);
    for dir in ["datasets", "vocab", "state", crate::torch::WORK_DIR] {
        let _ = std::fs::remove_dir_all(data_dir.join(dir));
    }
    Ok(if told {
        format!("left {} (node {})", c.server, c.node_id)
    } else {
        format!(
            "credentials deleted; the control at {} did not answer, remove node {} there",
            c.server, c.node_id
        )
    })
}

struct Current {
    work_id: String,
    abort: Arc<AtomicBool>,
}

struct Inner {
    data_dir: PathBuf,
    creds: Credentials,
    client: Client,
    trainer: Arc<dyn Trainer>,
    probe: SysProbe,
    draining: AtomicBool,
    stop: watch::Sender<Option<Exit>>,
    current: Mutex<Option<Current>>,
    dataset_mem: Mutex<Option<(String, Arc<Vec<u8>>)>>,
    /// The engines last reported to the control.
    engines: Mutex<Option<Vec<EngineInfo>>>,
}

/// Sets the flag when dropped: a unit whose task is cancelled stops training.
struct AbortOnDrop(Arc<AtomicBool>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

struct AbortTaskOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortTaskOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[derive(Clone)]
pub struct Agent {
    inner: Arc<Inner>,
}

impl Agent {
    pub fn new(data_dir: &Path, creds: Credentials, trainer: Arc<dyn Trainer>) -> Agent {
        let client = Client::new(&creds.server, Some(creds.token.clone()));
        let (stop, _) = watch::channel(None);
        Agent {
            inner: Arc::new(Inner {
                data_dir: data_dir.to_path_buf(),
                creds,
                client,
                trainer,
                probe: SysProbe::new(),
                draining: AtomicBool::new(false),
                stop,
                current: Mutex::new(None),
                dataset_mem: Mutex::new(None),
                engines: Mutex::new(None),
            }),
        }
    }

    pub fn node_id(&self) -> &str {
        &self.inner.creds.node_id
    }

    /// Loads the credentials of `data_dir`.
    pub fn from_data_dir(data_dir: &Path, trainer: Arc<dyn Trainer>) -> anyhow::Result<Agent> {
        let c = creds::load(data_dir)?
            .with_context(|| format!("not joined: no credentials in {}", data_dir.display()))?;
        Ok(Agent::new(data_dir, c, trainer))
    }

    fn stopped(&self) -> Option<Exit> {
        *self.inner.stop.borrow()
    }

    fn finish(&self, exit: Exit) {
        self.inner.stop.send_if_modified(|s| {
            if s.is_none() {
                *s = Some(exit);
                true
            } else {
                false
            }
        });
        if let Some(c) = self
            .inner
            .current
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            c.abort.store(true, Ordering::SeqCst);
        }
        self.inner.trainer.shutdown();
    }

    fn revoked(&self) {
        tracing::warn!("this node was revoked by the control: deleting credentials");
        creds::delete(&self.inner.data_dir);
        self.finish(Exit::Revoked);
    }

    /// Sleeps `d` unless the agent stops first; `false` when it stopped.
    async fn nap(&self, d: Duration) -> bool {
        let mut rx = self.inner.stop.subscribe();
        tokio::select! {
            _ = tokio::time::sleep(d) => self.stopped().is_none(),
            _ = rx.wait_for(|s| s.is_some()) => false,
        }
    }

    /// Handles answers that end the agent; `true` when it must stop.
    fn fatal(&self, e: &CallError) -> bool {
        match e {
            CallError::Forbidden(_) => {
                self.revoked();
                true
            }
            CallError::Unauthorized(_) => {
                tracing::error!(
                    "the control does not know this node (removed, or another control); exiting"
                );
                self.finish(Exit::Unknown);
                true
            }
            _ => false,
        }
    }

    /// Heartbeats, claims and trains until `shutdown` resolves or the node
    /// is revoked.
    pub async fn run(
        self,
        shutdown: impl std::future::Future<Output = ()> + Send,
    ) -> anyhow::Result<Exit> {
        tracing::info!(node = %self.inner.creds.node_id, server = %self.inner.creds.server, "agent running");
        prune_states(&self.inner.data_dir.join("state"));
        let _ = std::fs::remove_dir_all(self.inner.data_dir.join(crate::torch::WORK_DIR));
        // Aborted on drop too, so a cancelled `run` stops heartbeating.
        let hb = AbortTaskOnDrop(tokio::spawn(self.clone().heartbeat_loop()));
        // The engines may have changed since the agent joined (PyTorch
        // installed, a GPU added): measure and report them once at start.
        let me = self.clone();
        let _engines = AbortTaskOnDrop(tokio::spawn(async move {
            if let Ok((_, engines)) = measure(&me.inner.trainer).await {
                me.report_engines(engines, None).await;
            }
        }));
        let work = self.clone().work_loop();
        let mut stop_rx = self.inner.stop.subscribe();
        tokio::select! {
            _ = shutdown => self.finish(Exit::Shutdown),
            _ = work => {}
            _ = stop_rx.wait_for(|s| s.is_some()) => {}
        }
        drop(hb);
        // A unit cut short is reported so its round does not wait for the lease.
        let current = self
            .inner
            .current
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|c| c.work_id.clone());
        if let (Some(work_id), Some(Exit::Shutdown)) = (current, self.stopped()) {
            let _ = tokio::time::timeout(
                Duration::from_secs(3),
                self.inner.client.fail(&work_id, "the agent was stopped"),
            )
            .await;
        }
        Ok(self.stopped().unwrap_or(Exit::Shutdown))
    }

    async fn heartbeat_loop(self) {
        let period = Duration::from_secs(self.inner.creds.heartbeat_secs.max(1) as u64);
        let mut unreachable_since: Option<Instant> = None;
        loop {
            let work_id = self
                .inner
                .current
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
                .map(|c| c.work_id.clone());
            let hb = Heartbeat {
                state: if work_id.is_some() {
                    AgentState::Working
                } else {
                    AgentState::Idle
                },
                system: self.inner.probe.sample(),
                work_id,
            };
            match self.inner.client.heartbeat(&hb).await {
                Ok(resp) => {
                    if let Some(since) = unreachable_since.take() {
                        tracing::info!(
                            "control reachable again after {:.0} s",
                            since.elapsed().as_secs_f64()
                        );
                    }
                    for cmd in resp.commands {
                        self.command(cmd);
                    }
                }
                Err(e) if self.fatal(&e) => return,
                Err(e) => {
                    if unreachable_since.is_none() {
                        tracing::warn!("heartbeat: {e}");
                        unreachable_since = Some(Instant::now());
                    }
                }
            }
            if !self.nap(period).await {
                return;
            }
        }
    }

    fn command(&self, cmd: AgentCommand) {
        match cmd {
            AgentCommand::Drain => {
                if !self.inner.draining.swap(true, Ordering::SeqCst) {
                    tracing::info!("draining: finishing the current unit, taking no more");
                }
            }
            AgentCommand::Undrain => {
                if self.inner.draining.swap(false, Ordering::SeqCst) {
                    tracing::info!("back to work");
                }
            }
            AgentCommand::Abort { work_id } => {
                if let Some(c) = self
                    .inner
                    .current
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .as_ref()
                    && c.work_id == work_id
                {
                    tracing::info!(work = %work_id, "the control aborted the current unit");
                    c.abort.store(true, Ordering::SeqCst);
                }
            }
            AgentCommand::Recalibrate => {
                let me = self.clone();
                tokio::spawn(async move {
                    if let Some((cal, engines)) =
                        calibrate(&me.inner.client, &me.inner.trainer).await
                    {
                        if let Err(e) = me.inner.client.calibration(&cal).await {
                            tracing::warn!("sending calibration: {e}");
                        }
                        me.report_engines(engines, Some(cal)).await;
                    }
                });
            }
            AgentCommand::Revoked => self.revoked(),
        }
    }

    /// Tells the control the engines when they differ from the last report.
    async fn report_engines(&self, engines: Vec<EngineInfo>, calibration: Option<Calibration>) {
        let same = self
            .inner
            .engines
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .is_some_and(|last| same_engines(last, &engines));
        if same {
            return;
        }
        let names: Vec<String> = engines
            .iter()
            .map(|e| {
                let devices: Vec<&str> = e.devices.iter().map(|d| d.id.as_str()).collect();
                format!("{} ({})", e.version, devices.join(", "))
            })
            .collect();
        let body = AgentEngines {
            engines: engines.clone(),
            calibration,
        };
        match self.inner.client.engines(&body).await {
            Ok(()) => {
                tracing::info!("engines: {}", names.join("; "));
                *self.inner.engines.lock().unwrap_or_else(|p| p.into_inner()) = Some(engines);
            }
            Err(CallError::Rejected(404 | 405, _)) => {
                tracing::info!(
                    "engines: {} (this control does not take engine reports)",
                    names.join("; ")
                );
                *self.inner.engines.lock().unwrap_or_else(|p| p.into_inner()) = Some(engines);
            }
            Err(e) if self.fatal(&e) => {}
            Err(e) => tracing::warn!("reporting engines: {e}"),
        }
    }

    async fn work_loop(self) {
        let mut backoff = Backoff::new(Duration::from_secs(30));
        let mut unreachable = false;
        // Right after a unit the next round usually starts within moments:
        // poll fast for a while, then at the idle pace.
        let mut fast_until: Option<Instant> = None;
        while self.stopped().is_none() {
            if self.inner.draining.load(Ordering::SeqCst) {
                if !self.nap(Duration::from_secs(2)).await {
                    break;
                }
                continue;
            }
            match self.inner.client.claim().await {
                Ok(Some(unit)) => {
                    backoff.reset();
                    unreachable = false;
                    self.execute(unit).await;
                    fast_until = Some(Instant::now() + FAST_CLAIM_WINDOW);
                }
                Ok(None) => {
                    backoff.reset();
                    unreachable = false;
                    let pace = match fast_until {
                        Some(t) if Instant::now() < t => FAST_CLAIM_POLL,
                        _ => IDLE_CLAIM_POLL,
                    };
                    if !self.nap(pace).await {
                        break;
                    }
                }
                Err(e) if self.fatal(&e) => break,
                Err(e) => {
                    if !unreachable {
                        tracing::warn!("claim: {e}; retrying");
                        unreachable = true;
                    }
                    if !self.nap(backoff.step()).await {
                        break;
                    }
                }
            }
        }
    }

    /// Retries `f` while the control is unreachable, for up to `budget`.
    async fn retry<T, F, Fut>(&self, what: &str, budget: Duration, mut f: F) -> CallResult<T>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = CallResult<T>>,
    {
        let start = Instant::now();
        let mut backoff = Backoff::new(Duration::from_secs(10));
        loop {
            match f().await {
                Err(e) if e.retryable() && start.elapsed() < budget && self.stopped().is_none() => {
                    tracing::warn!("{what}: {e}; retrying");
                    tokio::time::sleep(backoff.step()).await;
                }
                other => return other,
            }
        }
    }

    async fn dataset(&self, vid: &str, budget: Duration) -> CallResult<Arc<Vec<u8>>> {
        if let Some((id, b)) = self
            .inner
            .dataset_mem
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            && id == vid
        {
            return Ok(b.clone());
        }
        let path = self
            .inner
            .data_dir
            .join("datasets")
            .join(format!("{vid}.jsonl"));
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(_) => {
                let b = self
                    .retry("dataset download", budget, || {
                        self.inner.client.dataset(vid)
                    })
                    .await?;
                if let Err(e) = write_atomic(&path, &b) {
                    tracing::warn!("caching dataset: {e}");
                }
                prune_cache(&self.inner.data_dir.join("datasets"), KEEP_DATASETS);
                b
            }
        };
        let arc = Arc::new(bytes);
        *self
            .inner
            .dataset_mem
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some((vid.to_string(), arc.clone()));
        Ok(arc)
    }

    async fn vocab(&self, run: &str, vocab_id: &str, budget: Duration) -> CallResult<Vec<u8>> {
        let safe: String = vocab_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();
        let path = self
            .inner
            .data_dir
            .join("vocab")
            .join(format!("{safe}.json"));
        if let Ok(b) = std::fs::read(&path) {
            return Ok(b);
        }
        let b = self
            .retry("vocabulary download", budget, || {
                self.inner.client.vocab(run)
            })
            .await?;
        if let Err(e) = write_atomic(&path, &b) {
            tracing::warn!("caching vocabulary: {e}");
        }
        prune_cache(&self.inner.data_dir.join("vocab"), 32);
        Ok(b)
    }

    /// `state/<run>.bin` for the native engine (as v1), `state/<run>.pytorch.bin`
    /// for PyTorch: each engine keeps its own optimizer state.
    fn state_path(&self, run: &str, engine: EngineKind) -> PathBuf {
        let name = match engine {
            EngineKind::Native => format!("{run}.bin"),
            EngineKind::Pytorch => format!("{run}.pytorch.bin"),
        };
        self.inner.data_dir.join("state").join(name)
    }

    /// The inner optimizer state kept for `run` on `engine`, when it follows
    /// from the previous round (a node that missed rounds starts fresh). The
    /// state of another engine is dropped: the engine changed.
    fn load_state(&self, run: &str, round: u32, engine: EngineKind) -> Option<Vec<u8>> {
        for other in [EngineKind::Native, EngineKind::Pytorch] {
            if other != engine {
                let _ = std::fs::remove_file(self.state_path(run, other));
            }
        }
        let b = std::fs::read(self.state_path(run, engine)).ok()?;
        if b.len() < 4 {
            return None;
        }
        let saved = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        (saved + 1 == round).then(|| b[4..].to_vec())
    }

    fn save_state(&self, run: &str, round: u32, engine: EngineKind, state: &[u8]) {
        let mut b = round.to_le_bytes().to_vec();
        b.extend_from_slice(state);
        if let Err(e) = write_atomic(&self.state_path(run, engine), &b) {
            tracing::warn!("saving optimizer state: {e}");
        }
    }

    async fn execute(&self, unit: WorkUnit) {
        let abort = Arc::new(AtomicBool::new(false));
        let _guard = AbortOnDrop(abort.clone());
        *self.inner.current.lock().unwrap_or_else(|p| p.into_inner()) = Some(Current {
            work_id: unit.id.clone(),
            abort: abort.clone(),
        });
        tracing::info!(
            run = %unit.run_id, round = unit.round, work = %unit.id,
            shard = format!("{}/{}", unit.shard.index + 1, unit.shard.count),
            batch = unit.batch, steps = unit.steps, engine = ?unit.engine, "work unit"
        );
        self.execute_inner(&unit, &abort).await;
        *self.inner.current.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    async fn execute_inner(&self, unit: &WorkUnit, abort: &Arc<AtomicBool>) {
        let lease = Duration::from_secs(unit.lease_secs.max(2) as u64);
        let points: Arc<Mutex<Vec<StepPoint>>> = Arc::default();
        let (done_tx, done_rx) = watch::channel(false);
        let reporter = tokio::spawn(report_loop(
            self.clone(),
            unit.id.clone(),
            lease,
            points.clone(),
            abort.clone(),
            done_rx,
        ));
        let finish_reporter = |reporter: tokio::task::JoinHandle<()>| async move {
            let _ = done_tx.send(true);
            let _ = reporter.await;
        };

        let inputs = async {
            let dataset = self.dataset(&unit.dataset_version, lease * 4).await?;
            let vocab = self.vocab(&unit.run_id, &unit.vocab_id, lease * 4).await?;
            let global = self
                .retry("weights download", lease * 4, || {
                    self.inner.client.weights(&unit.run_id, unit.round)
                })
                .await?;
            Ok::<_, CallError>((dataset, vocab, global))
        };
        let (dataset, vocab, global) = match inputs.await {
            Ok(v) => v,
            Err(e) => {
                finish_reporter(reporter).await;
                if !self.fatal(&e) && !abort.load(Ordering::SeqCst) {
                    tracing::warn!("fetching the unit's inputs: {e}");
                    let _ = self
                        .inner
                        .client
                        .fail(&unit.id, &format!("fetching inputs: {e}"))
                        .await;
                }
                return;
            }
        };
        if abort.load(Ordering::SeqCst) {
            finish_reporter(reporter).await;
            return;
        }
        let state = self.load_state(&unit.run_id, unit.round, unit.engine);
        let device = self.inner.trainer.device_for(unit);
        let trainer = self.inner.trainer.clone();
        let unit2 = unit.clone();
        let (pts, ab) = (points.clone(), abort.clone());
        let started = Instant::now();
        let (outcome, train_ms) = tokio::task::spawn_blocking(move || {
            let input = InnerInput {
                unit: &unit2,
                dataset: &dataset,
                vocab: &vocab,
                global: &global,
                state: state.as_deref(),
                abort: Some(&ab),
            };
            let mut clock = StepClock::default();
            let outcome = trainer.run_inner(input, &mut |p| {
                clock.tick(&p, unit2.batch);
                let mut buf = pts.lock().unwrap_or_else(|p| p.into_inner());
                if buf.len() < MAX_BUFFERED_POINTS {
                    buf.push(p);
                }
                !ab.load(Ordering::SeqCst)
            });
            let train_ms = outcome.as_ref().ok().and_then(|r| clock.train_ms(r.steps));
            (outcome, train_ms)
        })
        .await
        .unwrap_or_else(|e| {
            (
                Err(TrainError::Failed(format!("the trainer panicked: {e}"))),
                None,
            )
        });
        let duration_ms = started.elapsed().as_millis() as u64;
        finish_reporter(reporter).await;

        match outcome {
            Ok(_) | Err(TrainError::Aborted) if abort.load(Ordering::SeqCst) => {
                tracing::info!(work = %unit.id, "unit stopped: the control does not need its result");
            }
            Err(TrainError::Aborted) => {}
            Err(TrainError::Failed(msg)) => {
                tracing::error!(work = %unit.id, "training failed: {msg}");
                let _ = self
                    .retry("reporting a failure", lease, || {
                        self.inner.client.fail(&unit.id, &msg)
                    })
                    .await;
            }
            Ok(result) => {
                let meta = WorkResultMeta {
                    examples: result.examples,
                    steps: result.steps,
                    final_loss: result.final_loss,
                    duration_ms,
                    engine: unit.engine,
                    device: Some(device),
                    tokens: crate::torch::lm_tokens(unit, result.examples),
                    train_ms,
                };
                let body = result.weights;
                let sent = self
                    .retry("uploading the result", lease * 2, || {
                        self.inner.client.result(&unit.id, &meta, body.clone())
                    })
                    .await;
                match sent {
                    Ok(()) => {
                        tracing::info!(
                            work = %unit.id, loss = meta.final_loss, examples = meta.examples,
                            duration_ms, train_ms = ?meta.train_ms, "result uploaded"
                        );
                        if let Some(s) = &result.state {
                            self.save_state(&unit.run_id, unit.round, unit.engine, s);
                        }
                    }
                    Err(CallError::Conflict(m)) => {
                        tracing::warn!(work = %unit.id, "result not used: {m}");
                    }
                    Err(e) if self.fatal(&e) => {}
                    Err(e) => tracing::error!(work = %unit.id, "uploading the result: {e}"),
                }
            }
        }
    }
}

/// Sends step metrics at most every 500 ms (renewing the lease), or a lease
/// renewal when there is nothing to send, until `done` turns true.
async fn report_loop(
    agent: Agent,
    work: String,
    lease: Duration,
    points: Arc<Mutex<Vec<StepPoint>>>,
    abort: Arc<AtomicBool>,
    mut done: watch::Receiver<bool>,
) {
    let mut last_contact = Instant::now();
    let renew_every = lease / 3;
    loop {
        let finishing = tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(500)) => *done.borrow(),
            r = done.changed() => r.is_err() || *done.borrow(),
        };
        let batch = std::mem::take(&mut *points.lock().unwrap_or_else(|p| p.into_inner()));
        let answer = if !batch.is_empty() {
            let wm = WorkMetrics {
                points: batch.clone(),
                system: Some(agent.inner.probe.sample()),
            };
            let r = agent.inner.client.metrics(&work, &wm).await;
            if r.as_ref().is_err_and(|e| e.retryable()) {
                // Keep them for the next try (bounded).
                let mut buf = points.lock().unwrap_or_else(|p| p.into_inner());
                let mut merged = batch;
                merged.append(&mut buf);
                merged.truncate(MAX_BUFFERED_POINTS);
                *buf = merged;
            }
            Some(r)
        } else if last_contact.elapsed() >= renew_every && !finishing {
            Some(agent.inner.client.lease(&work).await)
        } else {
            None
        };
        match &answer {
            Some(Ok(r)) => {
                last_contact = Instant::now();
                if !r.keep_going && !abort.swap(true, Ordering::SeqCst) {
                    tracing::info!(work = %work, "the control asked to stop this unit");
                }
            }
            Some(Err(e)) if agent.fatal(e) => abort.store(true, Ordering::SeqCst),
            Some(Err(e)) => tracing::debug!("metrics: {e}"),
            None => {}
        }
        if finishing {
            let empty = points.lock().unwrap_or_else(|p| p.into_inner()).is_empty();
            if empty || matches!(answer, Some(Err(_))) {
                return;
            }
        }
    }
}

/// Same engines and devices (measured throughputs move between probes and do not count).
fn same_engines(a: &[EngineInfo], b: &[EngineInfo]) -> bool {
    let key = |e: &[EngineInfo]| -> Vec<(EngineKind, String, Vec<String>)> {
        e.iter()
            .map(|e| {
                (
                    e.kind,
                    e.version.clone(),
                    e.devices.iter().map(|d| d.id.clone()).collect(),
                )
            })
            .collect()
    };
    key(a) == key(b)
}

/// Keeps the `keep` most recently modified files of `dir`.
fn prune_cache(dir: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    if files.len() <= keep {
        return;
    }
    files.sort();
    for (_, p) in &files[..files.len() - keep] {
        let _ = std::fs::remove_file(p);
    }
}

/// Drops optimizer states of runs not trained for a week.
fn prune_states(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let week = Duration::from_secs(7 * 24 * 3600);
    for e in entries.flatten() {
        if let Ok(m) = e.metadata()
            && m.modified()
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > week)
        {
            let _ = std::fs::remove_file(e.path());
        }
    }
}
