//! Shared state of the control: the store, the runtime view of nodes and
//! runs, the event hub and the caches. One mutex guards [`Inner`]; nothing
//! slow (engine work, file reads of weights) happens while it is held.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use cav_studio_proto::{
    ActivityItem, AgentCommand, DatasetKind, EngineKind, Event, Member, MemberOutcome, MetricPoint,
    Node, NodeId, NodeState, NodeWork, Run, RunId, RunState, Shard, SystemSample, WorkId,
    WorkResultMeta,
};
use rusqlite::Connection;
use serde_json::Value;
use tokio::sync::{Notify, broadcast};

use crate::engine::SharedEngine;
use crate::paths::Paths;
use crate::store::{RunExtra, Store};

/// Default cap of a `path` dataset source.
pub const DEFAULT_MAX_PATH_BYTES: u64 = 4 << 30;
/// Finished runs kept in memory (the others are read from the store).
pub const FINISHED_RUNS_IN_MEMORY: usize = 64;

#[derive(Debug, Clone)]
pub struct Config {
    pub data_dir: PathBuf,
    pub listen: SocketAddr,
    /// URLs agents can use to reach this control; empty = LAN IPv4 addresses.
    pub advertise: Vec<String>,
    pub heartbeat_secs: u32,
    pub lease_secs: u32,
    /// Period of the coordinator's housekeeping tick.
    pub tick_ms: u64,
    /// Largest total size of the files a `path` dataset source may read.
    pub max_path_bytes: u64,
}

impl Config {
    pub fn new(data_dir: PathBuf, listen: SocketAddr) -> Config {
        Config {
            data_dir,
            listen,
            advertise: vec![],
            heartbeat_secs: 5,
            lease_secs: 30,
            tick_ms: 250,
            max_path_bytes: DEFAULT_MAX_PATH_BYTES,
        }
    }
}

pub struct App {
    pub cfg: Config,
    pub paths: Paths,
    pub engine: SharedEngine,
    pub admin_token: String,
    pub key: [u8; 32],
    pub inner: Mutex<Inner>,
    /// A second store connection for lists and charts: they never wait for
    /// the coordinator's lock. Never lock `inner` while holding it.
    pub reader: Mutex<Connection>,
    /// Row counts answered as `total` of unfiltered lists.
    pub counts: Counts,
    pub events: EventHub,
    /// Wakes the coordinator loop before its next tick.
    pub wake: Notify,
    pub started_at: i64,
    pub server_urls: Vec<String>,
    pub datasets: Mutex<HashMap<String, Arc<LoadedDataset>>>,
    /// Set to `true` when the control shuts down (ends SSE streams).
    pub shutdown: tokio::sync::watch::Sender<bool>,
}

impl App {
    pub fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }
    pub fn hb_ms(&self) -> i64 {
        self.cfg.heartbeat_secs as i64 * 1000
    }
    pub fn lease_ms(&self) -> i64 {
        self.cfg.lease_secs as i64 * 1000
    }
    pub fn read(&self) -> MutexGuard<'_, Connection> {
        self.reader.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// Counters of the tables whose `total` would otherwise need a full count.
#[derive(Debug, Default)]
pub struct Counts {
    pub runs: AtomicU64,
    pub datasets: AtomicU64,
    pub architectures: AtomicU64,
}

impl Counts {
    pub fn get(c: &AtomicU64) -> u64 {
        c.load(Ordering::Relaxed)
    }
    pub fn add(c: &AtomicU64) {
        c.fetch_add(1, Ordering::Relaxed);
    }
    pub fn sub(c: &AtomicU64) {
        let mut v = c.load(Ordering::Relaxed);
        while v > 0 {
            match c.compare_exchange_weak(v, v - 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(now) => v = now,
            }
        }
    }
}

/// A dataset version loaded from the data dir.
#[derive(Debug)]
pub struct LoadedDataset {
    pub id: String,
    pub kind: DatasetKind,
    pub jsonl: Vec<u8>,
    pub categories: BTreeMap<String, String>,
}

impl LoadedDataset {
    pub fn view(&self) -> crate::engine::DatasetRef<'_> {
        crate::engine::DatasetRef {
            id: &self.id,
            kind: self.kind,
            jsonl: &self.jsonl,
            categories: &self.categories,
        }
    }
}

pub struct Inner {
    pub store: Store,
    pub nodes: BTreeMap<NodeId, NodeRt>,
    /// token hash → node id
    pub tokens: HashMap<String, NodeId>,
    /// Runs not finished, and the last finished ones; the store has all.
    pub runs: BTreeMap<RunId, RunRt>,
}

pub struct NodeRt {
    /// Static fields and `last_seen`; `state` and `work` are computed by [`Inner::node_view`].
    pub node: Node,
    pub token_hash: String,
    pub revoked: bool,
    pub draining: bool,
    pub offline: bool,
    pub commands: Vec<AgentCommand>,
    pub samples: VecDeque<SystemSample>,
}

impl NodeRt {
    /// Can take a new work unit (ignoring other runs).
    pub fn available(&self) -> bool {
        !self.revoked && !self.offline && !self.draining
    }
}

pub struct RunRt {
    pub run: Run,
    pub extra: RunExtra,
    pub phase: Phase,
    /// Examples/s of each node with each engine in this run (smoothed).
    pub speeds: HashMap<(NodeId, EngineKind), f64>,
    /// Last error a member reported.
    pub last_failure: Option<String>,
    /// The state last written to the store (a change is a `run_state` line
    /// of the activity feed).
    pub saved_state: RunState,
    /// Why no round can start (no member can train): shown as `Run.error`
    /// while it lasts.
    pub waiting: Option<String>,
}

impl RunRt {
    pub fn new(run: Run, extra: RunExtra) -> RunRt {
        // A reason to wait saved before a restart is cleared like a new one.
        let waiting = run.error.clone().filter(|e| e.starts_with(WAITING_PREFIX));
        RunRt {
            saved_state: run.state,
            run,
            extra,
            phase: Phase::Idle,
            speeds: HashMap::new(),
            last_failure: None,
            waiting,
        }
    }
}

/// How the reason a run waits for members starts (in `run.error`).
pub const WAITING_PREFIX: &str = "waiting for members that can train this run";

#[derive(Debug)]
pub enum Phase {
    /// Between rounds: the next one starts when enough members are available.
    Idle,
    Round(RoundRt),
    /// The round's results are being averaged and evaluated.
    Closing(u32),
}

#[derive(Debug)]
pub struct RoundRt {
    pub round: u32,
    pub started_at: i64,
    pub deadline: i64,
    pub lr: f64,
    pub units: Vec<UnitRt>,
}

#[derive(Debug)]
pub struct UnitRt {
    pub id: WorkId,
    pub node_id: NodeId,
    pub shard: Shard,
    pub batch: u32,
    pub seed: u64,
    pub status: UnitStatus,
    pub engine: EngineKind,
    pub device: Option<String>,
    pub lease_until: i64,
    pub claimed_at: Option<i64>,
    pub last_sys_t: i64,
}

#[derive(Debug, Clone)]
pub enum UnitStatus {
    /// Waiting for its node to claim it.
    Assigned,
    Claimed,
    Uploaded {
        meta: WorkResultMeta,
        bytes: u64,
    },
    Ended(MemberOutcome),
}

impl UnitRt {
    pub fn live(&self) -> bool {
        matches!(self.status, UnitStatus::Assigned | UnitStatus::Claimed)
    }
}

impl RunRt {
    /// The node's current membership entry (not left).
    pub fn member(&self, node: &str) -> Option<&Member> {
        self.run
            .members
            .iter()
            .find(|m| m.node_id == node && m.left_round.is_none())
    }
    pub fn member_mut(&mut self, node: &str) -> Option<&mut Member> {
        self.run
            .members
            .iter_mut()
            .find(|m| m.node_id == node && m.left_round.is_none())
    }
    pub fn round_mut(&mut self) -> Option<&mut RoundRt> {
        match &mut self.phase {
            Phase::Round(r) => Some(r),
            _ => None,
        }
    }
    pub fn round(&self) -> Option<&RoundRt> {
        match &self.phase {
            Phase::Round(r) => Some(r),
            _ => None,
        }
    }
    /// The live unit of `node` in the open round, if any.
    pub fn live_unit(&self, node: &str) -> Option<&UnitRt> {
        self.round()?
            .units
            .iter()
            .find(|u| u.node_id == node && u.live())
    }
}

impl Inner {
    /// The run, round and unit a node holds right now.
    pub fn node_work(&self, node: &str) -> Option<NodeWork> {
        self.runs
            .values()
            .filter(|r| r.run.state == RunState::Running)
            .find_map(|r| {
                let round = r.round()?;
                round
                    .units
                    .iter()
                    .find(|u| u.node_id == node && u.live())
                    .map(|u| NodeWork {
                        run_id: r.run.id.clone(),
                        round: round.round,
                        work_id: u.id.clone(),
                    })
            })
    }

    pub fn node_view(&self, id: &str) -> Option<Node> {
        let rt = self.nodes.get(id)?;
        let work = if rt.revoked { None } else { self.node_work(id) };
        let state = if rt.revoked {
            NodeState::Revoked
        } else if rt.offline {
            NodeState::Offline
        } else if rt.draining {
            NodeState::Draining
        } else if work.is_some() {
            NodeState::Busy
        } else {
            NodeState::Online
        };
        Some(Node {
            state,
            work,
            ..rt.node.clone()
        })
    }

    pub fn emit_node(&self, events: &EventHub, id: &str) {
        if let Some(node) = self.node_view(id) {
            events.send(Event::NodeUpdated { node });
        }
    }

    pub fn emit_run(&self, events: &EventHub, id: &str) {
        if let Some(r) = self.runs.get(id) {
            events.send(Event::RunUpdated { run: r.run.clone() });
        }
    }

    /// Writes the run to the store; a new state is a line of the activity feed.
    pub fn save_run(&mut self, events: &EventHub, id: &str) {
        let now = crate::util::now_ms();
        let Some(r) = self.runs.get_mut(id) else {
            return;
        };
        if let Err(e) = self.store.save_run(&r.run, &r.extra, now) {
            tracing::error!(run = id, "saving run: {e}");
            return;
        }
        if r.saved_state != r.run.state {
            let from = r.saved_state;
            r.saved_state = r.run.state;
            let mut data =
                serde_json::json!({"state": r.run.state, "from": from, "round": r.run.round});
            if let Some(e) = &r.run.error {
                data["error"] = Value::from(e.as_str());
            }
            let (rid, name) = (r.run.id.clone(), r.run.name.clone());
            self.activity(events, "run_state", Some((&rid, &name)), None, data);
        }
    }

    /// The display name of a node, if known.
    pub fn node_name(&self, id: &str) -> Option<String> {
        self.nodes.get(id).map(|n| n.node.name.clone())
    }

    /// Writes a line of the activity feed and sends it as an event.
    pub fn activity(
        &self,
        events: &EventHub,
        kind: &str,
        run: Option<(&str, &str)>,
        node: Option<&str>,
        data: Value,
    ) {
        let mut item = ActivityItem {
            seq: 0,
            t: crate::util::now_ms(),
            kind: kind.to_string(),
            run_id: run.map(|r| r.0.to_string()),
            node_id: node.map(String::from),
            run_name: run.map(|r| r.1.to_string()),
            node_name: node.and_then(|n| self.node_name(n)),
            data,
        };
        match self.store.insert_activity(&mut item) {
            Ok(()) => events.send(Event::Activity { item }),
            Err(e) => tracing::error!("saving activity: {e}"),
        }
    }

    /// A run with its extra state, from memory or from the store.
    pub fn run_snapshot(&self, id: &str) -> rusqlite::Result<Option<(Run, RunExtra)>> {
        if let Some(r) = self.runs.get(id) {
            return Ok(Some((r.run.clone(), r.extra.clone())));
        }
        self.store.load_run(id)
    }

    /// Drops the oldest finished runs from memory, keeping
    /// [`FINISHED_RUNS_IN_MEMORY`] of them.
    pub fn evict_finished(&mut self) {
        let mut finished: Vec<(i64, String)> = self
            .runs
            .values()
            .filter(|r| r.run.state.finished() && matches!(r.phase, Phase::Idle))
            .map(|r| {
                (
                    r.run.finished_at.unwrap_or(r.run.created_at),
                    r.run.id.clone(),
                )
            })
            .collect();
        if finished.len() <= FINISHED_RUNS_IN_MEMORY {
            return;
        }
        finished.sort();
        let excess = finished.len() - FINISHED_RUNS_IN_MEMORY;
        for (_, id) in finished.into_iter().take(excess) {
            self.runs.remove(&id);
        }
    }
}

/// Whether a run state is final.
pub trait Finished {
    fn finished(&self) -> bool;
}

impl Finished for RunState {
    fn finished(&self) -> bool {
        matches!(
            self,
            RunState::Completed | RunState::Failed | RunState::Stopped
        )
    }
}

/// Fan-out of [`Event`]s to every SSE subscriber. Metric points are
/// collected and sent as one `metrics` event at most every 500 ms.
pub struct EventHub {
    tx: broadcast::Sender<Event>,
    pending: Mutex<Vec<MetricPoint>>,
}

impl Default for EventHub {
    fn default() -> Self {
        Self::new()
    }
}

impl EventHub {
    pub fn new() -> EventHub {
        let (tx, _) = broadcast::channel(4096);
        EventHub {
            tx,
            pending: Mutex::new(Vec::new()),
        }
    }
    pub fn send(&self, e: Event) {
        let _ = self.tx.send(e);
    }
    pub fn subscribe(&self) -> broadcast::Receiver<Event> {
        self.tx.subscribe()
    }
    pub fn metrics(&self, points: &[MetricPoint]) {
        if self.tx.receiver_count() == 0 || points.is_empty() {
            return;
        }
        self.pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend_from_slice(points);
    }
    /// Sends the collected points, if any.
    pub fn flush(&self) {
        let points = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|p| p.into_inner()));
        if !points.is_empty() {
            self.send(Event::Metrics { points });
        }
    }
}

pub type SharedApp = Arc<App>;
