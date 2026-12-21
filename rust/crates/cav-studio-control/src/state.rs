//! Shared state of the control: the store, the runtime view of nodes and
//! runs, the event hub and the caches. One mutex guards [`Inner`]; nothing
//! slow (engine work, file reads of weights) happens while it is held.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use cav_studio_proto::{
    AgentCommand, DatasetKind, Event, Member, MemberOutcome, MetricPoint, Node, NodeId, NodeState,
    NodeWork, Run, RunId, RunState, Shard, SystemSample, WorkId, WorkResultMeta,
};
use tokio::sync::{Notify, broadcast};

use crate::engine::SharedEngine;
use crate::paths::Paths;
use crate::store::{RunExtra, Store};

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
    /// Every run, finished ones included.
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
    /// Examples/s of each node in its last finished unit of this run.
    pub speeds: HashMap<NodeId, f64>,
    /// Last error a member reported.
    pub last_failure: Option<String>,
}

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

    pub fn save_run(&self, id: &str) {
        if let Some(r) = self.runs.get(id)
            && let Err(e) = self.store.save_run(&r.run, &r.extra)
        {
            tracing::error!(run = id, "saving run: {e}");
        }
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
