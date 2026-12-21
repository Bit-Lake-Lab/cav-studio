//! In-process harness: a control on a random port with a temp data dir and
//! agents running the toy trainer.

#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cav_studio_agent::{Agent, Exit, JoinOptions, Trainer};
use cav_studio_control::toy::ToyEngine;
use cav_studio_control::{Config, Control, SharedEngine};
use cav_studio_proto::*;
use reqwest::StatusCode;
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio::task::JoinHandle;

pub struct Harness {
    pub engine: SharedEngine,
    pub dir: tempfile::TempDir,
    pub control: Option<Control>,
    pub url: String,
    pub token: String,
    pub port: u16,
    pub http: reqwest::Client,
}

pub struct AgentHandle {
    pub node_id: String,
    pub data_dir: PathBuf,
    pub task: JoinHandle<anyhow::Result<Exit>>,
    pub stop: Option<tokio::sync::oneshot::Sender<()>>,
}

impl AgentHandle {
    /// Stops it as a crash would: no more heartbeats, no goodbye.
    pub fn kill(&self) {
        self.task.abort();
    }
    pub async fn stop(mut self) -> anyhow::Result<Exit> {
        if let Some(s) = self.stop.take() {
            let _ = s.send(());
        }
        self.task.await?
    }
}

pub fn init_tracing() {
    let _ = tracing_subscriber_init();
}

fn tracing_subscriber_init() -> Option<()> {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("TEST_LOG").is_some() {
            let _ = tracing_subscriber::fmt()
                .with_env_filter("info")
                .with_test_writer()
                .try_init();
        }
    });
    Some(())
}

fn config(dir: &std::path::Path, port: u16) -> Config {
    let mut cfg = Config::new(
        dir.join("control"),
        format!("127.0.0.1:{port}").parse().unwrap(),
    );
    cfg.heartbeat_secs = 1;
    cfg.lease_secs = 3;
    cfg.tick_ms = 50;
    cfg
}

impl Harness {
    /// A control with the toy engine.
    pub async fn start() -> Harness {
        Harness::start_with(Arc::new(ToyEngine)).await
    }

    pub async fn start_with(engine: SharedEngine) -> Harness {
        let dir = tempfile::Builder::new()
            .prefix("cav-studio-test")
            .tempdir()
            .unwrap();
        Harness::start_in(dir, engine).await
    }

    /// A control on the data dir `dir/control` (which may hold old data).
    pub async fn start_in(dir: tempfile::TempDir, engine: SharedEngine) -> Harness {
        init_tracing();
        cav_studio_agent::client::install_crypto();
        let control = cav_studio_control::start(config(dir.path(), 0), engine.clone())
            .await
            .unwrap();
        let url = control.url();
        let token = control.admin_token().to_string();
        let port = control.addr.port();
        Harness {
            engine,
            dir,
            control: Some(control),
            url,
            token,
            port,
            http: reqwest::Client::new(),
        }
    }

    /// Kills the control (as a crash) and starts a new one on the same port and data dir.
    pub async fn restart(&mut self) {
        if let Some(c) = self.control.take() {
            c.kill();
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        let mut last = None;
        for _ in 0..50 {
            match cav_studio_control::start(config(self.dir.path(), self.port), self.engine.clone())
                .await
            {
                Ok(c) => {
                    self.control = Some(c);
                    return;
                }
                Err(e) => {
                    last = Some(e);
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
        panic!("control did not restart: {last:?}");
    }

    pub fn path(&self, p: &str) -> String {
        format!("{}{p}", self.url)
    }

    pub async fn send(
        &self,
        method: reqwest::Method,
        p: &str,
        body: Option<serde_json::Value>,
    ) -> (StatusCode, Vec<u8>) {
        let mut rb = self
            .http
            .request(method, self.path(p))
            .bearer_auth(&self.token);
        if let Some(b) = body {
            rb = rb.json(&b);
        }
        let resp = rb.send().await.unwrap();
        let status = resp.status();
        (status, resp.bytes().await.unwrap().to_vec())
    }

    pub async fn get<T: DeserializeOwned>(&self, p: &str) -> T {
        let (s, b) = self.send(reqwest::Method::GET, p, None).await;
        assert!(
            s.is_success(),
            "GET {p}: {s} {}",
            String::from_utf8_lossy(&b)
        );
        serde_json::from_slice(&b).unwrap()
    }

    pub async fn post<T: DeserializeOwned>(&self, p: &str, body: impl Serialize) -> T {
        let (s, b) = self
            .send(
                reqwest::Method::POST,
                p,
                Some(serde_json::to_value(body).unwrap()),
            )
            .await;
        assert!(
            s.is_success(),
            "POST {p}: {s} {}",
            String::from_utf8_lossy(&b)
        );
        serde_json::from_slice(&b).unwrap()
    }

    pub async fn put<T: DeserializeOwned>(&self, p: &str, body: impl Serialize) -> T {
        let (s, b) = self
            .send(
                reqwest::Method::PUT,
                p,
                Some(serde_json::to_value(body).unwrap()),
            )
            .await;
        assert!(
            s.is_success(),
            "PUT {p}: {s} {}",
            String::from_utf8_lossy(&b)
        );
        serde_json::from_slice(&b).unwrap()
    }

    pub async fn send_json<T: DeserializeOwned>(
        &self,
        method: reqwest::Method,
        p: &str,
        body: impl Serialize,
    ) -> T {
        let (s, b) = self
            .send(method.clone(), p, Some(serde_json::to_value(body).unwrap()))
            .await;
        assert!(
            s.is_success(),
            "{method} {p}: {s} {}",
            String::from_utf8_lossy(&b)
        );
        serde_json::from_slice(&b).unwrap()
    }

    pub async fn code(&self, max_uses: Option<u32>, ttl_secs: Option<u64>) -> String {
        let c: EnrollCodeCreated = self
            .post(
                "/v1/enroll-codes",
                CreateEnrollCode {
                    labels: vec![],
                    ttl_secs,
                    max_uses,
                },
            )
            .await;
        c.enroll.code
    }

    pub async fn spawn_agent(&self, name: &str, trainer: Arc<dyn Trainer>) -> AgentHandle {
        let code = self.code(None, None).await;
        let data_dir = self.dir.path().join(format!("agent-{name}"));
        let creds = cav_studio_agent::join(
            &data_dir,
            JoinOptions {
                server: self.url.clone(),
                code,
                name: Some(name.to_string()),
                labels: vec![],
            },
            trainer.clone(),
        )
        .await
        .unwrap();
        let agent = Agent::new(&data_dir, creds.clone(), trainer);
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(agent.run(async move {
            let _ = rx.await;
        }));
        AgentHandle {
            node_id: creds.node_id,
            data_dir,
            task,
            stop: Some(tx),
        }
    }

    /// Polls `f` every 50 ms until it answers `Some`, or panics after `timeout`.
    pub async fn wait<T, F, Fut>(&self, what: &str, timeout: Duration, mut f: F) -> T
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Option<T>>,
    {
        let start = Instant::now();
        loop {
            if let Some(v) = f().await {
                return v;
            }
            if start.elapsed() > timeout {
                panic!("timed out waiting for {what}");
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    pub async fn node(&self, id: &str) -> Node {
        self.get(&format!("/v1/nodes/{id}")).await
    }

    pub async fn run(&self, id: &str) -> Run {
        self.get(&format!("/v1/runs/{id}")).await
    }

    /// Every round of a run, oldest first.
    pub async fn rounds(&self, id: &str) -> Vec<RoundRecord> {
        self.all(&format!("/v1/runs/{id}/rounds?sort=round")).await
    }

    /// Every item of a paged list, following `next_cursor`.
    pub async fn all<T: DeserializeOwned>(&self, p: &str) -> Vec<T> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        let sep = if p.contains('?') { '&' } else { '?' };
        loop {
            let url = match &cursor {
                Some(c) => format!("{p}{sep}limit=500&cursor={c}"),
                None => format!("{p}{sep}limit=500"),
            };
            let page: Page<T> = self.get(&url).await;
            out.extend(page.items);
            match page.next_cursor {
                Some(c) => cursor = Some(c),
                None => return out,
            }
        }
    }

    pub async fn wait_online(&self, ids: &[&str]) {
        for id in ids {
            self.wait(
                &format!("node {id} online"),
                Duration::from_secs(10),
                || async {
                    let n = self.node(id).await;
                    matches!(n.state, NodeState::Online | NodeState::Busy).then_some(())
                },
            )
            .await;
        }
    }

    pub async fn wait_round(&self, run: &str, round: u32, timeout: Duration) -> Run {
        self.wait(&format!("run {run} at round {round}"), timeout, || async {
            let r = self.run(run).await;
            assert!(
                !matches!(r.state, RunState::Failed),
                "run failed: {:?}",
                r.error
            );
            (r.round >= round).then_some(r)
        })
        .await
    }

    pub async fn wait_state(&self, run: &str, state: RunState, timeout: Duration) -> Run {
        self.wait(&format!("run {run} {state:?}"), timeout, || async {
            let r = self.run(run).await;
            if r.state == RunState::Failed && state != RunState::Failed {
                panic!("run failed: {:?}", r.error);
            }
            (r.state == state).then_some(r)
        })
        .await
    }

    pub async fn toy_dataset(&self) -> Dataset {
        self.post(
            "/v1/datasets",
            CreateDataset {
                name: "toy".into(),
                kind: DatasetKind::Text,
                source: DatasetSource::Synthetic {
                    generator: "semantic_toy".into(),
                    records: 200,
                    seed: 7,
                },
            },
        )
        .await
    }

    pub async fn create_run(&self, dataset: &Dataset, recipe: Recipe, nodes: NodeSelection) -> Run {
        self.post(
            "/v1/runs",
            CreateRun {
                name: "test run".into(),
                dataset_version: dataset.first.as_ref().unwrap().id.clone(),
                architecture: ArchitectureRef::Template { id: "toy".into() },
                recipe,
                nodes,
                parent: None,
                hypothesis: Some("the toy converges".into()),
            },
        )
        .await
    }
}

/// A fast recipe for the toy model.
pub fn toy_recipe(rounds: u32, inner_steps: u32) -> Recipe {
    Recipe {
        rounds,
        inner_steps,
        global_batch: 64,
        inner_lr: 0.1,
        warmup_rounds: 0,
        schedule: Schedule::Constant,
        outer: OuterOptimizer {
            lr: 0.7,
            momentum: 0.9,
            nesterov: true,
        },
        round_timeout_secs: 30,
        eval_every_rounds: 1,
        ..defaults::recipe(Task::EmbeddingSgns)
    }
}

pub fn ids(nodes: &[&str]) -> NodeSelection {
    NodeSelection {
        ids: nodes.iter().map(|s| s.to_string()).collect(),
        auto: false,
        max: None,
    }
}

pub fn fake_hardware() -> Hardware {
    Hardware {
        os: "linux".into(),
        arch: "x86_64".into(),
        hostname: "test".into(),
        cpus: 2,
        mem_total_bytes: 1 << 30,
        gpus: vec![],
        container: false,
    }
}
