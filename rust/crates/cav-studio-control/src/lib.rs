//! CavStudio control plane: the API of docs/API.md, the store, the
//! scheduler and the elastic DiLoCo coordinator (docs/ARCHITECTURE.md).

pub mod api;
pub mod bases;
pub mod coord;
pub mod data;
pub mod engine;
pub mod engine_real;
pub mod engines;
pub mod error;
pub mod lists;
pub mod nodes;
pub mod page;
pub mod paths;
pub mod plan;
pub mod runs;
pub mod series;
pub mod state;
pub mod store;
pub mod toy;
pub mod util;

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Context;
use tokio::task::JoinHandle;

pub use engine::{Engine, SharedEngine};
pub use state::{App, Config, SharedApp};

use crate::paths::Paths;
use crate::state::{Counts, EventHub, Inner, NodeRt, RunRt};
use crate::store::Store;

/// A running control plane.
pub struct Control {
    pub addr: SocketAddr,
    pub app: SharedApp,
    server: JoinHandle<()>,
    tasks: Vec<JoinHandle<()>>,
}

impl Control {
    /// `http://<listen address>`, with 127.0.0.1 for an unspecified address.
    pub fn url(&self) -> String {
        let ip = if self.addr.ip().is_unspecified() {
            std::net::IpAddr::from([127, 0, 0, 1])
        } else {
            self.addr.ip()
        };
        format!("http://{}", SocketAddr::new(ip, self.addr.port()))
    }

    pub fn admin_token(&self) -> &str {
        &self.app.admin_token
    }

    /// Stops accepting requests, lets open ones finish (up to 5 s) and stops
    /// the coordinator.
    pub async fn shutdown(self) {
        let _ = self.app.shutdown.send(true);
        for t in &self.tasks {
            t.abort();
        }
        let abort = self.server.abort_handle();
        if tokio::time::timeout(Duration::from_secs(5), self.server)
            .await
            .is_err()
        {
            abort.abort();
        }
    }

    /// Stops everything at once, as a crash would (committed data stays).
    pub fn kill(self) {
        let _ = self.app.shutdown.send(true);
        self.server.abort();
        for t in &self.tasks {
            t.abort();
        }
    }

    /// Resolves when the server stops.
    pub async fn wait(self) {
        let _ = self.server.await;
    }
}

fn load_or_create_secret(
    path: &std::path::Path,
    make: impl FnOnce() -> Vec<u8>,
) -> anyhow::Result<Vec<u8>> {
    match std::fs::read(path) {
        Ok(b) if !b.is_empty() => Ok(b),
        _ => {
            let b = make();
            util::write_private(path, &b).with_context(|| format!("writing {}", path.display()))?;
            Ok(b)
        }
    }
}

/// LAN IPv4 URLs of this machine at `port`.
pub fn lan_urls(port: u16) -> Vec<String> {
    let mut out: Vec<String> = if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .filter(|i| !i.is_loopback())
        .filter_map(|i| match i.ip() {
            std::net::IpAddr::V4(ip) if !ip.is_link_local() => Some(format!("http://{ip}:{port}")),
            _ => None,
        })
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Opens the data dir, restores nodes and runs, binds and serves.
pub async fn start(cfg: Config, engine: SharedEngine) -> anyhow::Result<Control> {
    std::fs::create_dir_all(&cfg.data_dir)
        .with_context(|| format!("creating {}", cfg.data_dir.display()))?;
    let paths = Paths::new(&cfg.data_dir);
    let admin_token = String::from_utf8(load_or_create_secret(&paths.admin_token(), || {
        util::new_token().into_bytes()
    })?)
    .context("admin.token is not text")?
    .trim()
    .to_string();
    let key_bytes =
        load_or_create_secret(&paths.secret_key(), || util::random_bytes::<32>().to_vec())?;
    let key: [u8; 32] = key_bytes
        .as_slice()
        .try_into()
        .context("secret.key must hold 32 bytes")?;
    let store = Store::open(&paths.db()).context("opening control.db")?;
    let reader = store::open_reader(&paths.db()).context("opening control.db for reading")?;
    let counts = Counts::default();
    counts
        .runs
        .store(store.count_runs()?, std::sync::atomic::Ordering::Relaxed);
    counts.datasets.store(
        store.count_datasets()?,
        std::sync::atomic::Ordering::Relaxed,
    );
    counts.architectures.store(
        store.count_architectures()?,
        std::sync::atomic::Ordering::Relaxed,
    );

    let now = util::now_ms();
    let mut nodes = std::collections::BTreeMap::new();
    let mut tokens = HashMap::new();
    for mut row in store.load_nodes()? {
        let cpu = row.node.calibration.as_ref().map(|c| c.cpu_gflops);
        row.node.engines = engines::normalized(std::mem::take(&mut row.node.engines), cpu);
        tokens.insert(row.token_hash.clone(), row.node.id.clone());
        nodes.insert(
            row.node.id.clone(),
            NodeRt {
                offline: now - row.node.last_seen > 3 * cfg.heartbeat_secs as i64 * 1000,
                node: row.node,
                token_hash: row.token_hash,
                revoked: row.revoked,
                draining: row.draining,
                commands: vec![],
                samples: VecDeque::new(),
            },
        );
    }
    let mut runs = std::collections::BTreeMap::new();
    for (run, extra) in store.load_active_runs()? {
        runs.insert(run.id.clone(), RunRt::new(run, extra));
    }

    let listener = tokio::net::TcpListener::bind(cfg.listen)
        .await
        .with_context(|| format!("binding {}", cfg.listen))?;
    let addr = listener.local_addr()?;
    let server_urls = if !cfg.advertise.is_empty() {
        cfg.advertise.clone()
    } else if addr.ip().is_loopback() {
        vec![format!("http://{addr}")]
    } else {
        let lan = lan_urls(addr.port());
        if lan.is_empty() {
            vec![format!("http://127.0.0.1:{}", addr.port())]
        } else {
            lan
        }
    };
    let (shutdown, _) = tokio::sync::watch::channel(false);
    let app = Arc::new(App {
        cfg,
        paths,
        engine,
        admin_token,
        key,
        inner: Mutex::new(Inner {
            store,
            nodes,
            tokens,
            runs,
        }),
        reader: Mutex::new(reader),
        counts,
        events: EventHub::new(),
        wake: tokio::sync::Notify::new(),
        started_at: now,
        server_urls,
        datasets: Mutex::new(HashMap::new()),
        shutdown,
    });
    coord::restore(&app);
    runs::backfill_params(&app);

    let router = api::router(app.clone());
    let mut stop = app.shutdown.subscribe();
    let server = tokio::spawn(async move {
        let graceful = async move {
            let _ = stop.wait_for(|s| *s).await;
        };
        if let Err(e) = axum::serve(listener, router)
            .with_graceful_shutdown(graceful)
            .await
        {
            tracing::error!("server: {e}");
        }
    });
    let tasks = vec![
        tokio::spawn(coord::run_loop(app.clone())),
        tokio::spawn(coord::flush_loop(app.clone())),
    ];
    tracing::info!(%addr, urls = ?app.server_urls, "control listening");
    Ok(Control {
        addr,
        app,
        server,
        tasks,
    })
}
