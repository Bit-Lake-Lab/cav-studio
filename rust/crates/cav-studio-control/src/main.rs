//! `cav-studio-control`: the CavStudio control plane. See docs/API.md.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use cav_studio_control::{Config, start};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "cav-studio-control",
    version,
    about = "CavStudio control plane"
)]
struct Args {
    /// Data directory (store, blobs, admin token).
    #[arg(long, env = "CAV_STUDIO_CONTROL_DATA_DIR")]
    data_dir: Option<PathBuf>,
    /// Address to listen on.
    #[arg(long, default_value = "0.0.0.0:7700")]
    listen: SocketAddr,
    /// URL agents use to reach this control (repeatable). Default: LAN IPv4 addresses.
    #[arg(long)]
    advertise: Vec<String>,
    /// Agents' heartbeat period.
    #[arg(long, default_value_t = 5, hide = true)]
    heartbeat_secs: u32,
    /// Work unit lease.
    #[arg(long, default_value_t = 30, hide = true)]
    lease_secs: u32,
    /// Largest total size of the files a `path` dataset source may read.
    #[arg(long, env = "CAV_STUDIO_MAX_PATH_BYTES", default_value_t = cav_studio_control::state::DEFAULT_MAX_PATH_BYTES)]
    max_path_bytes: u64,
}

fn default_data_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("CavStudio")
        .join("control")
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,tower_http=warn".into()),
        )
        .init();
    let args = Args::parse();
    let mut cfg = Config::new(args.data_dir.unwrap_or_else(default_data_dir), args.listen);
    cfg.advertise = args.advertise;
    cfg.heartbeat_secs = args.heartbeat_secs.max(1);
    cfg.lease_secs = args.lease_secs.max(2);
    cfg.max_path_bytes = args.max_path_bytes;
    let control = start(
        cfg.clone(),
        Arc::new(cav_studio_control::engine::default_engine()),
    )
    .await?;
    println!(
        "cav-studio-control {} listening on {}",
        env!("CARGO_PKG_VERSION"),
        control.addr
    );
    println!("admin token: {}", control.app.paths.admin_token().display());
    for url in &control.app.server_urls {
        println!("agents: {url}");
    }
    let app = control.app.clone();
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("shutting down");
            let _ = app.shutdown.send(true);
        }
    }
    control.shutdown().await;
    Ok(())
}
