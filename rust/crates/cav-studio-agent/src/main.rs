//! `cav-studio-agent`: join a CavStudio control and train its work units.

use std::path::PathBuf;

use anyhow::Context;
use cav_studio_agent::setup::{Flavor, SetupOptions};
use cav_studio_agent::{Agent, Exit, JoinOptions, trainer_for};
use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(name = "cav-studio-agent", version, about = "CavStudio node agent")]
struct Args {
    /// State directory (credentials, caches, optimizer states).
    #[arg(long, env = "CAV_STUDIO_DATA_DIR", global = true)]
    data_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Join a control with an enrollment code.
    Join {
        #[arg(long, env = "CAV_STUDIO_SERVER")]
        server: String,
        #[arg(long, env = "CAV_STUDIO_CODE")]
        code: String,
        #[arg(long, env = "CAV_STUDIO_NAME")]
        name: Option<String>,
        /// Comma-separated labels.
        #[arg(long, env = "CAV_STUDIO_LABELS", value_delimiter = ',')]
        labels: Vec<String>,
    },
    /// Heartbeat, claim and train until stopped.
    Run,
    /// Show the credentials and whether the control answers.
    Status,
    /// Leave the control and delete the credentials and caches.
    Leave,
    /// Install PyTorch for this agent in <data-dir>/torch-venv (the PyTorch
    /// engine: CUDA, ROCm, Apple MPS or CPU), then probe it and tell the
    /// control. Without a flag: MPS on macOS, CUDA with an NVIDIA driver,
    /// ROCm with /opt/rocm, else CPU.
    SetupTorch {
        /// NVIDIA GPUs (CUDA wheels).
        #[arg(long, group = "flavor")]
        cuda: bool,
        /// AMD GPUs (ROCm wheels, Linux).
        #[arg(long, group = "flavor")]
        rocm: bool,
        /// CPU-only wheels (smallest).
        #[arg(long, group = "flavor")]
        cpu: bool,
        /// Another PyTorch wheel index, e.g. https://download.pytorch.org/whl/cu126.
        #[arg(long)]
        index_url: Option<String>,
        /// Python version for a new venv (with uv).
        #[arg(long, default_value = "3.12")]
        python: String,
    },
    /// Measure and print the engines this agent can train with.
    Engines,
}

fn default_data_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("cav-studio")
        .join("agent")
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

async fn run(data_dir: &std::path::Path) -> anyhow::Result<()> {
    let agent = Agent::from_data_dir(data_dir, trainer_for(data_dir))?;
    match agent.run(shutdown_signal()).await? {
        Exit::Shutdown => Ok(()),
        Exit::Revoked => anyhow::bail!("this node was revoked; its credentials were deleted"),
        Exit::Unknown => {
            anyhow::bail!("the control does not know this node; join again with a new code")
        }
    }
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    let data_dir = args.data_dir.unwrap_or_else(default_data_dir);
    match args.command {
        Some(Command::Join {
            server,
            code,
            name,
            labels,
        }) => {
            let c = cav_studio_agent::join(
                &data_dir,
                JoinOptions {
                    server,
                    code,
                    name,
                    labels,
                },
                trainer_for(&data_dir),
            )
            .await?;
            println!("joined {} as node {} ({})", c.server, c.node_id, c.name);
            println!("start training with: cav-studio-agent run");
            Ok(())
        }
        Some(Command::SetupTorch {
            cuda,
            rocm,
            cpu,
            index_url,
            python,
        }) => {
            let flavor = if cuda {
                Flavor::Cuda
            } else if rocm {
                Flavor::Rocm
            } else if cpu {
                Flavor::Cpu
            } else {
                Flavor::detect()
            };
            let opts = SetupOptions {
                flavor,
                index_url,
                python,
            };
            let dir = data_dir.clone();
            let info = tokio::task::spawn_blocking(move || {
                cav_studio_agent::setup::setup_torch(&dir, &opts)
            })
            .await??;
            println!("PyTorch engine ready: {}", info.version);
            for d in &info.devices {
                println!(
                    "  {:<8} {:<28} {}",
                    d.id,
                    d.name,
                    d.tflops
                        .map(|t| format!("{t:.2} TFLOPS"))
                        .unwrap_or_default()
                );
            }
            cav_studio_agent::agent::report_engines_now(&data_dir, trainer_for(&data_dir)).await;
            Ok(())
        }
        Some(Command::Engines) => {
            let (_, engines) = cav_studio_agent::agent::measure(&trainer_for(&data_dir)).await?;
            println!("{}", serde_json::to_string_pretty(&engines)?);
            Ok(())
        }
        Some(Command::Run) => run(&data_dir).await,
        Some(Command::Status) => {
            println!("{}", cav_studio_agent::status(&data_dir).await?);
            Ok(())
        }
        Some(Command::Leave) => {
            println!("{}", cav_studio_agent::leave(&data_dir).await?);
            Ok(())
        }
        None => {
            // The Docker image's case: join with the environment once, then run.
            let joined = cav_studio_agent::creds::load(&data_dir)?.is_some();
            if !joined {
                let server = env("CAV_STUDIO_SERVER")
                    .context("not joined: set CAV_STUDIO_SERVER and CAV_STUDIO_CODE, or run `cav-studio-agent join`")?;
                let code = env("CAV_STUDIO_CODE").context("not joined: set CAV_STUDIO_CODE")?;
                let labels = env("CAV_STUDIO_LABELS")
                    .map(|l| {
                        l.split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
                let opts = JoinOptions {
                    server,
                    code,
                    name: env("CAV_STUDIO_NAME"),
                    labels,
                };
                let c = join_with_retry(&data_dir, opts).await?;
                println!("joined {} as node {} ({})", c.server, c.node_id, c.name);
            }
            run(&data_dir).await
        }
    }
}

/// Joining from the environment waits for the control to come up.
async fn join_with_retry(
    data_dir: &std::path::Path,
    opts: JoinOptions,
) -> anyhow::Result<cav_studio_agent::creds::Credentials> {
    let mut backoff = cav_studio_agent::client::Backoff::new(std::time::Duration::from_secs(15));
    for attempt in 1.. {
        let o = JoinOptions {
            server: opts.server.clone(),
            code: opts.code.clone(),
            name: opts.name.clone(),
            labels: opts.labels.clone(),
        };
        match cav_studio_agent::join(data_dir, o, trainer_for(data_dir)).await {
            Ok(c) => return Ok(c),
            Err(e) if e.to_string().starts_with("cannot reach") && attempt < 40 => {
                tracing::warn!("{e}; retrying");
                tokio::time::sleep(backoff.step()).await;
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}
