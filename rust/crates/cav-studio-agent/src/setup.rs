//! `cav-studio-agent setup-torch`: a Python virtual environment with PyTorch
//! at `<data-dir>/torch-venv`, which the agent then uses for the PyTorch
//! engine. With `uv` on the `PATH` it makes the venv with `uv` (which also
//! fetches Python 3.12 when the machine lacks it), else with
//! `python3 -m venv` and `pip`.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, bail};
use cav_studio_proto::EngineInfo;

use crate::torch::{TorchTrainer, VENV_DIR, install_worker, venv_python};

/// Which PyTorch build to install.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    /// NVIDIA GPUs on Linux or Windows (`--cuda`).
    Cuda,
    /// AMD GPUs on Linux (`--rocm`).
    Rocm,
    /// CPU only (`--cpu`): the smallest download.
    Cpu,
    /// PyPI's default build: Apple MPS on macOS.
    Default,
}

/// PyTorch's wheel indexes (newest builds as of torch 2.16; `--index-url`
/// picks another, e.g. `…/whl/cu126` for an older NVIDIA driver).
pub const CPU_INDEX: &str = "https://download.pytorch.org/whl/cpu";
pub const CUDA_INDEX: &str = "https://download.pytorch.org/whl/cu132";
pub const ROCM_INDEX: &str = "https://download.pytorch.org/whl/rocm7.2";

impl Flavor {
    pub fn index_url(self) -> Option<&'static str> {
        match self {
            Flavor::Cuda => Some(CUDA_INDEX),
            Flavor::Rocm => Some(ROCM_INDEX),
            Flavor::Cpu => Some(CPU_INDEX),
            Flavor::Default => None,
        }
    }

    /// What this machine needs when nothing was asked: MPS on macOS, CUDA
    /// with an NVIDIA driver, ROCm with `/opt/rocm`, else CPU.
    pub fn detect() -> Flavor {
        if cfg!(target_os = "macos") {
            Flavor::Default
        } else if which("nvidia-smi").is_some() {
            Flavor::Cuda
        } else if cfg!(target_os = "linux") && Path::new("/opt/rocm").exists() {
            Flavor::Rocm
        } else {
            Flavor::Cpu
        }
    }
}

pub struct SetupOptions {
    pub flavor: Flavor,
    /// Overrides the flavor's wheel index.
    pub index_url: Option<String>,
    /// The Python `uv` makes the venv with (default 3.12).
    pub python: String,
}

/// A program on the `PATH`.
pub fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).find_map(|dir| {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
        let exe = dir.join(format!("{name}.exe"));
        (cfg!(windows) && exe.is_file()).then_some(exe)
    })
}

fn run(program: impl AsRef<OsStr>, args: &[&OsStr]) -> anyhow::Result<()> {
    let program = program.as_ref();
    println!(
        "$ {} {}",
        program.to_string_lossy(),
        args.iter()
            .map(|a| a.to_string_lossy())
            .collect::<Vec<_>>()
            .join(" ")
    );
    let status = Command::new(program)
        .args(args)
        .status()
        .with_context(|| format!("cannot run {}", program.to_string_lossy()))?;
    if !status.success() {
        bail!("{} failed ({status})", program.to_string_lossy());
    }
    Ok(())
}

/// Makes (or updates) `<data-dir>/torch-venv` with PyTorch, writes the
/// worker and probes it.
pub fn setup_torch(data_dir: &Path, opts: &SetupOptions) -> anyhow::Result<EngineInfo> {
    std::fs::create_dir_all(data_dir)
        .with_context(|| format!("creating {}", data_dir.display()))?;
    let venv = data_dir.join(VENV_DIR);
    let python = venv_python(&venv);
    let uv = which("uv");
    let os = |s: &str| OsStr::new(s).to_os_string();
    if !python.exists() {
        match &uv {
            Some(uv) => run(
                uv,
                &[
                    &os("venv"),
                    &os("--python"),
                    &os(&opts.python),
                    venv.as_os_str(),
                ],
            )?,
            None => {
                let sys = if cfg!(windows) { "python" } else { "python3" };
                run(sys, &[&os("-m"), &os("venv"), venv.as_os_str()])?;
                run(
                    &python,
                    &[
                        &os("-m"),
                        &os("pip"),
                        &os("install"),
                        &os("--upgrade"),
                        &os("pip"),
                    ],
                )?;
            }
        }
    }
    let index = opts
        .index_url
        .clone()
        .or_else(|| opts.flavor.index_url().map(String::from));
    let install = |packages: &[&str], index: Option<&str>| -> anyhow::Result<()> {
        let mut args: Vec<std::ffi::OsString> = Vec::new();
        let program: PathBuf = match &uv {
            Some(uv) => {
                args.extend([
                    os("pip"),
                    os("install"),
                    os("--python"),
                    python.clone().into(),
                ]);
                uv.clone()
            }
            None => {
                args.extend([os("-m"), os("pip"), os("install"), os("--upgrade")]);
                python.clone()
            }
        };
        if let Some(i) = index {
            args.extend([os("--index-url"), os(i)]);
        }
        args.extend(packages.iter().map(|p| os(p)));
        let refs: Vec<&OsStr> = args.iter().map(|a| a.as_os_str()).collect();
        run(&program, &refs)
    };
    install(&["torch"], index.as_deref())?;
    install(&["numpy", "safetensors"], None)?;
    let worker = install_worker(data_dir).context("writing the PyTorch worker")?;
    println!("worker written to {}", worker.display());
    TorchTrainer::with_python(data_dir, python)
        .probe()
        .map_err(|e| anyhow::anyhow!("PyTorch was installed but its probe failed: {e}"))
}
