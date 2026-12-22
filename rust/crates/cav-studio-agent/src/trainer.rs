//! The only door from the agent to the training engine.
//!
//! The agent never executes code from the control: a work unit is data
//! (spec, recipe, ids) and the trainer below runs the engine's inner steps
//! on it. [`crate::toy::ToyTrainer`] implements the same trait for tests.

use std::sync::atomic::AtomicBool;
use std::time::Duration;

use cav_studio_proto::{Device, DeviceKind, EngineInfo, EngineKind, StepPoint, WorkUnit};

/// Inputs of one work unit, as bytes in their wire formats.
pub struct InnerInput<'a> {
    pub unit: &'a WorkUnit,
    /// Dataset version, agent JSONL (`{"r": record, "h": holdout}` per line).
    pub dataset: &'a [u8],
    /// The run's vocabulary (engine JSON).
    pub vocab: &'a [u8],
    /// Global weights before the round (safetensors).
    pub global: &'a [u8],
    /// This node's inner optimizer state for the run, from its previous round.
    pub state: Option<&'a [u8]>,
    /// Set when the unit must stop (lease lost, aborted, agent stopping). A
    /// trainer that runs a process watches it between steps too.
    pub abort: Option<&'a AtomicBool>,
}

#[derive(Debug, Clone)]
pub struct InnerResult {
    pub weights: Vec<u8>,
    pub examples: u64,
    pub steps: u32,
    pub final_loss: f64,
    /// Inner optimizer state to keep for the next round, if the engine has one.
    pub state: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TrainError {
    /// `on_step` returned `false`.
    Aborted,
    Failed(String),
}

impl std::fmt::Display for TrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrainError::Aborted => f.write_str("aborted"),
            TrainError::Failed(m) => f.write_str(m),
        }
    }
}

pub trait Trainer: Send + Sync + 'static {
    /// Sustained f32 matrix-multiply throughput, measured for about `budget`.
    fn cpu_gflops(&self, budget: Duration) -> f64;
    /// Runs the unit's inner steps. `on_step` gets every step's point;
    /// returning `false` aborts with [`TrainError::Aborted`].
    fn run_inner(
        &self,
        input: InnerInput<'_>,
        on_step: &mut dyn FnMut(StepPoint) -> bool,
    ) -> Result<InnerResult, TrainError>;
    /// The engines this trainer can run, measured now (it may take seconds:
    /// call it off the async runtime). `cpu_gflops` is the native engine's
    /// calibration. Default: the native engine alone.
    fn engines(&self, cpu_gflops: f64) -> Vec<EngineInfo> {
        vec![native_engine(cpu_gflops, None, None)]
    }
    /// The device id a unit trains on (`WorkResultMeta.device`).
    fn device_for(&self, unit: &WorkUnit) -> String {
        let _ = unit;
        "cpu".to_string()
    }
}

/// The native engine as the agent reports it: candle on the CPU.
pub fn native_engine(
    cpu_gflops: f64,
    cpu_name: Option<String>,
    mem_bytes: Option<u64>,
) -> EngineInfo {
    EngineInfo {
        kind: EngineKind::Native,
        version: NATIVE_VERSION.to_string(),
        devices: vec![Device {
            kind: DeviceKind::Cpu,
            id: "cpu".into(),
            name: cpu_name.unwrap_or_else(|| "CPU".into()),
            mem_bytes,
            tflops: (cpu_gflops > 0.0).then_some(cpu_gflops / 1000.0),
        }],
    }
}

/// `EngineInfo.version` of the native engine.
pub const NATIVE_VERSION: &str =
    concat!("candle 0.11, cav-studio-engine ", env!("CARGO_PKG_VERSION"));

/// Best accelerator throughput among the engines' non-CPU devices.
pub fn accelerator_tflops(engines: &[EngineInfo]) -> Option<f64> {
    engines
        .iter()
        .flat_map(|e| &e.devices)
        .filter(|d| d.kind != DeviceKind::Cpu)
        .filter_map(|d| d.tflops)
        .fold(None, |best: Option<f64>, t| {
            Some(best.map_or(t, |b| b.max(t)))
        })
}

/// The native trainer alone (tests, and machines without PyTorch).
pub fn default_trainer() -> std::sync::Arc<dyn Trainer> {
    std::sync::Arc::new(crate::trainer_real::RealTrainer::default())
}

/// The trainer the binary uses: native, plus PyTorch through its worker
/// when a Python with PyTorch is found (see [`crate::torch`]).
pub fn trainer_for(data_dir: &std::path::Path) -> std::sync::Arc<dyn Trainer> {
    std::sync::Arc::new(crate::torch::EngineTrainer::new(
        std::sync::Arc::new(crate::trainer_real::RealTrainer::default()),
        crate::torch::TorchTrainer::new(data_dir),
    ))
}
