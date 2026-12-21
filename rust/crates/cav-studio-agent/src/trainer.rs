//! The only door from the agent to the training engine.
//!
//! The agent never executes code from the control: a work unit is data
//! (spec, recipe, ids) and the trainer below runs the engine's inner steps
//! on it. [`crate::toy::ToyTrainer`] implements the same trait for tests.

use std::time::Duration;

use cav_studio_proto::{StepPoint, WorkUnit};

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
}

/// The trainer the binary uses.
pub fn default_trainer() -> std::sync::Arc<dyn Trainer> {
    tracing::warn!("the training engine is not wired yet: using the toy trainer");
    std::sync::Arc::new(crate::toy::ToyTrainer::default())
}
