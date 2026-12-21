//! Toy trainer for tests: the quadratic model of `cav_studio_control::toy`.
//!
//! Weights are `TOY_DIM` little-endian `f32`, the loss is
//! `½‖w − target‖²` with `target[k] = (k + 1) / TOY_DIM`, and an inner step
//! is plain gradient descent. The optimizer "state" is a step counter, so
//! tests can check that it is kept between rounds.

use std::time::{Duration, Instant};

use cav_studio_proto::StepPoint;

use crate::trainer::{InnerInput, InnerResult, TrainError, Trainer};

pub const TOY_DIM: usize = 16;

fn target(k: usize) -> f32 {
    (k as f32 + 1.0) / TOY_DIM as f32
}

fn loss(w: &[f32]) -> f64 {
    w.iter()
        .enumerate()
        .map(|(k, x)| 0.5 * ((*x - target(k)) as f64).powi(2))
        .sum()
}

#[derive(Debug, Clone, Default)]
pub struct ToyTrainer {
    /// Sleep after each step, to make rounds last.
    pub step_delay: Duration,
    /// Every unit fails with this message.
    pub fail: Option<String>,
}

pub fn now_ms() -> i64 {
    crate::util::now_ms()
}

impl Trainer for ToyTrainer {
    fn cpu_gflops(&self, _budget: Duration) -> f64 {
        1.0
    }

    fn run_inner(
        &self,
        input: InnerInput<'_>,
        on_step: &mut dyn FnMut(StepPoint) -> bool,
    ) -> Result<InnerResult, TrainError> {
        if let Some(m) = &self.fail {
            return Err(TrainError::Failed(m.clone()));
        }
        if input.global.len() != TOY_DIM * 4 {
            return Err(TrainError::Failed(format!(
                "bad toy weights: {} bytes",
                input.global.len()
            )));
        }
        let mut w: Vec<f32> = input
            .global
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let unit = input.unit;
        let lr = unit.lr.min(0.9) as f32;
        // Each shard pulls slightly to its own side, so results differ.
        let bias = 0.01 * (unit.shard.index as f32 - (unit.shard.count as f32 - 1.0) / 2.0);
        let start = Instant::now();
        let mut last = 0.0;
        for step in 1..=unit.steps {
            for (k, x) in w.iter_mut().enumerate() {
                *x -= lr * (*x - target(k) - bias);
            }
            last = loss(&w);
            let secs = start.elapsed().as_secs_f64().max(1e-6);
            let point = StepPoint {
                step,
                loss: last,
                lr: unit.lr,
                examples_per_sec: (step as u64 * unit.batch as u64) as f64 / secs,
                t: now_ms(),
            };
            if !on_step(point) {
                return Err(TrainError::Aborted);
            }
            if !self.step_delay.is_zero() {
                std::thread::sleep(self.step_delay);
            }
        }
        let prev = input
            .state
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0);
        Ok(InnerResult {
            weights: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
            examples: unit.steps as u64 * unit.batch as u64,
            steps: unit.steps,
            final_loss: last,
            state: Some((prev + unit.steps as u64).to_le_bytes().to_vec()),
        })
    }
}
