//! [`Trainer`] on `cav-studio-engine`: the adapter the agent uses.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use cav_studio_engine as eng;
use cav_studio_engine::Tokenizer;
use cav_studio_engine::data::DatasetContent;
use cav_studio_engine::model::Weights;
use cav_studio_engine::train::{InnerJob, InnerState};
use cav_studio_proto::{DatasetKind, StepPoint, Task};

use crate::trainer::{InnerInput, InnerResult, TrainError, Trainer};

/// Keeps the last parsed dataset and vocabulary: consecutive rounds of a
/// run reuse them.
#[derive(Default)]
pub struct RealTrainer {
    inputs: Inputs,
}

/// The last parsed dataset and tokenizer, by dataset version and vocabulary
/// id (both engines read them: native trains on them, PyTorch gets a shard).
#[derive(Default)]
pub struct Inputs {
    data: Mutex<Option<(String, Arc<DatasetContent>)>>,
    vocab: Mutex<Option<(String, Arc<Tokenizer>)>>,
}

impl Inputs {
    /// The unit's dataset and tokenizer, parsed once per version.
    pub fn load(
        &self,
        input: &InnerInput<'_>,
    ) -> Result<(Arc<DatasetContent>, Arc<Tokenizer>), TrainError> {
        let unit = input.unit;
        // A language model trains on text or on prompt/answer pairs.
        let kind = match unit.architecture.task {
            Task::CausalLm => eng::data::sniff_kind(input.dataset),
            task => kind_for(task),
        };
        let data = last(&self.data, &unit.dataset_version, || {
            eng::data::from_jsonl(kind, input.dataset).map_err(failed)
        })?;
        let vocab = last(&self.vocab, &unit.vocab_id, || {
            Tokenizer::from_json(input.vocab).map_err(failed)
        })?;
        Ok((data, vocab))
    }
}

/// The dataset kind a task trains on (the control enforces it per run).
pub fn kind_for(task: Task) -> DatasetKind {
    match task {
        Task::EmbeddingSgns => DatasetKind::Text,
        Task::EmbeddingContrastive => DatasetKind::Pairs,
        Task::Classifier => DatasetKind::Labeled,
        _ => DatasetKind::Text,
    }
}

pub(crate) fn failed(e: eng::Error) -> TrainError {
    match e {
        eng::Error::Aborted => TrainError::Aborted,
        e => TrainError::Failed(e.to_string()),
    }
}

fn last<T>(
    slot: &Mutex<Option<(String, Arc<T>)>>,
    id: &str,
    make: impl FnOnce() -> Result<T, TrainError>,
) -> Result<Arc<T>, TrainError> {
    if let Some((k, v)) = slot.lock().unwrap_or_else(|p| p.into_inner()).as_ref()
        && k == id
    {
        return Ok(v.clone());
    }
    let v = Arc::new(make()?);
    *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some((id.to_string(), v.clone()));
    Ok(v)
}

impl Trainer for RealTrainer {
    fn cpu_gflops(&self, budget: Duration) -> f64 {
        eng::calib::cpu_gflops(budget)
    }

    fn run_inner(
        &self,
        input: InnerInput<'_>,
        on_step: &mut dyn FnMut(StepPoint) -> bool,
    ) -> Result<InnerResult, TrainError> {
        let unit = input.unit;
        let (data, vocab) = self.inputs.load(&input)?;
        let global = Weights::from_safetensors(input.global).map_err(failed)?;
        // A state that does not parse is dropped: the engine starts fresh.
        let state = input.state.and_then(|b| InnerState::from_bytes(b).ok());
        let job = InnerJob {
            spec: &unit.architecture,
            recipe: &unit.recipe,
            vocab: &vocab,
            data: &data,
            shard: unit.shard.clone(),
            steps: unit.steps,
            batch: unit.batch,
            lr: unit.lr,
            seed: unit.seed,
        };
        let out = eng::train::run_inner(&job, &global, state, on_step).map_err(failed)?;
        Ok(InnerResult {
            weights: out.weights.to_safetensors(),
            examples: out.examples,
            steps: out.steps,
            final_loss: out.final_loss,
            state: Some(out.state.to_bytes()),
        })
    }
}
