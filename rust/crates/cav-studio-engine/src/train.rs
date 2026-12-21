//! The inner steps of one member in one round (DiLoCo's inner loop).
//!
//! What an *example* is: SGNS, one (center, context) pair with its
//! negatives; contrastive, one pair of texts; classifier, one labeled text.
//! `examples = steps × batch`.
//!
//! The optimizer is AdamW (β = 0.9 / 0.999, ε = 1e-8, decoupled weight
//! decay applied to matrices only, not to biases nor LayerNorm). Its moments
//! and step count are the [`InnerState`] the agent keeps between rounds.

use std::collections::HashMap;
use std::time::Instant;

use candle_core::Tensor;
use cav_studio_proto::{ArchitectureSpec, DatasetKind, Recipe, Shard, StepPoint, Task};

use crate::analyze::{recipe_errors, sgns_params, temperature};
use crate::data::{DatasetContent, Record, text_of};
use crate::model::{CONTEXT, EMBEDDING, Weights, checked_plan};
use crate::net::{self, Net};
use crate::rnd::{self, Rng};
use crate::sgns::{Corpus, NegTable, Sampler};
use crate::tensors::{self, TensorMap};
use crate::vocab::Vocab;
use crate::{Error, Result, invalid};

/// The sampler seed of shard `shard` in round `round` of a run whose recipe
/// seed is `recipe_seed`: what the control puts in `WorkUnit.seed`. Rounds
/// and shards get independent streams.
pub fn work_seed(recipe_seed: u64, round: u32, shard: u32) -> u64 {
    rnd::derive(recipe_seed, "work", &[u64::from(round), u64::from(shard)])
}

/// One member's work for one round.
pub struct InnerJob<'a> {
    pub spec: &'a ArchitectureSpec,
    pub recipe: &'a Recipe,
    pub vocab: &'a Vocab,
    pub data: &'a DatasetContent,
    /// The training records `i` (in order, held-out ones skipped) with
    /// `i % count == index` are this member's.
    pub shard: Shard,
    pub steps: u32,
    pub batch: u32,
    pub lr: f64,
    pub seed: u64,
}

const STATE_KEY: &str = "cav-studio/adamw";

/// AdamW moments and step count. Opaque; persisted with
/// [`InnerState::to_bytes`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InnerState {
    step: u64,
    m: TensorMap,
    v: TensorMap,
}

impl InnerState {
    /// Optimizer steps taken so far.
    pub fn steps(&self) -> u64 {
        self.step
    }

    /// safetensors: `m.<tensor>`, `v.<tensor>`, and the step count as the
    /// metadata entry `cav-studio/adamw`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut all = TensorMap::new();
        for (n, t) in &self.m {
            all.insert(format!("m.{n}"), t.clone());
        }
        for (n, t) in &self.v {
            all.insert(format!("v.{n}"), t.clone());
        }
        // One metadata entry: safetensors writes a map in hash order, so
        // more than one would make the bytes vary from call to call.
        let meta = HashMap::from([(STATE_KEY.to_string(), self.step.to_string())]);
        tensors::to_safetensors(&all, Some(meta))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<InnerState> {
        let (all, meta) = tensors::from_safetensors(bytes)?;
        let step = meta
            .get(STATE_KEY)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| invalid("not an inner optimizer state"))?;
        let mut s = InnerState {
            step,
            ..InnerState::default()
        };
        for (name, t) in all {
            if let Some(n) = name.strip_prefix("m.") {
                s.m.insert(n.to_string(), t);
            } else if let Some(n) = name.strip_prefix("v.") {
                s.v.insert(n.to_string(), t);
            } else {
                return Err(invalid(format!(
                    "unexpected tensor {name} in an optimizer state"
                )));
            }
        }
        Ok(s)
    }

    /// The state if it fits these weights, else a fresh one (a fork or a
    /// changed architecture never reuses moments of other shapes).
    fn fitted(state: Option<InnerState>, w: &Weights) -> InnerState {
        let fits = |s: &InnerState| {
            [&s.m, &s.v].iter().all(|map| {
                map.len() == w.len()
                    && w.iter()
                        .all(|(n, shape, _)| map.get(n).is_some_and(|(s2, _)| s2 == shape))
            })
        };
        match state {
            Some(s) if fits(&s) => s,
            _ => {
                let zeros: TensorMap = w
                    .iter()
                    .map(|(n, s, d)| (n.to_string(), (s.to_vec(), vec![0.0; d.len()])))
                    .collect();
                InnerState {
                    step: 0,
                    m: zeros.clone(),
                    v: zeros,
                }
            }
        }
    }
}

/// The result of [`run_inner`].
pub struct InnerOutcome {
    pub weights: Weights,
    pub examples: u64,
    pub steps: u32,
    /// Mean loss of the last tenth of the steps (at least the last step).
    pub final_loss: f64,
    pub state: InnerState,
}

/// Runs the inner steps from `global`. `on_step` gets each step's point;
/// returning `false` aborts with [`Error::Aborted`]. A loss that becomes
/// NaN or infinite stops with [`Error::Invalid`].
pub fn run_inner(
    job: &InnerJob,
    global: &Weights,
    state: Option<InnerState>,
    on_step: &mut dyn FnMut(StepPoint) -> bool,
) -> Result<InnerOutcome> {
    let spec = job.spec;
    checked_plan(spec, job.vocab, global)?;
    let errors = recipe_errors(spec.task, job.recipe);
    if !errors.is_empty() {
        return Err(invalid(errors.join("; ")));
    }
    if !(job.lr.is_finite() && job.lr >= 0.0) {
        return Err(invalid("the inner learning rate must be ≥ 0"));
    }
    if job.batch == 0 {
        return Err(invalid("batch must be at least 1"));
    }
    if job.shard.count == 0 || job.shard.index >= job.shard.count {
        return Err(invalid(format!(
            "bad shard {}/{}",
            job.shard.index, job.shard.count
        )));
    }
    let mut state = InnerState::fitted(state, global);
    if job.steps == 0 {
        return Ok(InnerOutcome {
            weights: global.clone(),
            examples: 0,
            steps: 0,
            final_loss: 0.0,
            state,
        });
    }
    let shard: Vec<&Record> = job
        .data
        .records
        .iter()
        .filter(|r| !r.holdout)
        .enumerate()
        .filter(|(i, _)| *i as u32 % job.shard.count == job.shard.index)
        .map(|(_, r)| r)
        .collect();
    if shard.is_empty() {
        return Err(invalid(format!(
            "shard {}/{} has no training records",
            job.shard.index, job.shard.count
        )));
    }

    let vars = net::variables(global)?;
    let tensors: std::collections::BTreeMap<String, Tensor> = vars
        .iter()
        .map(|(n, v)| (n.clone(), v.as_tensor().clone()))
        .collect();
    let mut master: TensorMap = global.map().clone();
    let mut sample_rng = rnd::rng(job.seed, "inner/sample");
    let mut dropout_rng = rnd::rng(job.seed, "inner/dropout");
    let batch = job.batch as usize;
    let lookup = job.vocab.lookup();
    let mut task = TaskData::new(job, &shard, &lookup)?;
    let mut losses = Vec::with_capacity(job.steps as usize);
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);

    for step in 1..=job.steps {
        let t0 = Instant::now();
        let loss = task.loss(spec, &tensors, batch, &mut sample_rng, &mut dropout_rng)?;
        let value = net::scalar(&loss)?;
        if !value.is_finite() {
            return Err(invalid(format!(
                "the loss diverged (not finite) at step {step}; lower the learning rate"
            )));
        }
        let grads = loss.backward()?;
        state.step += 1;
        let t = state.step as i32;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        for (name, var) in &vars {
            let (shape, theta) = master.get_mut(name).expect("same names");
            let g: Vec<f32> = match grads.get(var.as_tensor()) {
                Some(g) => g.flatten_all()?.to_vec1()?,
                None => vec![0.0; theta.len()],
            };
            let m = &mut state.m.get_mut(name).expect("fitted state").1;
            let v = &mut state.v.get_mut(name).expect("fitted state").1;
            let decay = if shape.len() >= 2 {
                1.0 - job.lr * job.recipe.weight_decay
            } else {
                1.0
            };
            adamw(theta, &g, m, v, job.lr, decay, bc1, bc2, b1, b2, eps);
            var.set(&Tensor::from_slice(
                theta,
                shape.as_slice(),
                &net::device(),
            )?)?;
        }
        losses.push(value);
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        let point = StepPoint {
            step,
            loss: value,
            lr: job.lr,
            examples_per_sec: batch as f64 / secs,
            t: now_ms(),
        };
        if !on_step(point) {
            return Err(Error::Aborted);
        }
    }
    let tail = losses.len().div_ceil(10).max(1);
    let final_loss = losses[losses.len() - tail..].iter().sum::<f64>() / tail as f64;
    Ok(InnerOutcome {
        weights: Weights::from_map(master),
        examples: u64::from(job.steps) * u64::from(job.batch),
        steps: job.steps,
        final_loss,
        state,
    })
}

#[allow(clippy::too_many_arguments)]
fn adamw(
    theta: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f64,
    decay: f64,
    bc1: f64,
    bc2: f64,
    b1: f64,
    b2: f64,
    eps: f64,
) {
    let (b1, b2, eps) = (b1 as f32, b2 as f32, eps as f32);
    let (lr, decay) = (lr as f32, decay as f32);
    let (bc1, bc2) = (bc1 as f32, bc2 as f32);
    for i in 0..theta.len() {
        let gi = g[i];
        m[i] = b1 * m[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        theta[i] = theta[i] * decay - lr * mh / (vh.sqrt() + eps);
    }
}

pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Endless shuffled passes over `0..n`.
struct Epochs {
    order: Vec<usize>,
    pos: usize,
}

impl Epochs {
    fn new(n: usize, r: &mut Rng) -> Epochs {
        let mut order: Vec<usize> = (0..n).collect();
        rnd::shuffle(r, &mut order);
        Epochs { order, pos: 0 }
    }

    fn next(&mut self, r: &mut Rng) -> usize {
        if self.pos == self.order.len() {
            rnd::shuffle(r, &mut self.order);
            self.pos = 0;
        }
        self.pos += 1;
        self.order[self.pos - 1]
    }
}

/// The shard prepared for its task.
enum TaskData {
    Sgns {
        sampler: Box<Sampler>,
        negatives: usize,
        neg: NegTable,
    },
    Contrastive {
        a: Vec<Vec<u32>>,
        b: Vec<Vec<u32>>,
        epochs: Epochs,
        temperature: f64,
    },
    Classifier {
        x: Vec<Vec<u32>>,
        y: Vec<u32>,
        epochs: Epochs,
    },
}

impl TaskData {
    fn new(job: &InnerJob, shard: &[&Record], lookup: &HashMap<&str, u32>) -> Result<TaskData> {
        let vocab = job.vocab;
        let mut r = rnd::rng(job.seed, "inner/epochs");
        Ok(match job.spec.task {
            Task::EmbeddingSgns => {
                let p = sgns_params(job.recipe);
                let corpus = Corpus::new(
                    shard
                        .iter()
                        .map(|rec| vocab.encode(lookup, &text_of(&rec.value))),
                );
                TaskData::Sgns {
                    sampler: Box::new(Sampler::new(
                        corpus,
                        &vocab.counts,
                        p.window,
                        p.subsample_t,
                    )?),
                    negatives: p.negatives as usize,
                    neg: NegTable::new(&vocab.counts)?,
                }
            }
            Task::EmbeddingContrastive => {
                expect_kind(job.data.kind, DatasetKind::Pairs, "a sentence encoder")?;
                if job.batch < 2 {
                    return Err(invalid("in-batch InfoNCE needs a batch of at least 2"));
                }
                let field = |rec: &Record, k: &str| {
                    vocab.encode(
                        lookup,
                        rec.value.get(k).and_then(|v| v.as_str()).unwrap_or(""),
                    )
                };
                TaskData::Contrastive {
                    a: shard.iter().map(|rec| field(rec, "a")).collect(),
                    b: shard.iter().map(|rec| field(rec, "b")).collect(),
                    epochs: Epochs::new(shard.len(), &mut r),
                    temperature: temperature(job.recipe),
                }
            }
            Task::Classifier => {
                expect_kind(job.data.kind, DatasetKind::Labeled, "a classifier")?;
                let mut x = Vec::with_capacity(shard.len());
                let mut y = Vec::with_capacity(shard.len());
                for rec in shard {
                    let label = rec
                        .value
                        .get("label")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let idx = vocab.label_index(label).ok_or_else(|| {
                        invalid(format!("label {label:?} is not in the run's labels"))
                    })?;
                    x.push(vocab.encode(lookup, &text_of(&rec.value)));
                    y.push(idx as u32);
                }
                TaskData::Classifier {
                    epochs: Epochs::new(x.len(), &mut r),
                    x,
                    y,
                }
            }
            _ => {
                return Err(invalid(format!(
                    "{:?} is not supported by this engine yet",
                    job.spec.task
                )));
            }
        })
    }

    fn loss(
        &mut self,
        spec: &ArchitectureSpec,
        t: &std::collections::BTreeMap<String, Tensor>,
        batch: usize,
        r: &mut Rng,
        dropout: &mut Rng,
    ) -> Result<Tensor> {
        match self {
            TaskData::Sgns {
                sampler,
                negatives,
                neg,
            } => {
                let mut scratch = Vec::new();
                let mut centers = Vec::with_capacity(batch);
                let mut contexts = Vec::with_capacity(batch);
                for _ in 0..batch {
                    let (c, x) = sampler.pair(r, &mut scratch);
                    centers.push(c);
                    contexts.push(x);
                }
                let mut negs = Vec::with_capacity(batch * *negatives);
                neg.fill(r, &contexts, *negatives, &mut negs);
                let sum = net::sgns_loss_sum(
                    &t[EMBEDDING],
                    &t[CONTEXT],
                    &centers,
                    &contexts,
                    &negs,
                    *negatives,
                )?;
                Ok(sum.affine(1.0 / batch as f64, 0.0)?)
            }
            TaskData::Contrastive {
                a,
                b,
                epochs,
                temperature,
            } => {
                let idx: Vec<usize> = (0..batch).map(|_| epochs.next(r)).collect();
                let model = Net::new(spec, t)?;
                let ba: Vec<&[u32]> = idx.iter().map(|&i| a[i].as_slice()).collect();
                let bb: Vec<&[u32]> = idx.iter().map(|&i| b[i].as_slice()).collect();
                let za = model.encode(&net::token_batch(&ba)?, Some(dropout))?;
                let zb = model.encode(&net::token_batch(&bb)?, Some(dropout))?;
                net::info_nce(&za, &zb, *temperature)
            }
            TaskData::Classifier { x, y, epochs } => {
                let idx: Vec<usize> = (0..batch).map(|_| epochs.next(r)).collect();
                let model = Net::new(spec, t)?;
                let bx: Vec<&[u32]> = idx.iter().map(|&i| x[i].as_slice()).collect();
                let by: Vec<u32> = idx.iter().map(|&i| y[i]).collect();
                let logits = model.encode(&net::token_batch(&bx)?, Some(dropout))?;
                net::cross_entropy(&logits, &by)
            }
        }
    }
}

fn expect_kind(have: DatasetKind, want: DatasetKind, what: &str) -> Result<()> {
    if have == want {
        Ok(())
    } else {
        Err(invalid(
            format!("{what} trains on {want:?} data, not {have:?}").to_lowercase(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inner_state_round_trips() {
        let mut w = Weights::new();
        w.insert("a", vec![2], vec![1.0, 2.0]).unwrap();
        let mut s = InnerState::fitted(None, &w);
        s.step = 7;
        s.m.get_mut("a").unwrap().1[1] = 0.5;
        let back = InnerState::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.steps(), 7);
        assert!(InnerState::from_bytes(&w.to_safetensors()).is_err());
        // A state of other shapes is replaced by a fresh one.
        let mut w2 = Weights::new();
        w2.insert("a", vec![3], vec![0.0; 3]).unwrap();
        assert_eq!(InnerState::fitted(Some(s), &w2).steps(), 0);
    }

    #[test]
    fn work_seeds_differ_by_round_and_shard() {
        let a = work_seed(42, 1, 0);
        assert_eq!(a, work_seed(42, 1, 0));
        assert_ne!(a, work_seed(42, 2, 0));
        assert_ne!(a, work_seed(42, 1, 1));
        assert_ne!(a, work_seed(43, 1, 0));
    }

    #[test]
    fn adamw_first_step_moves_by_lr() {
        let mut theta = [1.0f32, -1.0];
        let (mut m, mut v) = ([0.0f32; 2], [0.0f32; 2]);
        adamw(
            &mut theta,
            &[0.3, -2.0],
            &mut m,
            &mut v,
            0.1,
            1.0,
            0.1,
            0.001,
            0.9,
            0.999,
            1e-8,
        );
        assert!((theta[0] - 0.9).abs() < 1e-5, "{theta:?}");
        assert!((theta[1] + 0.9).abs() < 1e-5, "{theta:?}");
    }
}
