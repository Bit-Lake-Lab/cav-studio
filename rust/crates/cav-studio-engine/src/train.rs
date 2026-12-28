//! The inner steps of one member in one round (DiLoCo's inner loop).
//!
//! What an *example* is: SGNS, one (center, context) pair with its
//! negatives; contrastive, one pair of texts; classifier, one labeled text;
//! language model, one window of `seq_len` predicted tokens (one prompt and
//! answer for pairs). `examples = steps × batch`.
//!
//! The optimizer is AdamW (β = 0.9 / 0.999, ε = 1e-8, decoupled weight
//! decay applied to matrices only, not to biases nor norms) after clipping
//! the global gradient norm at `recipe.grad_clip` (0 = off), as PyTorch's
//! `clip_grad_norm_`. Its moments and step count are the [`InnerState`] the
//! agent keeps between rounds.

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use candle_core::Tensor;
use cav_studio_proto::{ArchitectureSpec, DatasetKind, Recipe, Shard, StepPoint, Task};

use crate::analyze::{recipe_errors, sgns_params, temperature};
use crate::data::{DatasetContent, Record, text_of};
use crate::model::{CONTEXT, EMBEDDING, Weights, checked_plan};
use crate::net::{self, Fwd, Net};
use crate::rnd::{self, Rng};
use crate::sgns::{Corpus, NegTable, Sampler};
use crate::tensors::{self, TensorMap};
use crate::tokenizer::Tokenizer;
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
    /// The run's tokenizer.
    pub vocab: &'a Tokenizer,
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
    /// Language models: tokens trained on (`examples × seq_len`).
    pub tokens: Option<u64>,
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
    let shard = check_job(job, global)?;
    if !(job.lr.is_finite() && job.lr >= 0.0) {
        return Err(invalid("the inner learning rate must be ≥ 0"));
    }
    let mut state = InnerState::fitted(state, global);
    if job.steps == 0 {
        return Ok(InnerOutcome {
            weights: global.clone(),
            examples: 0,
            steps: 0,
            final_loss: 0.0,
            state,
            tokens: lm_tokens(job, 0),
        });
    }

    let vars = net::variables(global)?;
    let tensors: BTreeMap<String, Tensor> = vars
        .iter()
        .map(|(n, v)| (n.clone(), v.as_tensor().clone()))
        .collect();
    let mut master: TensorMap = global.map().clone();
    let mut sample_rng = rnd::rng(job.seed, "inner/sample");
    let mut dropout_rng = rnd::rng(job.seed, "inner/dropout");
    let batch = job.batch as usize;
    let mut task = TaskData::new(job, &shard)?;
    let mut losses = Vec::with_capacity(job.steps as usize);
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let clip = job.recipe.grad_clip;

    for step in 1..=job.steps {
        let t0 = Instant::now();
        let (objective, loss) =
            task.loss(spec, &tensors, batch, &mut sample_rng, &mut dropout_rng)?;
        let value = net::scalar(&loss)?;
        if !value.is_finite() {
            return Err(invalid(format!(
                "the loss diverged (not finite) at step {step}; lower the learning rate"
            )));
        }
        let grads = objective.backward()?;
        let mut gs = Vec::with_capacity(vars.len());
        for (name, var) in &vars {
            gs.push(match grads.get(var.as_tensor()) {
                Some(g) => g.flatten_all()?.to_vec1::<f32>()?,
                None => vec![0.0; master[name].1.len()],
            });
        }
        if clip > 0.0 {
            let norm = gs
                .iter()
                .flatten()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt();
            let scale = clip / (norm + 1e-6);
            if scale < 1.0 {
                let scale = scale as f32;
                gs.iter_mut().flatten().for_each(|x| *x *= scale);
            }
        }
        state.step += 1;
        let t = state.step as i32;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        for ((name, var), g) in vars.iter().zip(&gs) {
            let (shape, theta) = master.get_mut(name).expect("same names");
            let m = &mut state.m.get_mut(name).expect("fitted state").1;
            let v = &mut state.v.get_mut(name).expect("fitted state").1;
            let decay = if shape.len() >= 2 {
                1.0 - job.lr * job.recipe.weight_decay
            } else {
                1.0
            };
            adamw(theta, g, m, v, job.lr, decay, bc1, bc2, b1, b2, eps);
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
        tokens: lm_tokens(job, job.steps),
    })
}

fn lm_tokens(job: &InnerJob, steps: u32) -> Option<u64> {
    crate::analyze::seq_len(job.recipe)
        .filter(|_| job.spec.task == Task::CausalLm)
        .map(|s| u64::from(steps) * u64::from(job.batch) * s as u64)
}

/// Checks the job and returns the member's training records.
fn check_job<'a>(job: &'a InnerJob, weights: &Weights) -> Result<Vec<&'a Record>> {
    let spec = job.spec;
    checked_plan(spec, job.vocab, weights)?;
    let errors = recipe_errors(spec.task, job.recipe);
    if !errors.is_empty() {
        return Err(invalid(errors.join("; ")));
    }
    if spec.task == Task::CausalLm {
        let s = crate::analyze::seq_len(job.recipe).expect("checked by recipe_errors");
        if let Some(m) = net::max_positions(spec)
            && s > m
        {
            return Err(invalid(format!(
                "lm.seq_len {s} is longer than the {m} positions the model takes"
            )));
        }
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
    let shard = shard_records(job.data, &job.shard);
    if shard.is_empty() {
        return Err(invalid(format!(
            "shard {}/{} has no training records",
            job.shard.index, job.shard.count
        )));
    }
    Ok(shard)
}

/// The training records `i` (in order, held-out ones skipped) with
/// `i % count == index`.
pub(crate) fn shard_records<'a>(data: &'a DatasetContent, shard: &Shard) -> Vec<&'a Record> {
    data.records
        .iter()
        .filter(|r| !r.holdout)
        .enumerate()
        .filter(|(i, _)| *i as u32 % shard.count == shard.index)
        .map(|(_, r)| r)
        .collect()
}

/// Mean task loss of the first `batch` examples in the canonical order
/// (docs/ARCHITECTURE.md § Data for language models), no dropout, no
/// training: the parity check with the PyTorch worker. SGNS takes the first
/// `batch` pairs of every center with every word of its full window,
/// sentence by sentence, and as negatives of pair `j` the ids
/// `1 + (j·k + n) mod (V − 1)` for `n < k`.
pub fn first_batch_loss(job: &InnerJob, weights: &Weights) -> Result<f64> {
    let shard = check_job(job, weights)?;
    let t = net::constants(weights)?;
    let task = TaskData::new(job, &shard)?;
    let batch = job.batch as usize;
    let loss = match &task {
        TaskData::Sgns {
            sampler, negatives, ..
        } => {
            let window = sgns_params(job.recipe).window as usize;
            let (centers, contexts) = sampler.corpus().all_pairs(window, batch);
            let k = *negatives;
            let v = job.vocab.len();
            let negs: Vec<u32> = (0..centers.len() * k)
                .map(|i| 1 + (i % (v - 1).max(1)) as u32)
                .collect();
            let sum =
                net::sgns_loss_sum(&t[EMBEDDING], &t[CONTEXT], &centers, &contexts, &negs, k)?;
            sum.affine(1.0 / centers.len().max(1) as f64, 0.0)?
        }
        TaskData::Contrastive {
            a, b, temperature, ..
        } => {
            let n = batch.min(a.len());
            let model = Net::new(job.spec, &t)?;
            let max = net::max_tokens(job.spec, job.vocab);
            let ba: Vec<&[u32]> = a[..n].iter().map(Vec::as_slice).collect();
            let bb: Vec<&[u32]> = b[..n].iter().map(Vec::as_slice).collect();
            let za = model.encode(&net::token_batch(&ba, max)?, None)?;
            let zb = model.encode(&net::token_batch(&bb, max)?, None)?;
            net::info_nce(&za, &zb, *temperature)?
        }
        TaskData::Classifier { x, y, .. } => {
            let n = batch.min(x.len());
            let model = Net::new(job.spec, &t)?;
            let bx: Vec<&[u32]> = x[..n].iter().map(Vec::as_slice).collect();
            let logits = model.encode(
                &net::token_batch(&bx, net::max_tokens(job.spec, job.vocab))?,
                None,
            )?;
            net::cross_entropy(&logits, &y[..n])?
        }
        TaskData::Lm { data, seq, pad } => {
            let rows: Vec<(Vec<u32>, usize)> = match data {
                LmData::Text { stream } => (0..batch)
                    .map(|i| i * seq)
                    .take_while(|&s| s + 1 < stream.len())
                    .map(|s| (stream[s..(s + seq + 1).min(stream.len())].to_vec(), 0))
                    .collect(),
                LmData::Pairs { rows, .. } => rows.iter().take(batch).cloned().collect(),
            };
            let model = Net::new(job.spec, &t)?;
            lm_loss(&model, &rows, *pad, &mut Fwd::new(None))?.0
        }
    };
    net::scalar(&loss)
}

/// Mean cross-entropy of a batch of language-model rows `(tokens,
/// first_target)`: the inputs are `tokens[..n−1]`, the targets
/// `tokens[1..]`, and only targets at index ≥ `first_target` count. Returns
/// the loss and the number of predicted tokens.
pub(crate) fn lm_loss(
    model: &Net,
    rows: &[(Vec<u32>, usize)],
    pad: u32,
    f: &mut Fwd,
) -> Result<(Tensor, usize)> {
    let b = rows.len();
    let l = rows
        .iter()
        .map(|(t, _)| t.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
        .max(1);
    let mut ids = vec![pad; b * l];
    let mut targets = vec![0u32; b * l];
    let mut weights = vec![0f32; b * l];
    let mut lens = Vec::with_capacity(b);
    let mut count = 0usize;
    for (i, (t, first)) in rows.iter().enumerate() {
        let n = t.len().saturating_sub(1);
        lens.push(n);
        if n == 0 {
            continue;
        }
        ids[i * l..i * l + n].copy_from_slice(&t[..n]);
        targets[i * l..i * l + n].copy_from_slice(&t[1..=n]);
        for w in &mut weights[i * l + (*first).min(n)..i * l + n] {
            *w = 1.0;
            count += 1;
        }
    }
    if count > 0 {
        let inv = 1.0 / count as f32;
        weights.iter_mut().for_each(|w| *w *= inv);
    }
    let batch = net::lm_batch(ids, b, l, lens)?;
    let logits = model.forward(&batch, f)?;
    let v = logits.dim(2)?;
    let loss = net::weighted_nll(&logits.reshape((b * l, v))?, &targets, &weights)?;
    Ok((loss, count))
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
        max: usize,
    },
    Classifier {
        x: Vec<Vec<u32>>,
        y: Vec<u32>,
        epochs: Epochs,
        max: usize,
    },
    Lm {
        data: LmData,
        seq: usize,
        pad: u32,
    },
}

enum LmData {
    /// The shard's documents, each followed by `eos`.
    Text { stream: Vec<u32> },
    /// `a + eos + b + eos` cut to `seq_len + 1`, and the first target of
    /// the answer.
    Pairs {
        rows: Vec<(Vec<u32>, usize)>,
        epochs: Epochs,
    },
}

/// The language-model token stream of `records`: each text then `eos`.
pub(crate) fn lm_stream<'a>(
    tok: &Tokenizer,
    records: impl Iterator<Item = &'a Record>,
) -> Vec<u32> {
    let eos = tok.eos_id();
    let mut stream = Vec::new();
    for rec in records {
        stream.extend(tok.encode(&text_of(&rec.value)));
        stream.push(eos);
    }
    stream
}

/// A prompt/answer record as a language-model row.
pub(crate) fn lm_pair(tok: &Tokenizer, rec: &Record, seq: usize) -> (Vec<u32>, usize) {
    let field = |k: &str| rec.value.get(k).and_then(|v| v.as_str()).unwrap_or("");
    let eos = tok.eos_id();
    let mut t = tok.encode(field("a"));
    t.push(eos);
    let first = t.len() - 1;
    t.extend(tok.encode(field("b")));
    t.push(eos);
    t.truncate(seq + 1);
    (t, first)
}

impl TaskData {
    fn new(job: &InnerJob, shard: &[&Record]) -> Result<TaskData> {
        let tok = job.vocab;
        let mut r = rnd::rng(job.seed, "inner/epochs");
        let max = net::max_tokens(job.spec, tok);
        Ok(match job.spec.task {
            Task::EmbeddingSgns => {
                let p = sgns_params(job.recipe);
                let corpus = Corpus::new(shard.iter().map(|rec| tok.encode(&text_of(&rec.value))));
                TaskData::Sgns {
                    sampler: Box::new(Sampler::new(corpus, tok.counts(), p.window, p.subsample_t)?),
                    negatives: p.negatives as usize,
                    neg: NegTable::new(tok.counts())?,
                }
            }
            Task::EmbeddingContrastive => {
                expect_kind(job.data.kind, DatasetKind::Pairs, "a sentence encoder")?;
                if job.batch < 2 {
                    return Err(invalid("in-batch InfoNCE needs a batch of at least 2"));
                }
                let field = |rec: &Record, k: &str| {
                    tok.encode_max(rec.value.get(k).and_then(|v| v.as_str()).unwrap_or(""), max)
                };
                TaskData::Contrastive {
                    a: shard.iter().map(|rec| field(rec, "a")).collect(),
                    b: shard.iter().map(|rec| field(rec, "b")).collect(),
                    epochs: Epochs::new(shard.len(), &mut r),
                    temperature: temperature(job.recipe),
                    max,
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
                    let idx = tok.label_index(label).ok_or_else(|| {
                        invalid(format!("label {label:?} is not in the run's labels"))
                    })?;
                    x.push(tok.encode_max(&text_of(&rec.value), max));
                    y.push(idx as u32);
                }
                TaskData::Classifier {
                    epochs: Epochs::new(x.len(), &mut r),
                    x,
                    y,
                    max,
                }
            }
            Task::CausalLm => {
                let seq = crate::analyze::seq_len(job.recipe).expect("checked by recipe_errors");
                let data = if job.data.kind == DatasetKind::Pairs {
                    let rows: Vec<_> = shard.iter().map(|rec| lm_pair(tok, rec, seq)).collect();
                    LmData::Pairs {
                        epochs: Epochs::new(rows.len(), &mut r),
                        rows,
                    }
                } else {
                    let stream = lm_stream(tok, shard.iter().copied());
                    if stream.len() < 2 {
                        return Err(invalid(
                            "the shard has no text to learn from: a language model needs at least one token",
                        ));
                    }
                    LmData::Text { stream }
                };
                TaskData::Lm {
                    data,
                    seq,
                    pad: tok.pad_id(),
                }
            }
            other => {
                return Err(invalid(format!(
                    "{} models are for design and analysis only: CavStudio cannot train them yet",
                    crate::plan::task_name(other)
                )));
            }
        })
    }

    /// The objective to differentiate (the task loss plus the MoE
    /// load-balancing loss) and the task loss to report.
    fn loss(
        &mut self,
        spec: &ArchitectureSpec,
        t: &BTreeMap<String, Tensor>,
        batch: usize,
        r: &mut Rng,
        dropout: &mut Rng,
    ) -> Result<(Tensor, Tensor)> {
        let task = match self {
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
                sum.affine(1.0 / batch as f64, 0.0)?
            }
            TaskData::Contrastive {
                a,
                b,
                epochs,
                temperature,
                max,
            } => {
                let idx: Vec<usize> = (0..batch).map(|_| epochs.next(r)).collect();
                let model = Net::new(spec, t)?;
                let ba: Vec<&[u32]> = idx.iter().map(|&i| a[i].as_slice()).collect();
                let bb: Vec<&[u32]> = idx.iter().map(|&i| b[i].as_slice()).collect();
                let za = model.encode(&net::token_batch(&ba, *max)?, Some(dropout))?;
                let zb = model.encode(&net::token_batch(&bb, *max)?, Some(dropout))?;
                net::info_nce(&za, &zb, *temperature)?
            }
            TaskData::Classifier { x, y, epochs, max } => {
                let idx: Vec<usize> = (0..batch).map(|_| epochs.next(r)).collect();
                let model = Net::new(spec, t)?;
                let bx: Vec<&[u32]> = idx.iter().map(|&i| x[i].as_slice()).collect();
                let by: Vec<u32> = idx.iter().map(|&i| y[i]).collect();
                let logits = model.encode(&net::token_batch(&bx, *max)?, Some(dropout))?;
                net::cross_entropy(&logits, &by)?
            }
            TaskData::Lm { data, seq, pad } => {
                let rows: Vec<(Vec<u32>, usize)> = match data {
                    LmData::Text { stream } => {
                        let win = (*seq + 1).min(stream.len());
                        (0..batch)
                            .map(|_| {
                                let s = rnd::below(r, stream.len() - win + 1);
                                (stream[s..s + win].to_vec(), 0)
                            })
                            .collect()
                    }
                    LmData::Pairs { rows, epochs } => {
                        (0..batch).map(|_| rows[epochs.next(r)].clone()).collect()
                    }
                };
                let model = Net::new(spec, t)?;
                let mut f = Fwd::new(Some(dropout));
                f.want_aux = true;
                let (loss, _) = lm_loss(&model, &rows, *pad, &mut f)?;
                return Ok(match f.aux {
                    Some(aux) => ((&loss + aux)?, loss),
                    None => (loss.clone(), loss),
                });
            }
        };
        Ok((task.clone(), task))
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
