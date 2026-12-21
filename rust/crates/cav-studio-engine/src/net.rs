//! The candle side: building a model from weights, forward passes, losses.

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor, Var};
use cav_studio_proto::{Activation, ArchitectureSpec, Layer};

use crate::model::{EMBEDDING, Weights, param_name};
use crate::rnd;
use crate::{Result, invalid};

/// Tokens of a text beyond this are ignored by pooled models.
pub(crate) const MAX_TOKENS: usize = 256;

pub(crate) fn device() -> Device {
    Device::Cpu
}

/// Constant tensors of the weights (evaluation, inference).
pub(crate) fn constants(w: &Weights) -> Result<BTreeMap<String, Tensor>> {
    let dev = device();
    w.map()
        .iter()
        .map(|(n, (s, d))| Ok((n.clone(), Tensor::from_slice(d, s.as_slice(), &dev)?)))
        .collect()
}

/// Trainable variables of the weights.
pub(crate) fn variables(w: &Weights) -> Result<BTreeMap<String, Var>> {
    let dev = device();
    w.map()
        .iter()
        .map(|(n, (s, d))| Ok((n.clone(), Var::from_slice(d, s.as_slice(), &dev)?)))
        .collect()
}

enum Op {
    Embedding(Tensor),
    MeanPool,
    Linear(Tensor, Option<Tensor>),
    Act(Activation),
    LayerNorm(Tensor, Tensor),
    Dropout(f32),
    L2,
}

/// A pooled model (sentence encoder or classifier).
pub(crate) struct Net {
    ops: Vec<Op>,
}

/// Padded token ids `[B, L]` and mean-pool weights `[B, L]` (1/len on real
/// tokens, 0 on padding).
pub(crate) struct TokenBatch {
    ids: Tensor,
    pool: Tensor,
    b: usize,
    l: usize,
}

pub(crate) fn token_batch(seqs: &[&[u32]]) -> Result<TokenBatch> {
    let b = seqs.len();
    let l = seqs
        .iter()
        .map(|s| s.len().min(MAX_TOKENS))
        .max()
        .unwrap_or(0)
        .max(1);
    let mut ids = vec![0u32; b * l];
    let mut pool = vec![0f32; b * l];
    for (i, s) in seqs.iter().enumerate() {
        let n = s.len().min(MAX_TOKENS);
        for (j, &t) in s.iter().take(n).enumerate() {
            ids[i * l + j] = t;
            pool[i * l + j] = 1.0 / n as f32;
        }
    }
    let dev = device();
    Ok(TokenBatch {
        ids: Tensor::from_vec(ids, b * l, &dev)?,
        pool: Tensor::from_vec(pool, (b, l), &dev)?,
        b,
        l,
    })
}

impl Net {
    /// Shapes must have been checked (`model::checked_plan`).
    pub(crate) fn new(spec: &ArchitectureSpec, t: &BTreeMap<String, Tensor>) -> Result<Net> {
        let get = |name: &str| {
            t.get(name)
                .cloned()
                .ok_or_else(|| invalid(format!("the weights lack tensor {name}")))
        };
        let mut ops = Vec::with_capacity(spec.layers.len());
        for (i, layer) in spec.layers.iter().enumerate() {
            ops.push(match layer {
                Layer::Embedding { .. } => Op::Embedding(get(EMBEDDING)?),
                Layer::MeanPool => Op::MeanPool,
                Layer::Linear { bias, .. } => Op::Linear(
                    get(&param_name(i, "weight"))?,
                    if *bias {
                        Some(get(&param_name(i, "bias"))?)
                    } else {
                        None
                    },
                ),
                Layer::Activation { function } => Op::Act(*function),
                Layer::LayerNorm => {
                    Op::LayerNorm(get(&param_name(i, "weight"))?, get(&param_name(i, "bias"))?)
                }
                Layer::Dropout { p } => Op::Dropout(*p),
                Layer::L2Normalize => Op::L2,
                other => {
                    return Err(invalid(format!(
                        "the {other:?} layer is not supported by this engine yet"
                    )));
                }
            });
        }
        Ok(Net { ops })
    }

    /// `[B, out]`. Dropout is active only when a generator is given.
    pub(crate) fn encode(
        &self,
        batch: &TokenBatch,
        mut dropout: Option<&mut rnd::Rng>,
    ) -> Result<Tensor> {
        let mut x: Option<Tensor> = None;
        for op in &self.ops {
            x = Some(match op {
                Op::Embedding(table) => {
                    let d = table.dim(1)?;
                    table
                        .index_select(&batch.ids, 0)?
                        .reshape((batch.b, batch.l, d))?
                }
                Op::MeanPool => {
                    let h = x.take().expect("embedding first");
                    h.broadcast_mul(&batch.pool.unsqueeze(2)?)?.sum(1)?
                }
                Op::Linear(w, b) => {
                    let h = x.take().expect("pooled input").matmul(&w.t()?)?;
                    match b {
                        Some(b) => h.broadcast_add(b)?,
                        None => h,
                    }
                }
                Op::Act(f) => {
                    let h = x.take().expect("input");
                    match f {
                        Activation::Relu => h.relu()?,
                        Activation::Gelu => h.gelu_erf()?,
                        Activation::Tanh => h.tanh()?,
                        Activation::Silu => h.silu()?,
                        Activation::Sigmoid => candle_nn::ops::sigmoid(&h)?,
                    }
                }
                Op::LayerNorm(g, b) => {
                    let h = x.take().expect("input");
                    let mean = h.mean_keepdim(1)?;
                    let c = h.broadcast_sub(&mean)?;
                    let var = c.sqr()?.mean_keepdim(1)?;
                    let n = c.broadcast_div(&var.affine(1.0, 1e-5)?.sqrt()?)?;
                    n.broadcast_mul(g)?.broadcast_add(b)?
                }
                Op::Dropout(p) => {
                    let h = x.take().expect("input");
                    match dropout.as_deref_mut() {
                        Some(r) if *p > 0.0 => {
                            let keep = 1.0 / (1.0 - *p);
                            let n = h.elem_count();
                            let mask: Vec<f32> = (0..n)
                                .map(|_| {
                                    if rnd::unit(r) < f64::from(*p) {
                                        0.0
                                    } else {
                                        keep
                                    }
                                })
                                .collect();
                            let mask = Tensor::from_vec(mask, h.shape(), h.device())?;
                            (h * mask)?
                        }
                        _ => h,
                    }
                }
                Op::L2 => {
                    let h = x.take().expect("input");
                    let norm = h.sqr()?.sum_keepdim(1)?.affine(1.0, 1e-12)?.sqrt()?;
                    h.broadcast_div(&norm)?
                }
            });
        }
        Ok(x.expect("at least one layer"))
    }
}

/// `log(1 + e^x)`, stable: `max(x, 0) + log(1 + e^-|x|)`.
fn softplus(x: &Tensor) -> Result<Tensor> {
    let a = x.relu()?;
    let b = x.abs()?.neg()?.exp()?.affine(1.0, 1.0)?.log()?;
    Ok((a + b)?)
}

pub(crate) fn u32_tensor(xs: &[u32]) -> Result<Tensor> {
    Ok(Tensor::from_slice(xs, xs.len(), &device())?)
}

/// Sum over the batch of `−log σ(e·c⁺) − Σ log σ(−e·c⁻)`.
pub(crate) fn sgns_loss_sum(
    input: &Tensor,
    context: &Tensor,
    centers: &[u32],
    contexts: &[u32],
    negatives: &[u32],
    k: usize,
) -> Result<Tensor> {
    let b = centers.len();
    let d = input.dim(1)?;
    let e = input.index_select(&u32_tensor(centers)?, 0)?;
    let cp = context.index_select(&u32_tensor(contexts)?, 0)?;
    let pos = (&e * &cp)?.sum(1)?;
    let mut loss = softplus(&pos.neg()?)?.sum_all()?;
    if k > 0 {
        let cn = context
            .index_select(&u32_tensor(negatives)?, 0)?
            .reshape((b, k, d))?;
        let neg = cn.broadcast_mul(&e.unsqueeze(1)?)?.sum(2)?;
        loss = (loss + softplus(&neg)?.sum_all()?)?;
    }
    Ok(loss)
}

/// Symmetric in-batch InfoNCE, mean over the batch.
pub(crate) fn info_nce(za: &Tensor, zb: &Tensor, temperature: f64) -> Result<Tensor> {
    let b = za.dim(0)?;
    let logits = za.matmul(&zb.t()?)?.affine(1.0 / temperature, 0.0)?;
    let targets = Tensor::arange(0u32, b as u32, za.device())?;
    let l1 = candle_nn::loss::cross_entropy(&logits, &targets)?;
    let l2 = candle_nn::loss::cross_entropy(&logits.t()?.contiguous()?, &targets)?;
    Ok(((l1 + l2)? * 0.5)?)
}

/// Mean cross-entropy.
pub(crate) fn cross_entropy(logits: &Tensor, labels: &[u32]) -> Result<Tensor> {
    Ok(candle_nn::loss::cross_entropy(
        logits,
        &u32_tensor(labels)?,
    )?)
}

pub(crate) fn scalar(t: &Tensor) -> Result<f64> {
    Ok(f64::from(t.to_dtype(DType::F32)?.to_scalar::<f32>()?))
}

pub(crate) fn rows(t: &Tensor) -> Result<Vec<Vec<f32>>> {
    Ok(t.to_vec2::<f32>()?)
}
