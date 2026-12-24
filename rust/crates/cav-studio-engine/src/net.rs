//! The candle side: building a model from weights, forward passes, losses.
//!
//! Every token layer of docs/ARCHITECTURE.md § Tensor names and math, with
//! the same names and math as the PyTorch worker. The v1 layers keep the
//! exact op sequence of v1, so v1 runs give the same bits.

use std::collections::{BTreeMap, HashMap};

use candle_core::{D, DType, Device, Tensor, Var};
use cav_studio_proto::{
    Activation, ArchitectureSpec, Layer, MlpActivation, NormKind, RnnCell, TokenizerKind,
};

use crate::model::{EMBEDDING, Weights};
use crate::rnd;
use crate::tokenizer::Tokenizer;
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

struct Lin {
    w: Tensor,
    b: Option<Tensor>,
}

impl Lin {
    /// `x Wᵀ + b` over the last dimension.
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let h = if dims.len() == 2 {
            x.matmul(&self.w.t()?)?
        } else {
            let inner = *dims.last().expect("rank ≥ 1");
            let lead: usize = dims[..dims.len() - 1].iter().product();
            let mut shape = dims[..dims.len() - 1].to_vec();
            shape.push(self.w.dim(0)?);
            x.reshape((lead, inner))?
                .matmul(&self.w.t()?)?
                .reshape(shape)?
        };
        Ok(match &self.b {
            Some(b) => h.broadcast_add(b)?,
            None => h,
        })
    }
}

struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    causal: bool,
    rope: Option<f32>,
    norms: Option<(Tensor, Tensor)>,
    window: Option<usize>,
    ahead: Option<usize>,
}

struct Ffn {
    gate: Option<Lin>,
    up: Lin,
    down: Lin,
    act: MlpActivation,
}

struct Moe {
    router: Tensor,
    experts: Vec<Ffn>,
    shared: Vec<Ffn>,
    top_k: usize,
}

struct Ssm {
    in_proj: Lin,
    conv_w: Tensor,
    conv_b: Tensor,
    x_proj: Lin,
    dt_proj: Lin,
    a_log: Tensor,
    d: Tensor,
    out_proj: Lin,
    inner: usize,
    rank: usize,
    state: usize,
    kernel: usize,
}

struct Rnn {
    ih: Lin,
    hh: Lin,
    cell: RnnCell,
    hidden: usize,
}

enum Op {
    Embedding { table: Tensor, scale: Option<f64> },
    Positional(Tensor),
    MeanPool,
    ClsPool,
    Linear(Lin),
    Act(Activation),
    LayerNorm(Tensor, Tensor, f64),
    Rms(Tensor, f64),
    Dropout(f32),
    L2,
    Attention(Box<Attn>),
    Mlp(Box<Ffn>),
    Moe(Box<Moe>),
    Ssm(Box<Ssm>),
    Rnn(Box<Rnn>),
    Residual(Vec<Op>),
    Group(Vec<Op>),
    LmHead(Tensor),
}

/// A model of token layers (every task but SGNS).
pub(crate) struct Net {
    ops: Vec<Op>,
}

/// Padded token ids `[B, L]`, mean-pool weights `[B, L]` (1/len on real
/// tokens, 0 on padding) and the real length of each row.
pub(crate) struct TokenBatch {
    ids: Tensor,
    pool: Tensor,
    b: usize,
    l: usize,
    lens: Vec<usize>,
}

impl TokenBatch {
    /// `[B, 1]`: 1 for the rows with a token, 0 for the empty ones.
    fn present(&self) -> Result<Tensor> {
        let p: Vec<f32> = self
            .lens
            .iter()
            .map(|&n| if n > 0 { 1.0 } else { 0.0 })
            .collect();
        Ok(Tensor::from_vec(p, (self.b, 1), &device())?)
    }
}

/// Pooled models: at most `max_tokens` tokens per text, padded with id 0.
pub(crate) fn token_batch(seqs: &[&[u32]], max_tokens: usize) -> Result<TokenBatch> {
    let b = seqs.len();
    let l = seqs
        .iter()
        .map(|s| s.len().min(max_tokens))
        .max()
        .unwrap_or(0)
        .max(1);
    let mut ids = vec![0u32; b * l];
    let mut pool = vec![0f32; b * l];
    let mut lens = Vec::with_capacity(b);
    for (i, s) in seqs.iter().enumerate() {
        let n = s.len().min(max_tokens);
        for (j, &t) in s.iter().take(n).enumerate() {
            ids[i * l + j] = t;
            pool[i * l + j] = 1.0 / n as f32;
        }
        lens.push(n);
    }
    let dev = device();
    Ok(TokenBatch {
        ids: Tensor::from_vec(ids, b * l, &dev)?,
        pool: Tensor::from_vec(pool, (b, l), &dev)?,
        b,
        l,
        lens,
    })
}

/// Language models: `b` rows of `l` ids (padding after `lens[i]`).
pub(crate) fn lm_batch(ids: Vec<u32>, b: usize, l: usize, lens: Vec<usize>) -> Result<TokenBatch> {
    let dev = device();
    Ok(TokenBatch {
        ids: Tensor::from_vec(ids, b * l, &dev)?,
        pool: Tensor::zeros((b, l), DType::F32, &dev)?,
        b,
        l,
        lens,
    })
}

/// `(causal, window, window_ahead)`.
type MaskKey = (bool, Option<usize>, Option<usize>);

/// State of one forward pass.
pub(crate) struct Fwd<'a> {
    /// Dropout is active only with a generator (training).
    pub dropout: Option<&'a mut rnd::Rng>,
    /// Collects the MoE load-balancing loss (training).
    pub want_aux: bool,
    pub aux: Option<Tensor>,
    /// The LM head computes only the last position (generation).
    pub last_only: bool,
    masks: HashMap<MaskKey, Tensor>,
    ropes: HashMap<(usize, u32), (Tensor, Tensor)>,
}

impl<'a> Fwd<'a> {
    pub(crate) fn new(dropout: Option<&'a mut rnd::Rng>) -> Fwd<'a> {
        Fwd {
            dropout,
            want_aux: false,
            aux: None,
            last_only: false,
            masks: HashMap::new(),
            ropes: HashMap::new(),
        }
    }

    /// Additive mask `[B or 1, 1, L, L]`: −∞ on future keys (`causal`), on
    /// keys `window` or more positions back or more than `ahead` positions
    /// ahead, on padding keys. A position
    /// left with no key at all (padding past the window, a row with no real
    /// token) sees key 0, so its softmax stays finite: its output is never
    /// used.
    fn mask(&mut self, batch: &TokenBatch, key: MaskKey) -> Result<Tensor> {
        let (causal, window, ahead) = key;
        if let Some(m) = self.masks.get(&key) {
            return Ok(m.clone());
        }
        let (b, l) = (batch.b, batch.l);
        let padded = batch.lens.iter().any(|&n| n < l);
        let rows = if padded { b } else { 1 };
        let mut m = vec![0f32; rows * l * l];
        for (r, &real) in batch.lens.iter().take(rows).enumerate() {
            let len = if padded { real } else { l };
            for i in 0..l {
                let row = (r * l + i) * l;
                for j in 0..l {
                    let hidden = (causal && j > i)
                        || window.is_some_and(|w| j + w <= i)
                        || ahead.is_some_and(|a| j > i + a)
                        || j >= len;
                    if hidden {
                        m[row + j] = f32::NEG_INFINITY;
                    }
                }
                if m[row..row + l].iter().all(|x| *x != 0.0) {
                    m[row] = 0.0;
                }
            }
        }
        let t = Tensor::from_vec(m, (rows, 1, l, l), &device())?;
        self.masks.insert(key, t.clone());
        Ok(t)
    }

    /// `cos`, `sin` `[L, hd/2]` for positions `0..L`, with the angles in f32
    /// as Hugging Face computes them (`t · inv_freq`, `inv_freq_i =
    /// theta^(−2i/hd)`).
    fn rope(&mut self, l: usize, hd: usize, theta: f32) -> Result<(Tensor, Tensor)> {
        if let Some(r) = self.ropes.get(&(hd, theta.to_bits()))
            && r.0.dim(0)? == l
        {
            return Ok(r.clone());
        }
        let half = hd / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| (1.0 / f64::from(theta).powf(2.0 * i as f64 / hd as f64)) as f32)
            .collect();
        let mut cos = Vec::with_capacity(l * half);
        let mut sin = Vec::with_capacity(l * half);
        for t in 0..l {
            for &f in &inv {
                let a = f64::from(t as f32 * f);
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let dev = device();
        let r = (
            Tensor::from_vec(cos, (l, half), &dev)?,
            Tensor::from_vec(sin, (l, half), &dev)?,
        );
        self.ropes.insert((hd, theta.to_bits()), r.clone());
        Ok(r)
    }

    fn add_aux(&mut self, t: Tensor) -> Result<()> {
        self.aux = Some(match self.aux.take() {
            Some(a) => (a + t)?,
            None => t,
        });
        Ok(())
    }
}

fn get(t: &BTreeMap<String, Tensor>, name: &str) -> Result<Tensor> {
    t.get(name)
        .cloned()
        .ok_or_else(|| invalid(format!("the weights lack tensor {name}")))
}

fn lin(t: &BTreeMap<String, Tensor>, prefix: &str, bias: bool) -> Result<Lin> {
    Ok(Lin {
        w: get(t, &format!("{prefix}.weight"))?,
        b: if bias {
            Some(get(t, &format!("{prefix}.bias"))?)
        } else {
            None
        },
    })
}

fn ffn(t: &BTreeMap<String, Tensor>, prefix: &str, act: MlpActivation, bias: bool) -> Result<Ffn> {
    Ok(Ffn {
        gate: if crate::plan::gated(act) {
            Some(lin(t, &format!("{prefix}gate"), bias)?)
        } else {
            None
        },
        up: lin(t, &format!("{prefix}up"), bias)?,
        down: lin(t, &format!("{prefix}down"), bias)?,
        act,
    })
}

fn build(
    layers: &[Layer],
    prefix: &dyn Fn(usize) -> String,
    t: &BTreeMap<String, Tensor>,
) -> Result<Vec<Op>> {
    let mut ops = Vec::with_capacity(layers.len());
    for (i, layer) in layers.iter().enumerate() {
        let p = prefix(i);
        ops.push(match layer {
            Layer::Embedding {
                dim,
                scale_by_sqrt_dim,
            } => Op::Embedding {
                table: get(t, EMBEDDING)?,
                scale: scale_by_sqrt_dim.then(|| f64::from((*dim as f32).sqrt())),
            },
            Layer::PositionalEmbedding { .. } => Op::Positional(get(t, &format!("{p}.weight"))?),
            Layer::MeanPool => Op::MeanPool,
            Layer::ClsPool => Op::ClsPool,
            Layer::Linear { bias, .. } => Op::Linear(lin(t, &p, *bias)?),
            Layer::Activation { function } => Op::Act(*function),
            Layer::LayerNorm => Op::LayerNorm(
                get(t, &format!("{p}.weight"))?,
                get(t, &format!("{p}.bias"))?,
                1e-5,
            ),
            Layer::Norm {
                kind: NormKind::Layer,
                eps,
            } => Op::LayerNorm(
                get(t, &format!("{p}.weight"))?,
                get(t, &format!("{p}.bias"))?,
                f64::from(*eps),
            ),
            Layer::Norm {
                kind: NormKind::Rms,
                eps,
            } => Op::Rms(get(t, &format!("{p}.weight"))?, f64::from(*eps)),
            Layer::Dropout { p } => Op::Dropout(*p),
            Layer::L2Normalize => Op::L2,
            Layer::Attention {
                heads,
                kv_heads,
                causal,
                rope,
                qk_norm,
                bias,
                window,
                window_ahead,
                ..
            } => {
                let q = lin(t, &format!("{p}.q"), *bias)?;
                let hd = q.w.dim(0)? / *heads as usize;
                Op::Attention(Box::new(Attn {
                    k: lin(t, &format!("{p}.k"), *bias)?,
                    v: lin(t, &format!("{p}.v"), *bias)?,
                    o: lin(t, &format!("{p}.o"), *bias)?,
                    q,
                    heads: *heads as usize,
                    kv_heads: *kv_heads as usize,
                    hd,
                    causal: *causal,
                    rope: rope.as_ref().map(|r| r.theta),
                    norms: if *qk_norm {
                        Some((
                            get(t, &format!("{p}.q_norm.weight"))?,
                            get(t, &format!("{p}.k_norm.weight"))?,
                        ))
                    } else {
                        None
                    },
                    window: window.map(|w| w as usize),
                    ahead: window_ahead.map(|w| w as usize),
                }))
            }
            Layer::Mlp {
                activation, bias, ..
            } => Op::Mlp(Box::new(ffn(t, &format!("{p}."), *activation, *bias)?)),
            Layer::Moe {
                experts,
                top_k,
                activation,
                shared_experts,
                ..
            } => Op::Moe(Box::new(Moe {
                router: get(t, &format!("{p}.router.weight"))?,
                experts: (0..*experts)
                    .map(|e| ffn(t, &format!("{p}.experts.{e}."), *activation, false))
                    .collect::<Result<_>>()?,
                shared: (0..*shared_experts)
                    .map(|s| ffn(t, &format!("{p}.shared.{s}."), *activation, false))
                    .collect::<Result<_>>()?,
                top_k: *top_k as usize,
            })),
            Layer::Ssm { state, conv, .. } => {
                let a_log = get(t, &format!("{p}.A_log"))?;
                let dt = lin(t, &format!("{p}.dt_proj"), true)?;
                Op::Ssm(Box::new(Ssm {
                    in_proj: lin(t, &format!("{p}.in_proj"), false)?,
                    conv_w: get(t, &format!("{p}.conv.weight"))?,
                    conv_b: get(t, &format!("{p}.conv.bias"))?,
                    x_proj: lin(t, &format!("{p}.x_proj"), false)?,
                    inner: a_log.dim(0)?,
                    rank: dt.w.dim(1)?,
                    dt_proj: dt,
                    a_log,
                    d: get(t, &format!("{p}.D"))?,
                    out_proj: lin(t, &format!("{p}.out_proj"), false)?,
                    state: *state as usize,
                    kernel: *conv as usize,
                }))
            }
            Layer::Recurrent { cell, hidden } => Op::Rnn(Box::new(Rnn {
                ih: Lin {
                    w: get(t, &format!("{p}.weight_ih"))?,
                    b: Some(get(t, &format!("{p}.bias_ih"))?),
                },
                hh: Lin {
                    w: get(t, &format!("{p}.weight_hh"))?,
                    b: Some(get(t, &format!("{p}.bias_hh"))?),
                },
                cell: *cell,
                hidden: *hidden as usize,
            })),
            Layer::Residual { layers } => {
                let pp = p.clone();
                Op::Residual(build(layers, &|j| format!("{pp}.{j}"), t)?)
            }
            Layer::Repeat { count, layers } => {
                let mut all = Vec::new();
                for r in 0..*count {
                    let pp = p.clone();
                    all.extend(build(layers, &|j| format!("{pp}.{r}.{j}"), t)?);
                }
                Op::Group(all)
            }
            Layer::LmHead { tie_embeddings } => Op::LmHead(if *tie_embeddings {
                get(t, EMBEDDING)?
            } else {
                get(t, &format!("{p}.weight"))?
            }),
            other => {
                return Err(invalid(format!(
                    "the {} layer is for design and analysis only; it cannot be trained yet",
                    crate::plan::layer_name(other)
                )));
            }
        });
    }
    Ok(ops)
}

/// `softmax` over the last dimension (the max is a constant for the
/// gradient).
pub(crate) fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?.detach();
    let e = x.broadcast_sub(&m)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
}

/// `log softmax` over the last dimension.
pub(crate) fn log_softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?.detach();
    let d = x.broadcast_sub(&m)?;
    let lse = d.exp()?.sum_keepdim(D::Minus1)?.log()?;
    Ok(d.broadcast_sub(&lse)?)
}

fn rms(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let r = x.sqr()?.mean_keepdim(D::Minus1)?.affine(1.0, eps)?.sqrt()?;
    Ok(x.broadcast_div(&r)?.broadcast_mul(w)?)
}

fn layer_norm(h: &Tensor, g: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = h.mean_keepdim(D::Minus1)?;
    let c = h.broadcast_sub(&mean)?;
    let var = c.sqr()?.mean_keepdim(D::Minus1)?;
    let n = c.broadcast_div(&var.affine(1.0, eps)?.sqrt()?)?;
    Ok(n.broadcast_mul(g)?.broadcast_add(b)?)
}

fn act(h: &Tensor, f: Activation) -> Result<Tensor> {
    Ok(match f {
        Activation::Relu => h.relu()?,
        Activation::Gelu => h.gelu_erf()?,
        Activation::Tanh => h.tanh()?,
        Activation::Silu => h.silu()?,
        Activation::Sigmoid => candle_nn::ops::sigmoid(h)?,
    })
}

/// `log(1 + e^x)`, stable: `max(x, 0) + log(1 + e^-|x|)`.
fn softplus(x: &Tensor) -> Result<Tensor> {
    let a = x.relu()?;
    let b = x.abs()?.neg()?.exp()?.affine(1.0, 1.0)?.log()?;
    Ok((a + b)?)
}

fn dropout(h: Tensor, p: f32, r: Option<&mut rnd::Rng>) -> Result<Tensor> {
    match r {
        Some(r) if p > 0.0 => {
            let keep = 1.0 / (1.0 - p);
            let n = h.elem_count();
            let mask: Vec<f32> = (0..n)
                .map(|_| {
                    if rnd::unit(r) < f64::from(p) {
                        0.0
                    } else {
                        keep
                    }
                })
                .collect();
            let mask = Tensor::from_vec(mask, h.shape(), h.device())?;
            Ok((h * mask)?)
        }
        _ => Ok(h),
    }
}

impl Ffn {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let up = self.up.fwd(x)?;
        let h = match self.act {
            MlpActivation::Gelu => up.gelu_erf()?,
            MlpActivation::Relu => up.relu()?,
            MlpActivation::Silu => up.silu()?,
            MlpActivation::Swiglu => {
                let g = self.gate.as_ref().expect("gated").fwd(x)?;
                (g.silu()? * up)?
            }
            MlpActivation::Geglu => {
                let g = self.gate.as_ref().expect("gated").fwd(x)?;
                (g.gelu()? * up)?
            }
            MlpActivation::GegluExact => {
                let g = self.gate.as_ref().expect("gated").fwd(x)?;
                (g.gelu_erf()? * up)?
            }
        };
        self.down.fwd(&h)
    }
}

fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    let a = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let b = (x2.broadcast_mul(cos)? + x1.broadcast_mul(sin)?)?;
    Ok(Tensor::cat(&[a, b], D::Minus1)?)
}

impl Attn {
    fn fwd(&self, x: &Tensor, batch: &TokenBatch, f: &mut Fwd) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let (h, kv, hd) = (self.heads, self.kv_heads, self.hd);
        let split = |t: Tensor, n: usize| -> Result<Tensor> {
            Ok(t.reshape((b, l, n, hd))?.transpose(1, 2)?.contiguous()?)
        };
        let mut q = split(self.q.fwd(x)?, h)?;
        let mut k = split(self.k.fwd(x)?, kv)?;
        let v = split(self.v.fwd(x)?, kv)?;
        if let Some((qn, kn)) = &self.norms {
            q = rms(&q, qn, 1e-6)?;
            k = rms(&k, kn, 1e-6)?;
        }
        if let Some(theta) = self.rope {
            let (cos, sin) = f.rope(l, hd, theta)?;
            q = apply_rope(&q, &cos, &sin)?;
            k = apply_rope(&k, &cos, &sin)?;
        }
        let (k, v) = if kv < h {
            let rep = h / kv;
            let expand = |t: Tensor| -> Result<Tensor> {
                Ok(t.unsqueeze(2)?
                    .broadcast_as((b, kv, rep, l, hd))?
                    .contiguous()?
                    .reshape((b, h, l, hd))?)
            };
            (expand(k)?, expand(v)?)
        } else {
            (k, v)
        };
        let scores = q
            .contiguous()?
            .matmul(&k.t()?.contiguous()?)?
            .affine(1.0 / (hd as f64).sqrt(), 0.0)?;
        let mask = f.mask(batch, (self.causal, self.window, self.ahead))?;
        let p = softmax_last(&scores.broadcast_add(&mask)?)?;
        let out = p
            .matmul(&v.contiguous()?)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, h * hd))?;
        self.o.fwd(&out)
    }
}

/// The `k` experts of each token: highest probability first, ties to the
/// lower index.
pub(crate) fn top_k_experts(p: &[f32], experts: usize, k: usize) -> Vec<u32> {
    let n = p.len() / experts;
    let mut sel = Vec::with_capacity(n * k);
    let mut order: Vec<usize> = (0..experts).collect();
    for t in 0..n {
        let row = &p[t * experts..(t + 1) * experts];
        order.clear();
        order.extend(0..experts);
        order.sort_by(|&a, &c| row[c].total_cmp(&row[a]).then(a.cmp(&c)));
        sel.extend(order[..k].iter().map(|&e| e as u32));
    }
    sel
}

impl Moe {
    fn fwd(&self, x: &Tensor, batch: &TokenBatch, f: &mut Fwd) -> Result<Tensor> {
        let (b, l, d) = x.dims3()?;
        let n = b * l;
        let e_count = self.experts.len();
        let k = self.top_k;
        let xf = x.reshape((n, d))?;
        let p = softmax_last(&xf.matmul(&self.router.t()?)?)?;
        let sel = top_k_experts(&p.flatten_all()?.to_vec1::<f32>()?, e_count, k);
        let idx = Tensor::from_vec(sel.clone(), (n, k), &device())?;
        let pk = p.gather(&idx, 1)?;
        let pk = pk.broadcast_div(&pk.sum_keepdim(1)?)?.flatten_all()?;
        let mut out = Tensor::zeros((n, d), DType::F32, &device())?;
        for (e, expert) in self.experts.iter().enumerate() {
            let mut toks = Vec::new();
            let mut slots = Vec::new();
            for (s, &x) in sel.iter().enumerate() {
                if x as usize == e {
                    toks.push((s / k) as u32);
                    slots.push(s as u32);
                }
            }
            if toks.is_empty() {
                continue;
            }
            let m = toks.len();
            let toks = Tensor::from_vec(toks, m, &device())?;
            let slots = Tensor::from_vec(slots, m, &device())?;
            let y = expert.fwd(&xf.index_select(&toks, 0)?)?;
            let g = pk.index_select(&slots, 0)?.unsqueeze(1)?;
            out = out.index_add(&toks, &y.broadcast_mul(&g)?, 0)?;
        }
        for s in &self.shared {
            out = (out + s.fwd(&xf)?)?;
        }
        if f.want_aux {
            // Switch load balancing over the real (non-padding) positions.
            let mut real = vec![0f32; n];
            let mut counts = vec![0f32; e_count];
            let mut n_real = 0usize;
            for (r, &len) in batch.lens.iter().enumerate().take(b) {
                for t in 0..len.min(l) {
                    let pos = r * l + t;
                    real[pos] = 1.0;
                    n_real += 1;
                    for &e in &sel[pos * k..(pos + 1) * k] {
                        counts[e as usize] += 1.0;
                    }
                }
            }
            if n_real > 0 {
                let fe: Vec<f32> = counts.iter().map(|c| c / (n_real * k) as f32).collect();
                let real = Tensor::from_vec(real, (1, n), &device())?;
                let pbar = real.matmul(&p)?.affine(1.0 / n_real as f64, 0.0)?;
                let fe = Tensor::from_vec(fe, (1, e_count), &device())?;
                let aux = (pbar * fe)?.sum_all()?.affine(0.01 * e_count as f64, 0.0)?;
                f.add_aux(aux)?;
            }
        }
        Ok(out.reshape((b, l, d))?)
    }
}

impl Ssm {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let (di, r, ns, kk) = (self.inner, self.rank, self.state, self.kernel);
        let xz = self.in_proj.fwd(x)?;
        let u = xz.narrow(2, 0, di)?;
        let z = xz.narrow(2, di, di)?;
        // Causal depthwise convolution: k − 1 zeros of left padding.
        let up = if kk > 1 {
            let pad = Tensor::zeros((b, kk - 1, di), DType::F32, &device())?;
            Tensor::cat(&[&pad, &u], 1)?
        } else {
            u.clone()
        };
        let w = self.conv_w.reshape((di, kk))?;
        let tap = |j: usize| -> Result<Tensor> {
            Ok(up
                .narrow(1, j, l)?
                .broadcast_mul(&w.narrow(1, j, 1)?.reshape(di)?)?)
        };
        let mut c = tap(0)?;
        for j in 1..kk {
            c = (c + tap(j)?)?;
        }
        let u = c.broadcast_add(&self.conv_b)?.silu()?;
        let xdb = self.x_proj.fwd(&u)?;
        let dr = xdb.narrow(2, 0, r)?;
        let bm = xdb.narrow(2, r, ns)?;
        let cm = xdb.narrow(2, r + ns, ns)?;
        let delta = softplus(&self.dt_proj.fwd(&dr)?)?;
        let a = self.a_log.exp()?.neg()?; // [D, N]
        // Step by step on [B, D] and [B, N] slices: the [B, D, N] terms are
        // made inside the loop, so no [L, B, D, N] tensor is sliced (the
        // gradient of a slice is as large as what it was cut from).
        let dt = time_steps(&delta)?;
        let du = time_steps(&(&delta * &u)?)?;
        let bt = time_steps(&bm)?;
        let ct = time_steps(&cm)?;
        let mut h: Option<Tensor> = None;
        let mut ys = Vec::with_capacity(l);
        for t in 0..l {
            let dbu = du[t].unsqueeze(2)?.broadcast_mul(&bt[t].unsqueeze(1)?)?;
            let next = match h {
                None => dbu,
                Some(h) => {
                    let da = dt[t].unsqueeze(2)?.broadcast_mul(&a)?.exp()?;
                    ((da * h)? + dbu)?
                }
            };
            ys.push(next.broadcast_mul(&ct[t].unsqueeze(1)?)?.sum(2)?);
            h = Some(next);
        }
        let y = (Tensor::stack(&ys, 1)? + u.broadcast_mul(&self.d)?)?;
        let y = (y * z.silu()?)?;
        self.out_proj.fwd(&y)
    }
}

/// The `L` steps of `[B, L, …]` as `[B, …]` tensors. Cut in two levels
/// (blocks of about √L steps, then steps), so the backward pass, which
/// pads every slice's gradient to the size of its source, costs about
/// 2√L copies of `x` instead of `L`.
fn time_steps(x: &Tensor) -> Result<Vec<Tensor>> {
    let l = x.dim(1)?;
    let x = x.transpose(0, 1)?.contiguous()?;
    let block = (l as f64).sqrt().ceil().max(1.0) as usize;
    let mut out = Vec::with_capacity(l);
    let mut s = 0;
    while s < l {
        let n = block.min(l - s);
        let part = x.narrow(0, s, n)?;
        for t in 0..n {
            out.push(part.get(t)?);
        }
        s += n;
    }
    Ok(out)
}

impl Rnn {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let hn = self.hidden;
        let xi = time_steps(&self.ih.fwd(x)?)?; // L × [B, G·h]
        let mut h = Tensor::zeros((b, hn), DType::F32, &device())?;
        let mut c = h.clone();
        let mut outs = Vec::with_capacity(l);
        let sig = |t: &Tensor| candle_nn::ops::sigmoid(t);
        for gi in &xi {
            let gh = self.hh.fwd(&h)?;
            match self.cell {
                RnnCell::Lstm => {
                    let g = (gi + gh)?;
                    let i = sig(&g.narrow(1, 0, hn)?)?;
                    let fg = sig(&g.narrow(1, hn, hn)?)?;
                    let gg = g.narrow(1, 2 * hn, hn)?.tanh()?;
                    let o = sig(&g.narrow(1, 3 * hn, hn)?)?;
                    c = ((fg * c)? + (i * gg)?)?;
                    h = (o * c.tanh()?)?;
                }
                RnnCell::Gru => {
                    let rg = sig(&(gi.narrow(1, 0, hn)? + gh.narrow(1, 0, hn)?)?)?;
                    let zg = sig(&(gi.narrow(1, hn, hn)? + gh.narrow(1, hn, hn)?)?)?;
                    let ng =
                        (gi.narrow(1, 2 * hn, hn)? + (rg * gh.narrow(1, 2 * hn, hn)?)?)?.tanh()?;
                    // (1 − z) ⊙ n + z ⊙ h
                    h = ((&ng - (&zg * &ng)?)? + (zg * h)?)?;
                }
            }
            outs.push(h.clone());
        }
        Ok(Tensor::stack(&outs, 1)?)
    }
}

fn run(ops: &[Op], mut x: Tensor, batch: &TokenBatch, f: &mut Fwd) -> Result<Tensor> {
    for op in ops {
        x = match op {
            Op::Embedding { .. } => return Err(invalid("Embedding is only allowed as layer 0")),
            Op::Positional(p) => {
                let l = x.dim(1)?;
                x.broadcast_add(&p.narrow(0, 0, l)?)?
            }
            Op::MeanPool => x.broadcast_mul(&batch.pool.unsqueeze(2)?)?.sum(1)?,
            // A text with no token reads as a zero vector, as in MeanPool.
            Op::ClsPool => x
                .narrow(1, 0, 1)?
                .squeeze(1)?
                .broadcast_mul(&batch.present()?)?,
            Op::Linear(l) => l.fwd(&x)?,
            Op::Act(a) => act(&x, *a)?,
            Op::LayerNorm(g, b, eps) => layer_norm(&x, g, b, *eps)?,
            Op::Rms(w, eps) => rms(&x, w, *eps)?,
            Op::Dropout(p) => dropout(x, *p, f.dropout.as_deref_mut())?,
            Op::L2 => {
                let norm = x.sqr()?.sum_keepdim(1)?.affine(1.0, 1e-12)?.sqrt()?;
                x.broadcast_div(&norm)?
            }
            Op::Attention(a) => a.fwd(&x, batch, f)?,
            Op::Mlp(m) => m.fwd(&x)?,
            Op::Moe(m) => m.fwd(&x, batch, f)?,
            Op::Ssm(s) => s.fwd(&x)?,
            Op::Rnn(r) => r.fwd(&x)?,
            Op::Residual(inner) => {
                let y = run(inner, x.clone(), batch, f)?;
                (x + y)?
            }
            Op::Group(inner) => run(inner, x, batch, f)?,
            Op::LmHead(w) => {
                let (b, l, d) = x.dims3()?;
                let (x, l) = if f.last_only {
                    (x.narrow(1, l - 1, 1)?, 1)
                } else {
                    (x, l)
                };
                x.reshape((b * l, d))?
                    .matmul(&w.t()?)?
                    .reshape((b, l, w.dim(0)?))?
            }
        };
    }
    Ok(x)
}

impl Net {
    /// Shapes must have been checked (`model::checked_plan`).
    pub(crate) fn new(spec: &ArchitectureSpec, t: &BTreeMap<String, Tensor>) -> Result<Net> {
        let ops = build(&spec.layers, &|i| format!("layers.{i}"), t)?;
        if !matches!(ops.first(), Some(Op::Embedding { .. })) {
            return Err(invalid("layer 0 must be Embedding"));
        }
        Ok(Net { ops })
    }

    /// The model's output: `[B, out]` for pooled models, `[B, L, vocab]`
    /// logits for a language model.
    pub(crate) fn forward(&self, batch: &TokenBatch, f: &mut Fwd) -> Result<Tensor> {
        let Op::Embedding { table, scale } = &self.ops[0] else {
            unreachable!("checked in new")
        };
        let d = table.dim(1)?;
        let mut x = table
            .index_select(&batch.ids, 0)?
            .reshape((batch.b, batch.l, d))?;
        if let Some(s) = scale {
            x = x.affine(*s, 0.0)?;
        }
        run(&self.ops[1..], x, batch, f)
    }

    /// `[B, out]` of a pooled model. Dropout is active only when a
    /// generator is given.
    pub(crate) fn encode(
        &self,
        batch: &TokenBatch,
        dropout: Option<&mut rnd::Rng>,
    ) -> Result<Tensor> {
        self.forward(batch, &mut Fwd::new(dropout))
    }
}

/// The most tokens a pooled model reads per text: 256, or fewer when the
/// input or a positional table holds fewer positions. A model with the
/// tokenizer of a pretrained base reads as many as its positions allow.
pub(crate) fn max_tokens(spec: &ArchitectureSpec, tok: &Tokenizer) -> usize {
    let m = max_positions(spec);
    if tok.kind() == TokenizerKind::Pretrained {
        m.unwrap_or(crate::pretrained::DEFAULT_MAX_LEN as usize)
    } else {
        m.map_or(MAX_TOKENS, |m| m.min(MAX_TOKENS))
    }
}

/// The most positions a model takes (input `max_len`, positional tables);
/// `None` when nothing bounds them.
pub(crate) fn max_positions(spec: &ArchitectureSpec) -> Option<usize> {
    let mut m: Option<usize> = None;
    if let Some(cav_studio_proto::InputSpec::Tokens { max_len }) = &spec.input {
        m = Some(*max_len as usize);
    }
    for l in &spec.layers {
        if let Layer::PositionalEmbedding { max_len } = l {
            m = Some(m.map_or(*max_len as usize, |x| x.min(*max_len as usize)));
        }
    }
    m.map(|x| x.max(1))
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

/// `−Σ wᵢ log p(targetᵢ)` over logits `[N, V]`: the mean cross-entropy of
/// the predicted tokens when `w` is `1/count` on them and 0 elsewhere.
pub(crate) fn weighted_nll(logits: &Tensor, targets: &[u32], weights: &[f32]) -> Result<Tensor> {
    let n = targets.len();
    let lp = log_softmax_last(logits)?;
    let t = Tensor::from_slice(targets, (n, 1), &device())?;
    let picked = lp.gather(&t, 1)?.reshape(n)?;
    let w = Tensor::from_slice(weights, n, &device())?;
    Ok((picked * w)?.sum_all()?.neg()?)
}

pub(crate) fn scalar(t: &Tensor) -> Result<f64> {
    Ok(f64::from(t.to_dtype(DType::F32)?.to_scalar::<f32>()?))
}

pub(crate) fn rows(t: &Tensor) -> Result<Vec<Vec<f32>>> {
    Ok(t.to_vec2::<f32>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Padding past the window sees no real key; it used to turn the whole
    /// batch into NaN.
    #[test]
    fn windowed_attention_with_padding_stays_finite() {
        let ids: [&[u32]; 3] = [&[1, 2], &[1, 2, 3, 1, 2, 3, 1, 2], &[]];
        let batch = token_batch(&ids, 8).unwrap();
        for key in [
            (false, Some(3), Some(2)),
            (true, Some(3), None),
            (false, None, Some(0)),
        ] {
            let m = Fwd::new(None).mask(&batch, key).unwrap();
            let rows: Vec<f32> = m.flatten_all().unwrap().to_vec1().unwrap();
            for (i, r) in rows.chunks(8).enumerate() {
                assert!(r.contains(&0.0), "{key:?}: position {i} sees nothing");
            }
            // Position 3 of the long text.
            let seen: Vec<usize> = (0..8).filter(|j| rows[(8 + 3) * 8 + j] == 0.0).collect();
            let want: &[usize] = match key {
                (true, ..) => &[1, 2, 3],
                (_, Some(_), _) => &[1, 2, 3, 4, 5],
                _ => &[0, 1, 2, 3],
            };
            assert_eq!(seen, want, "{key:?}");
        }
    }

    use crate::model;
    use crate::vocab::Vocab;
    use cav_studio_proto::{InputSpec, Rope, Task};

    fn t(data: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_slice(data, shape, &device()).unwrap()
    }

    fn close(a: &[f32], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
        for (x, y) in a.iter().zip(b) {
            assert!(
                (f64::from(*x) - y).abs() <= tol * (1.0 + y.abs()),
                "{a:?} vs {b:?}"
            );
        }
    }

    fn flat(x: &Tensor) -> Vec<f32> {
        x.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f64) -> f64 {
        x * sigmoid(x)
    }

    fn spec(task: Task, layers: Vec<Layer>) -> ArchitectureSpec {
        ArchitectureSpec {
            schema: 2,
            name: "t".into(),
            task,
            input: None,
            layers,
        }
    }

    /// `[ids] → [1, n, d]` through `layers` (after an Embedding of width
    /// `d` whose row `i` is `rows[i]`), with the given tensors.
    fn run_layers(
        layers: Vec<Layer>,
        rows: &[&[f32]],
        tensors: &[(&str, &[f32], &[usize])],
    ) -> Vec<f32> {
        let d = rows[0].len();
        let mut all = vec![Layer::Embedding {
            dim: d as u32,
            scale_by_sqrt_dim: false,
        }];
        all.extend(layers);
        let s = spec(Task::CausalLm, all);
        let mut map = BTreeMap::new();
        let table: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        map.insert(EMBEDDING.to_string(), t(&table, &[rows.len(), d]));
        for (n, v, sh) in tensors {
            map.insert(n.to_string(), t(v, sh));
        }
        let net = Net::new(&s, &map).unwrap();
        let ids: Vec<u32> = (0..rows.len() as u32).collect();
        let n = ids.len();
        let batch = lm_batch(ids, 1, n, vec![n]).unwrap();
        flat(&net.forward(&batch, &mut Fwd::new(None)).unwrap())
    }

    #[test]
    fn rms_norm_and_layer_norm_by_hand() {
        let x = t(&[3.0, 4.0], &[1, 2]);
        let y = rms(&x, &t(&[1.0, 2.0], &[2]), 1e-6).unwrap();
        let r = (12.5f64 + 1e-6).sqrt();
        close(&flat(&y), &[3.0 / r, 8.0 / r], 1e-6);
        let y = layer_norm(&x, &t(&[1.0, 1.0], &[2]), &t(&[0.0, 1.0], &[2]), 1e-5).unwrap();
        let s = (0.25f64 + 1e-5).sqrt();
        close(&flat(&y), &[-0.5 / s, 0.5 / s + 1.0], 1e-6);
    }

    #[test]
    fn mlp_activations_by_hand() {
        let x = t(&[1.0], &[1, 1]);
        let lin = |w: f32| Lin {
            w: t(&[w], &[1, 1]),
            b: None,
        };
        let f = |act| Ffn {
            gate: Some(lin(1.0)),
            up: lin(2.0),
            down: lin(3.0),
            act,
        };
        let y = flat(&f(MlpActivation::Swiglu).fwd(&x).unwrap());
        close(&y, &[3.0 * silu(1.0) * 2.0], 1e-6);
        // GeGLU's gate uses the tanh approximation of GELU.
        let g = 0.5 * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (1.0 + 0.044715)).tanh());
        let y = flat(&f(MlpActivation::Geglu).fwd(&x).unwrap());
        close(&y, &[3.0 * g * 2.0], 1e-5);
        // Plain GELU is exact (erf): gelu(2) = 2 · Φ(2).
        let y = flat(&f(MlpActivation::Gelu).fwd(&x).unwrap());
        close(&y, &[3.0 * 2.0 * 0.977_249_868_051_820_8], 1e-5);
    }

    #[test]
    fn attention_with_rope_by_hand() {
        let eye = [1.0f32, 0.0, 0.0, 1.0];
        let a = Layer::Attention {
            heads: 1,
            kv_heads: 1,
            head_dim: None,
            causal: true,
            rope: Some(Rope { theta: 10_000.0 }),
            qk_norm: false,
            bias: false,
            window: None,
            window_ahead: None,
        };
        let ts: Vec<(&str, &[f32], &[usize])> = ["q", "k", "v", "o"]
            .iter()
            .map(|p| {
                let name: &str = match *p {
                    "q" => "layers.1.q.weight",
                    "k" => "layers.1.k.weight",
                    "v" => "layers.1.v.weight",
                    _ => "layers.1.o.weight",
                };
                (name, &eye[..], &[2usize, 2][..])
            })
            .collect();
        let out = run_layers(vec![a.clone()], &[&[1.0, 0.0], &[0.0, 1.0]], &ts);
        // q1 = k1 = rot([0, 1], 1 rad) = (−sin 1, cos 1); q0 = k0 = (1, 0).
        let (s10, s11) = (-(1f64.sin()) / 2f64.sqrt(), 1.0 / 2f64.sqrt());
        let p1 = 1.0 / (1.0 + (s10 - s11).exp());
        close(&out, &[1.0, 0.0, 1.0 - p1, p1], 1e-5);
        // A window of 1: each token sees only itself.
        let Layer::Attention {
            heads,
            kv_heads,
            head_dim,
            causal,
            rope,
            qk_norm,
            bias,
            ..
        } = a
        else {
            unreachable!()
        };
        let w = Layer::Attention {
            heads,
            kv_heads,
            head_dim,
            causal,
            rope,
            qk_norm,
            bias,
            window: Some(1),
            window_ahead: None,
        };
        let out = run_layers(vec![w], &[&[1.0, 0.0], &[0.0, 1.0]], &ts);
        close(&out, &[1.0, 0.0, 0.0, 1.0], 1e-6);
    }

    #[test]
    fn grouped_query_heads_share_keys_and_values() {
        // 2 query heads of width 1 reading 1 key/value head: both output
        // columns equal v (one token).
        let a = Layer::Attention {
            heads: 2,
            kv_heads: 1,
            head_dim: Some(1),
            causal: true,
            rope: None,
            qk_norm: true,
            bias: false,
            window: None,
            window_ahead: None,
        };
        let out = run_layers(
            vec![a],
            &[&[2.0, -1.0]],
            &[
                ("layers.1.q.weight", &[1.0, 0.0, 0.0, 1.0], &[2, 2]),
                ("layers.1.k.weight", &[1.0, 1.0], &[1, 2]),
                ("layers.1.v.weight", &[3.0, 0.0], &[1, 2]),
                ("layers.1.o.weight", &[1.0, 0.0, 0.0, 1.0], &[2, 2]),
                ("layers.1.q_norm.weight", &[1.0], &[1]),
                ("layers.1.k_norm.weight", &[1.0], &[1]),
            ],
        );
        close(&out, &[6.0, 6.0], 1e-6);
    }

    #[test]
    fn moe_routes_to_the_top_experts() {
        assert_eq!(top_k_experts(&[0.2, 0.5, 0.3], 3, 2), [1, 2]);
        assert_eq!(top_k_experts(&[0.4, 0.2, 0.4], 3, 1), [0]);
        assert_eq!(
            top_k_experts(&[0.4, 0.2, 0.4, 0.1, 0.1, 0.8], 3, 2),
            [0, 2, 2, 0]
        );
        let moe = |top_k| Layer::Moe {
            experts: 2,
            top_k,
            hidden: 1,
            activation: MlpActivation::Swiglu,
            shared_experts: 0,
        };
        let ts: [(&str, &[f32], &[usize]); 7] = [
            ("layers.1.router.weight", &[1.0, -1.0], &[2, 1]),
            ("layers.1.experts.0.gate.weight", &[1.0], &[1, 1]),
            ("layers.1.experts.0.up.weight", &[1.0], &[1, 1]),
            ("layers.1.experts.0.down.weight", &[1.0], &[1, 1]),
            ("layers.1.experts.1.gate.weight", &[1.0], &[1, 1]),
            ("layers.1.experts.1.up.weight", &[2.0], &[1, 1]),
            ("layers.1.experts.1.down.weight", &[1.0], &[1, 1]),
        ];
        let p0 = sigmoid(2.0);
        let out = run_layers(vec![moe(2)], &[&[1.0]], &ts);
        close(&out, &[p0 * silu(1.0) + (1.0 - p0) * 2.0 * silu(1.0)], 1e-6);
        // Top 1: the chosen expert's weight renormalizes to 1.
        let out = run_layers(vec![moe(1)], &[&[1.0]], &ts);
        close(&out, &[silu(1.0)], 1e-6);
    }

    #[test]
    fn mamba_scan_by_hand() {
        let ssm = Layer::Ssm {
            state: 1,
            conv: 2,
            expand: 1,
        };
        let out = run_layers(
            vec![ssm],
            &[&[1.0], &[2.0]],
            &[
                ("layers.1.in_proj.weight", &[1.0, 1.0], &[2, 1]),
                ("layers.1.conv.weight", &[0.5, 1.0], &[1, 1, 2]),
                ("layers.1.conv.bias", &[0.0], &[1]),
                ("layers.1.x_proj.weight", &[0.0, 1.0, 1.0], &[3, 1]),
                ("layers.1.dt_proj.weight", &[0.0], &[1, 1]),
                ("layers.1.dt_proj.bias", &[0.0], &[1]),
                ("layers.1.A_log", &[0.0], &[1, 1]),
                ("layers.1.D", &[1.0], &[1]),
                ("layers.1.out_proj.weight", &[1.0], &[1, 1]),
            ],
        );
        // δ = softplus(0) = ln 2, A = −1, B = C = u.
        let delta = 2f64.ln();
        let x = [1.0f64, 2.0];
        let conv = [1.0 * x[0], 0.5 * x[0] + 1.0 * x[1]];
        let mut h = 0.0;
        let mut want = Vec::new();
        for t in 0..2 {
            let u = silu(conv[t]);
            h = (-delta).exp() * h + delta * u * u;
            let y = h * u + u;
            want.push(y * silu(x[t]));
        }
        close(&out, &want, 1e-5);
    }

    #[test]
    fn lstm_and_gru_steps_by_hand() {
        let x = [0.5f64, -1.0];
        // One unit: gates are rows of weight_ih [G, 1], weight_hh [G, 1].
        let wi = [0.1f32, 0.2, 0.3, 0.4];
        let wh = [-0.5f32, 0.6, -0.7, 0.8];
        let bi = [0.01f32, 0.02, 0.03, 0.04];
        let bh = [0.05f32, -0.06, 0.07, -0.08];
        let lstm = Layer::Recurrent {
            cell: RnnCell::Lstm,
            hidden: 1,
        };
        let ts: [(&str, &[f32], &[usize]); 4] = [
            ("layers.1.weight_ih", &wi, &[4, 1]),
            ("layers.1.weight_hh", &wh, &[4, 1]),
            ("layers.1.bias_ih", &bi, &[4]),
            ("layers.1.bias_hh", &bh, &[4]),
        ];
        let out = run_layers(vec![lstm], &[&[0.5], &[-1.0]], &ts);
        let g = |k: usize, x: f64, h: f64| {
            f64::from(wi[k]) * x + f64::from(bi[k]) + f64::from(wh[k]) * h + f64::from(bh[k])
        };
        let (mut h, mut c) = (0.0f64, 0.0f64);
        let mut want = Vec::new();
        for &xt in &x {
            let (i, f) = (sigmoid(g(0, xt, h)), sigmoid(g(1, xt, h)));
            let (gg, o) = (g(2, xt, h).tanh(), sigmoid(g(3, xt, h)));
            c = f * c + i * gg;
            h = o * c.tanh();
            want.push(h);
        }
        close(&out, &want, 1e-6);

        let gru = Layer::Recurrent {
            cell: RnnCell::Gru,
            hidden: 1,
        };
        let ts: [(&str, &[f32], &[usize]); 4] = [
            ("layers.1.weight_ih", &wi[..3], &[3, 1]),
            ("layers.1.weight_hh", &wh[..3], &[3, 1]),
            ("layers.1.bias_ih", &bi[..3], &[3]),
            ("layers.1.bias_hh", &bh[..3], &[3]),
        ];
        let out = run_layers(vec![gru], &[&[0.5], &[-1.0]], &ts);
        let (i, hh) = (
            |k: usize, x: f64| f64::from(wi[k]) * x + f64::from(bi[k]),
            |k: usize, h: f64| f64::from(wh[k]) * h + f64::from(bh[k]),
        );
        let mut h = 0.0f64;
        let mut want = Vec::new();
        for &xt in &x {
            let r = sigmoid(i(0, xt) + hh(0, h));
            let z = sigmoid(i(1, xt) + hh(1, h));
            let n = (i(2, xt) + r * hh(2, h)).tanh();
            h = (1.0 - z) * n + z * h;
            want.push(h);
        }
        close(&out, &want, 1e-6);
    }

    #[test]
    fn padding_never_changes_the_real_positions() {
        let tok = Tokenizer::from_vocab(Vocab {
            tokens: (0..20).map(|i| format!("w{i}")).collect(),
            counts: vec![1; 20],
            labels: vec![],
        });
        let s = spec(
            Task::CausalLm,
            vec![
                Layer::Embedding {
                    dim: 8,
                    scale_by_sqrt_dim: false,
                },
                Layer::Residual {
                    layers: vec![
                        Layer::Norm {
                            kind: NormKind::Rms,
                            eps: 1e-6,
                        },
                        Layer::Attention {
                            heads: 2,
                            kv_heads: 1,
                            head_dim: None,
                            causal: true,
                            rope: Some(Rope { theta: 10_000.0 }),
                            qk_norm: true,
                            bias: false,
                            window: Some(3),
                            window_ahead: None,
                        },
                    ],
                },
                Layer::LmHead {
                    tie_embeddings: true,
                },
            ],
        );
        let w = model::init(&s, &tok, None, 1).unwrap();
        let net = Net::new(&s, &constants(&w).unwrap()).unwrap();
        let short = lm_batch(vec![3, 4, 5], 1, 3, vec![3]).unwrap();
        let padded = lm_batch(vec![3, 4, 5, 0, 0, 7, 8, 9, 10, 11], 2, 5, vec![3, 5]).unwrap();
        let a = flat(&net.forward(&short, &mut Fwd::new(None)).unwrap());
        let b = flat(&net.forward(&padded, &mut Fwd::new(None)).unwrap());
        let v = 20;
        let bf: Vec<f64> = b[..3 * v].iter().map(|&x| f64::from(x)).collect();
        close(&a, &bf, 1e-5);
        let _ = InputSpec::Tokens { max_len: 8 };
    }

    /// Autograd agrees with finite differences through every token layer.
    #[test]
    fn gradients_match_finite_differences() {
        let tok = Tokenizer::from_vocab(Vocab {
            tokens: (0..12).map(|i| format!("w{i}")).collect(),
            counts: vec![1; 12],
            labels: vec![],
        });
        let rms = || Layer::Norm {
            kind: NormKind::Rms,
            eps: 1e-5,
        };
        let s = spec(
            Task::CausalLm,
            vec![
                Layer::Embedding {
                    dim: 8,
                    scale_by_sqrt_dim: true,
                },
                Layer::Residual {
                    layers: vec![
                        rms(),
                        Layer::Attention {
                            heads: 2,
                            kv_heads: 1,
                            head_dim: None,
                            causal: true,
                            rope: Some(Rope { theta: 10_000.0 }),
                            qk_norm: true,
                            bias: true,
                            window: Some(3),
                            window_ahead: None,
                        },
                    ],
                },
                Layer::Residual {
                    layers: vec![
                        rms(),
                        Layer::Moe {
                            experts: 3,
                            top_k: 2,
                            hidden: 6,
                            activation: MlpActivation::Geglu,
                            shared_experts: 1,
                        },
                    ],
                },
                Layer::Residual {
                    layers: vec![
                        Layer::LayerNorm,
                        Layer::Ssm {
                            state: 2,
                            conv: 3,
                            expand: 2,
                        },
                    ],
                },
                Layer::Residual {
                    layers: vec![
                        rms(),
                        Layer::Recurrent {
                            cell: RnnCell::Gru,
                            hidden: 8,
                        },
                    ],
                },
                Layer::Residual {
                    layers: vec![
                        rms(),
                        Layer::Recurrent {
                            cell: RnnCell::Lstm,
                            hidden: 8,
                        },
                    ],
                },
                Layer::Mlp {
                    hidden: 6,
                    activation: MlpActivation::Swiglu,
                    bias: true,
                },
                Layer::LmHead {
                    tie_embeddings: false,
                },
            ],
        );
        let mut w = model::init(&s, &tok, None, 5).unwrap();
        // Larger weights than the init, so every path carries signal.
        let names: Vec<String> = w.names().map(String::from).collect();
        let mut r = rnd::rng(9, "t");
        for n in &names {
            let (shape, data) = w.get(n).unwrap();
            let (shape, len) = (shape.to_vec(), data.len());
            let keep = n.ends_with("A_log") || n.ends_with(".D");
            let vals: Vec<f32> = if keep {
                data.to_vec()
            } else {
                (0..len)
                    .map(|_| (rnd::normal(&mut r) * 0.3) as f32)
                    .collect()
            };
            w.insert(n.clone(), shape, vals).unwrap();
        }
        let rows = vec![(vec![1, 2, 3, 4, 5, 6], 0), (vec![7, 8, 9, 10], 1)];
        let loss_of = |w: &model::Weights| -> f64 {
            let net = Net::new(&s, &constants(w).unwrap()).unwrap();
            let (l, _) = crate::train::lm_loss(&net, &rows, 0, &mut Fwd::new(None)).unwrap();
            scalar(&l).unwrap()
        };
        let vars = variables(&w).unwrap();
        let tensors: BTreeMap<String, Tensor> = vars
            .iter()
            .map(|(n, v)| (n.clone(), v.as_tensor().clone()))
            .collect();
        let net = Net::new(&s, &tensors).unwrap();
        let (loss, _) = crate::train::lm_loss(&net, &rows, 0, &mut Fwd::new(None)).unwrap();
        let grads = loss.backward().unwrap();
        // Per tensor, the derivative along its own gradient direction is
        // the gradient's norm.
        let mut checked = 0;
        for n in &names {
            let g = flat(grads.get(vars[n].as_tensor()).unwrap());
            let norm = g.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            assert!(norm > 1e-5, "{n}: no gradient");
            let eps = 1e-2;
            let (shape, data) = w.get(n).unwrap();
            let (shape, base) = (shape.to_vec(), data.to_vec());
            let at = |sign: f64| {
                let d: Vec<f32> = base
                    .iter()
                    .zip(&g)
                    .map(|(x, gi)| x + (sign * eps * f64::from(*gi) / norm) as f32)
                    .collect();
                let mut w2 = w.clone();
                w2.insert(n.clone(), shape.clone(), d).unwrap();
                loss_of(&w2)
            };
            let fd = (at(1.0) - at(-1.0)) / (2.0 * eps);
            assert!(
                (fd - norm).abs() < 0.03 * norm + 2e-5,
                "{n}: autograd {norm}, finite difference {fd}"
            );
            checked += 1;
        }
        assert_eq!(checked, names.len());
    }
}
