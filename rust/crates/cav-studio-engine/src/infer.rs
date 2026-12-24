//! Inference for the playground: neighbors, similarity, 2-D projection,
//! classification.
//!
//! Vectors by task: SGNS and classifiers use the rows of the embedding table
//! (a text is the mean of its known words); a sentence encoder encodes the
//! text, or the word alone as a one-word text. Similarities are cosines.
//!
//! - `neighbors`: nearest words (SGNS, classifier), or nearest held-out
//!   texts (sentence encoder; every text of the held-out pairs, the
//!   training ones when nothing is held out, at most 5,000).
//! - `project`: 2-D PCA (power iteration) of the given words, or of the
//!   `limit` most frequent ones (0 means 200; at most 5,000).
//! - `classify`: every label with its softmax probability, highest first.
//! - `generate` (language models): continues the prompt one token at a time
//!   (the whole context recomputed each step), greedy at temperature 0, else
//!   sampling from the `top_k` most likely tokens (0 = all) at that
//!   temperature with the request's seed; `<pad>` is never drawn, `<eos>`
//!   ends the text. A model trained on text reads `eos + prompt` (as if a
//!   new document began); one trained on prompt/answer pairs reads
//!   `prompt + eos` and writes the answer. The context keeps the last
//!   positions the model takes (2,048 when nothing bounds them).
//! - `perplexity` (language models): `exp` of the mean cross-entropy of the
//!   text's tokens and the `eos` after it, read after a leading `eos`, in
//!   windows of the positions the model takes (512 when nothing bounds them).

use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use candle_core::Tensor;
use cav_studio_proto::{
    ArchitectureSpec, DatasetKind, InferOp, InferResponse, Point2, Scored, Task, TokenizerKind,
};

use crate::data::{DatasetContent, Record};
use crate::model::{EMBEDDING, Weights, checked_plan};
use crate::net::{self, Fwd, Net};
use crate::rnd;
use crate::tokenizer::Tokenizer;
use crate::{Result, invalid};

const MAX_CANDIDATE_TEXTS: usize = 5_000;
const ENCODE_CHUNK: usize = 512;
/// Tokens (padding included) of one forward pass of a pretrained encoder.
const ENCODE_TOKENS: usize = 8_192;
/// Context of generation when nothing bounds the positions.
pub const MAX_CONTEXT: usize = 2_048;
/// Tokens a `generate` writes at most (0 asks for 64).
pub const MAX_GENERATE: u32 = 4_096;
/// Perplexity window when nothing bounds the positions.
const PERPLEXITY_WINDOW: usize = 512;

pub fn infer(
    spec: &ArchitectureSpec,
    vocab: &Tokenizer,
    data: &DatasetContent,
    weights: &Weights,
    op: &InferOp,
    round: u32,
) -> Result<InferResponse> {
    infer_with(spec, vocab, data, weights, op, round, None)
}

/// [`infer`] for a language model trained on windows of `context` tokens:
/// generation and perplexity never look further back than that, because the
/// model has never seen longer contexts and degrades past them.
pub fn infer_with(
    spec: &ArchitectureSpec,
    vocab: &Tokenizer,
    data: &DatasetContent,
    weights: &Weights,
    op: &InferOp,
    round: u32,
    context: Option<usize>,
) -> Result<InferResponse> {
    let view = View::new(spec, vocab, weights)?;
    let lm = spec.task == Task::CausalLm;
    match op {
        InferOp::Generate { .. } | InferOp::Perplexity { .. } if !lm => Err(invalid(
            "generate and perplexity need a language model (causal_lm)",
        )),
        InferOp::Generate {
            prompt,
            max_tokens,
            temperature,
            top_k,
            seed,
        } => {
            let pairs = data.kind == DatasetKind::Pairs;
            let t0 = Instant::now();
            let ids = generate(
                spec,
                vocab,
                view.tensors(),
                prompt,
                pairs,
                context,
                if *max_tokens == 0 {
                    64
                } else {
                    (*max_tokens).min(MAX_GENERATE)
                },
                *temperature,
                *top_k,
                *seed,
            )?;
            let secs = t0.elapsed().as_secs_f64().max(1e-9);
            Ok(InferResponse::Generate {
                round,
                text: vocab.decode(&ids),
                tokens: ids.len() as u32,
                tokens_per_sec: ids.len() as f64 / secs,
            })
        }
        InferOp::Perplexity { text } => {
            let (value, tokens) = perplexity(spec, vocab, view.tensors(), text, context)?;
            Ok(InferResponse::Perplexity {
                round,
                value,
                tokens: tokens as u32,
            })
        }
        InferOp::Neighbors { query, k } => {
            let k = if *k == 0 { 10 } else { (*k as usize).min(1000) };
            let q = view
                .text_vectors(&[query.as_str()])?
                .pop()
                .flatten()
                .ok_or_else(|| invalid(format!("no known word in {query:?}")))?;
            let items = if spec.task == Task::EmbeddingContrastive {
                let texts = candidate_texts(data);
                let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
                let vecs = view.text_vectors(&refs)?;
                let scored: Vec<(usize, f64)> = vecs
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| v.as_ref().map(|v| (i, cosine(&q, v))))
                    .collect();
                top_k(scored, k)
                    .into_iter()
                    .map(|(i, s)| Scored {
                        item: texts[i].clone(),
                        score: s,
                    })
                    .collect()
            } else {
                let exclude: HashSet<u32> = vocab.encode(query).into_iter().collect();
                let ids: Vec<u32> = (vocab.first_regular_id()..vocab.len() as u32)
                    .filter(|i| !exclude.contains(i))
                    .collect();
                let vecs = view.word_vectors(&ids)?;
                let scored = vecs
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i, cosine(&q, v)))
                    .collect();
                top_k(scored, k)
                    .into_iter()
                    .map(|(i, s)| Scored {
                        item: vocab.token(ids[i]),
                        score: s,
                    })
                    .collect()
            };
            Ok(InferResponse::Neighbors { round, items })
        }
        InferOp::Similarity { a, b } => {
            let v = view.text_vectors(&[a.as_str(), b.as_str()])?;
            let va = v[0]
                .as_ref()
                .ok_or_else(|| invalid(format!("no known word in {a:?}")))?;
            let vb = v[1]
                .as_ref()
                .ok_or_else(|| invalid(format!("no known word in {b:?}")))?;
            Ok(InferResponse::Similarity {
                round,
                score: cosine(va, vb),
            })
        }
        InferOp::Project { words, limit } => {
            let ids: Vec<u32> = match words {
                Some(ws) => {
                    let mut seen = HashSet::new();
                    let first = vocab.first_regular_id();
                    ws.iter()
                        .filter_map(|w| vocab.word_id(w))
                        .filter(|&i| i >= first && seen.insert(i))
                        .collect()
                }
                None => {
                    let n = if *limit == 0 {
                        200
                    } else {
                        (*limit as usize).min(MAX_CANDIDATE_TEXTS)
                    };
                    let first = vocab.first_regular_id();
                    (first..vocab.len().min(first as usize + n) as u32).collect()
                }
            };
            let vecs = view.word_vectors(&ids)?;
            let points = pca2(&vecs)
                .into_iter()
                .zip(&ids)
                .map(|((x, y), &id)| {
                    let item = vocab.token(id);
                    let category = data.categories.get(&item).cloned();
                    Point2 {
                        item,
                        x,
                        y,
                        category,
                    }
                })
                .collect();
            Ok(InferResponse::Project { round, points })
        }
        InferOp::Classify { text } => {
            if spec.task != Task::Classifier {
                return Err(invalid("classify needs a classifier"));
            }
            let seq = vocab.encode_max(text, net::max_tokens(spec, vocab));
            let logits = view.encode_seqs(&[seq])?.pop().expect("one row");
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = logits.iter().map(|&l| f64::from(l - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let mut labels: Vec<Scored> = exps
                .iter()
                .enumerate()
                .map(|(i, e)| Scored {
                    item: vocab
                        .labels()
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("#{i}")),
                    score: e / sum,
                })
                .collect();
            labels.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.item.cmp(&b.item))
            });
            Ok(InferResponse::Classify { round, labels })
        }
    }
}

/// The context a language model reads before generating.
fn lm_context(tok: &Tokenizer, prompt: &str, pairs: bool) -> Vec<u32> {
    let eos = tok.eos_id();
    let mut ids = Vec::new();
    if !pairs {
        ids.push(eos);
    }
    ids.extend(tok.encode(prompt));
    if pairs {
        ids.push(eos);
    }
    ids
}

/// Token ids generated after `prompt` (the `eos` that ends them left out).
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate(
    spec: &ArchitectureSpec,
    tok: &Tokenizer,
    tensors: &BTreeMap<String, Tensor>,
    prompt: &str,
    pairs: bool,
    context: Option<usize>,
    max_tokens: u32,
    temperature: f64,
    top_k: u32,
    seed: u64,
) -> Result<Vec<u32>> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(invalid("temperature must be ≥ 0"));
    }
    let model = Net::new(spec, tensors)?;
    let window = window(spec, context, MAX_CONTEXT);
    let mut ctx = lm_context(tok, prompt, pairs);
    let (pad, eos) = (tok.pad_id(), tok.eos_id());
    let specials = tok.has_specials();
    let mut r = rnd::rng(seed, "generate");
    let mut out = Vec::new();
    for _ in 0..max_tokens {
        let start = ctx.len().saturating_sub(window);
        let input = &ctx[start..];
        let n = input.len();
        let batch = net::lm_batch(input.to_vec(), 1, n, vec![n])?;
        let mut f = Fwd::new(None);
        f.last_only = true;
        let logits: Vec<f32> = model.forward(&batch, &mut f)?.flatten_all()?.to_vec1()?;
        let next = pick(
            &logits,
            (specials && pad != eos).then_some(pad),
            temperature,
            top_k,
            &mut r,
        );
        if specials && next == eos {
            break;
        }
        out.push(next);
        ctx.push(next);
    }
    Ok(out)
}

/// Logits of the token after `ids`, read as they are (no `eos` added).
pub fn next_token_logits(
    spec: &ArchitectureSpec,
    tok: &Tokenizer,
    weights: &Weights,
    ids: &[u32],
) -> Result<Vec<f32>> {
    if ids.is_empty() {
        return Err(invalid("nothing to read"));
    }
    let view = View::new(spec, tok, weights)?;
    let n = ids.len();
    let batch = net::lm_batch(ids.to_vec(), 1, n, vec![n])?;
    let mut f = Fwd::new(None);
    f.last_only = true;
    let model = Net::new(spec, view.tensors())?;
    Ok(model.forward(&batch, &mut f)?.flatten_all()?.to_vec1()?)
}

/// The next token: the most likely (ties to the lower id) at temperature 0,
/// else a draw from the `top_k` most likely at that temperature.
fn pick(
    logits: &[f32],
    banned: Option<u32>,
    temperature: f64,
    top_k: u32,
    r: &mut rnd::Rng,
) -> u32 {
    let mut order: Vec<usize> = (0..logits.len())
        .filter(|&i| Some(i as u32) != banned && logits[i].is_finite())
        .collect();
    if order.is_empty() {
        return 0;
    }
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    if temperature == 0.0 {
        return order[0] as u32;
    }
    if top_k > 0 {
        order.truncate(top_k as usize);
    }
    let best = f64::from(logits[order[0]]);
    let weights: Vec<f64> = order
        .iter()
        .map(|&i| ((f64::from(logits[i]) - best) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let mut x = rnd::unit(r) * total;
    for (&i, w) in order.iter().zip(&weights) {
        if x < *w {
            return i as u32;
        }
        x -= w;
    }
    *order.last().expect("non-empty") as u32
}

/// Tokens of context a language model reads: its position limit if it has
/// one, the training window if known, else `fallback`; never past
/// [`MAX_CONTEXT`] and never below one token.
fn window(spec: &ArchitectureSpec, context: Option<usize>, fallback: usize) -> usize {
    bound(net::max_positions(spec), context, fallback)
}

fn bound(max_positions: Option<usize>, context: Option<usize>, fallback: usize) -> usize {
    let limit = max_positions.unwrap_or(fallback);
    let limit = match context {
        Some(c) if c > 0 => limit.min(c),
        _ => limit,
    };
    limit.clamp(1, MAX_CONTEXT)
}

/// Perplexity of `text` and the number of tokens scored.
pub(crate) fn perplexity(
    spec: &ArchitectureSpec,
    tok: &Tokenizer,
    tensors: &BTreeMap<String, Tensor>,
    text: &str,
    context: Option<usize>,
) -> Result<(f64, usize)> {
    let model = Net::new(spec, tensors)?;
    let window = window(spec, context, PERPLEXITY_WINDOW);
    let eos = tok.eos_id();
    let mut stream = vec![eos];
    stream.extend(tok.encode(text));
    stream.push(eos);
    let rows = crate::eval::text_windows(&stream, window, usize::MAX);
    let (sum, count) = crate::eval::lm_nll(&model, &rows, tok.pad_id())?;
    if count == 0 {
        return Err(invalid("nothing to score"));
    }
    Ok(((sum / count as f64).exp(), count))
}

/// A trained model seen as vectors.
pub(crate) struct View<'a> {
    spec: &'a ArchitectureSpec,
    pub(crate) tok: &'a Tokenizer,
    weights: &'a Weights,
    tensors: BTreeMap<String, Tensor>,
}

impl<'a> View<'a> {
    pub(crate) fn new(
        spec: &'a ArchitectureSpec,
        tok: &'a Tokenizer,
        weights: &'a Weights,
    ) -> Result<Self> {
        checked_plan(spec, tok, weights)?;
        Ok(View {
            spec,
            tok,
            weights,
            tensors: net::constants(weights)?,
        })
    }

    pub(crate) fn tensors(&self) -> &BTreeMap<String, Tensor> {
        &self.tensors
    }

    fn row(&self, id: u32) -> &[f32] {
        let (shape, data) = self.weights.get(EMBEDDING).expect("checked plan");
        let d = shape[1];
        &data[id as usize * d..(id as usize + 1) * d]
    }

    /// Outputs of a pooled model for token sequences.
    pub(crate) fn encode_seqs(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let model = Net::new(self.spec, &self.tensors)?;
        let max = net::max_tokens(self.spec, self.tok);
        if self.tok.kind() == TokenizerKind::Pretrained {
            return self.encode_by_length(&model, seqs, max);
        }
        let mut out = Vec::with_capacity(seqs.len());
        for chunk in seqs.chunks(ENCODE_CHUNK) {
            let refs: Vec<&[u32]> = chunk.iter().map(Vec::as_slice).collect();
            let batch = net::token_batch(&refs, max)?;
            out.extend(net::rows(&model.encode(&batch, None)?)?);
        }
        Ok(out)
    }

    /// Texts of similar length together, few enough at a time that long ones
    /// fit in memory (attention holds `texts · heads · length²` scores).
    fn encode_by_length(
        &self,
        model: &Net,
        seqs: &[Vec<u32>],
        max: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let len = |i: usize| seqs[i].len().min(max).max(1);
        let mut order: Vec<usize> = (0..seqs.len()).collect();
        order.sort_by_key(|&i| len(i));
        let mut out = vec![Vec::new(); seqs.len()];
        let mut start = 0;
        while start < order.len() {
            let mut end = start + 1;
            while end < order.len()
                && (end + 1 - start) * len(order[end]) <= ENCODE_TOKENS
                && end - start < ENCODE_CHUNK
            {
                end += 1;
            }
            let refs: Vec<&[u32]> = order[start..end]
                .iter()
                .map(|&i| seqs[i].as_slice())
                .collect();
            let rows = net::rows(&model.encode(&net::token_batch(&refs, max)?, None)?)?;
            for (&i, row) in order[start..end].iter().zip(rows) {
                out[i] = row;
            }
            start = end;
        }
        Ok(out)
    }

    /// One vector per word id.
    pub(crate) fn word_vectors(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        if self.spec.task == Task::EmbeddingContrastive {
            let seqs: Vec<Vec<u32>> = ids.iter().map(|&i| self.tok.as_text(i)).collect();
            self.encode_seqs(&seqs)
        } else {
            Ok(ids.iter().map(|&i| self.row(i).to_vec()).collect())
        }
    }

    /// One vector per text; `None` for a text with no known word.
    pub(crate) fn text_vectors(&self, texts: &[&str]) -> Result<Vec<Option<Vec<f32>>>> {
        let max = match self.spec.task {
            Task::EmbeddingContrastive => net::max_tokens(self.spec, self.tok),
            _ => usize::MAX,
        };
        let seqs: Vec<Vec<u32>> = texts.iter().map(|t| self.tok.encode_max(t, max)).collect();
        let known = |s: &Vec<u32>| s.iter().any(|&i| self.tok.is_known(i));
        if self.spec.task == Task::EmbeddingContrastive {
            let enc = self.encode_seqs(&seqs)?;
            return Ok(enc
                .into_iter()
                .zip(&seqs)
                .map(|(v, s)| known(s).then_some(v))
                .collect());
        }
        Ok(seqs
            .iter()
            .map(|s| {
                let ids: Vec<u32> = s
                    .iter()
                    .copied()
                    .filter(|&i| self.tok.is_known(i))
                    .collect();
                if ids.is_empty() {
                    return None;
                }
                let mut v = vec![0f32; self.row(ids[0]).len()];
                for &i in &ids {
                    for (a, b) in v.iter_mut().zip(self.row(i)) {
                        *a += b;
                    }
                }
                let n = ids.len() as f32;
                v.iter_mut().for_each(|x| *x /= n);
                Some(v)
            })
            .collect())
    }
}

/// The records evaluation and text neighbors use: the held-out split, or
/// the training split when nothing is held out.
pub(crate) fn eval_records(data: &DatasetContent) -> Vec<&Record> {
    let held: Vec<&Record> = data.records.iter().filter(|r| r.holdout).collect();
    if held.is_empty() {
        data.records.iter().collect()
    } else {
        held
    }
}

fn candidate_texts(data: &DatasetContent) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for rec in eval_records(data) {
        for key in ["a", "b", "text"] {
            if let Some(t) = rec.value.get(key).and_then(|v| v.as_str())
                && seen.insert(t.to_string())
            {
                out.push(t.to_string());
                if out.len() >= MAX_CANDIDATE_TEXTS {
                    return out;
                }
            }
        }
    }
    out
}

pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        0.0
    } else {
        ab / (aa.sqrt() * bb.sqrt())
    }
}

/// Highest scores first, ties by index.
pub(crate) fn top_k(mut scored: Vec<(usize, f64)>, k: usize) -> Vec<(usize, f64)> {
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

/// Share of each vector's `k` nearest neighbors (cosine, among the other
/// vectors) that are of its group. `None` with fewer than two vectors.
pub(crate) fn neighbor_accuracy(vectors: &[Vec<f32>], groups: &[&str], k: usize) -> Option<f64> {
    let n = vectors.len();
    if n < 2 {
        return None;
    }
    let k = k.min(n - 1);
    let unit: Vec<Vec<f64>> = vectors
        .iter()
        .map(|v| {
            let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            v.iter()
                .map(|x| {
                    if norm > 0.0 {
                        f64::from(*x) / norm
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let mut hits = 0usize;
    for i in 0..n {
        let scored: Vec<(usize, f64)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (j, unit[i].iter().zip(&unit[j]).map(|(a, b)| a * b).sum()))
            .collect();
        hits += top_k(scored, k)
            .iter()
            .filter(|(j, _)| groups[*j] == groups[i])
            .count();
    }
    Some(hits as f64 / (n * k) as f64)
}

/// The first two principal components, by power iteration with deflation.
/// Each axis is signed so its largest-magnitude coordinate (the first one,
/// on ties) is positive.
pub(crate) fn pca2(xs: &[Vec<f32>]) -> Vec<(f64, f64)> {
    let n = xs.len();
    if n == 0 {
        return Vec::new();
    }
    let d = xs[0].len();
    let mut mean = vec![0f64; d];
    for x in xs {
        for (m, v) in mean.iter_mut().zip(x) {
            *m += f64::from(*v) / n as f64;
        }
    }
    let c: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| {
            x.iter()
                .zip(&mean)
                .map(|(v, m)| f64::from(*v) - m)
                .collect()
        })
        .collect();
    let pc1 = power(&c, d, None, 0.618_033_988_7);
    let pc2 = power(&c, d, Some(&pc1), 0.414_213_562_4);
    let mut pts: Vec<(f64, f64)> = c
        .iter()
        .map(|row| (dot(row, &pc1), dot(row, &pc2)))
        .collect();
    let flip = |vals: Vec<f64>| -> f64 {
        let big = vals
            .iter()
            .copied()
            .fold(0.0f64, |a, b| if b.abs() > a.abs() { b } else { a });
        if big < 0.0 { -1.0 } else { 1.0 }
    };
    let sx = flip(pts.iter().map(|p| p.0).collect());
    let sy = flip(pts.iter().map(|p| p.1).collect());
    for p in &mut pts {
        p.0 *= sx;
        p.1 *= sy;
    }
    pts
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn power(c: &[Vec<f64>], d: usize, orth: Option<&[f64]>, seed: f64) -> Vec<f64> {
    let normalize = |v: &mut Vec<f64>| -> bool {
        if let Some(o) = orth {
            let p = dot(v, o);
            v.iter_mut().zip(o).for_each(|(x, y)| *x -= p * y);
        }
        let norm = dot(v, v).sqrt();
        if norm < 1e-300 {
            return false;
        }
        v.iter_mut().for_each(|x| *x /= norm);
        true
    };
    let mut v: Vec<f64> = (0..d)
        .map(|i| ((i as f64 + 1.0) * seed).fract() - 0.5)
        .collect();
    if !normalize(&mut v) {
        return vec![0.0; d];
    }
    for _ in 0..300 {
        let cv: Vec<f64> = c.iter().map(|row| dot(row, &v)).collect();
        let mut w = vec![0f64; d];
        for (row, s) in c.iter().zip(&cv) {
            for (a, b) in w.iter_mut().zip(row) {
                *a += b * s;
            }
        }
        if !normalize(&mut w) {
            return if orth.is_some() { vec![0.0; d] } else { v };
        }
        let change: f64 = w.iter().zip(&v).map(|(a, b)| (a - b).abs()).sum();
        v = w;
        if change < 1e-10 {
            break;
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pca_finds_the_main_axes() {
        // a spreads along (1, 1, 0) a lot, b along (0, 0, 1) a little, and
        // the two are uncorrelated (b depends on |a| only).
        let ab: Vec<(f64, f64)> = (-10..=10)
            .map(|a: i32| (f64::from(a), if a.abs() % 2 == 0 { 0.5 } else { -0.5 }))
            .collect();
        let xs: Vec<Vec<f32>> = ab
            .iter()
            .map(|&(a, b)| vec![a as f32, a as f32, b as f32])
            .collect();
        let mean_b = ab.iter().map(|p| p.1).sum::<f64>() / ab.len() as f64;
        let p = pca2(&xs);
        for (i, ((x, y), (a, b))) in p.iter().zip(&ab).enumerate() {
            assert!((x.abs() - a.abs() * 2f64.sqrt()).abs() < 1e-4, "{i}: {x}");
            assert!((y.abs() - (b - mean_b).abs()).abs() < 1e-4, "{i}: {y}");
        }
        // Signed so the largest coordinate is positive (ties: the first one).
        assert!(p[0].0 > 0.0 && p[20].0 < 0.0);
        assert!(pca2(&[]).is_empty());
        assert_eq!(pca2(&[vec![1.0, 2.0]]), [(0.0, 0.0)]);
    }

    #[test]
    fn neighbor_accuracy_counts_same_group_neighbors() {
        let v = vec![
            vec![1.0, 0.0],
            vec![0.9, 0.1],
            vec![0.0, 1.0],
            vec![0.1, 0.9],
        ];
        assert_eq!(neighbor_accuracy(&v, &["a", "a", "b", "b"], 1), Some(1.0));
        assert_eq!(neighbor_accuracy(&v, &["a", "b", "a", "b"], 1), Some(0.0));
        assert_eq!(
            neighbor_accuracy(&v, &["a", "a", "b", "b"], 5),
            Some(1.0 / 3.0)
        );
        assert_eq!(neighbor_accuracy(&v[..1], &["a"], 5), None);
    }

    #[test]
    fn a_language_model_reads_no_further_than_it_was_trained() {
        // Rotary positions (no limit): the training window bounds it.
        assert_eq!(bound(None, Some(64), PERPLEXITY_WINDOW), 64);
        assert_eq!(bound(None, Some(64), MAX_CONTEXT), 64);
        // Unknown window: the old fallbacks.
        assert_eq!(bound(None, None, PERPLEXITY_WINDOW), PERPLEXITY_WINDOW);
        assert_eq!(bound(None, Some(0), MAX_CONTEXT), MAX_CONTEXT);
        // Learned positions are a hard limit, even under a longer window.
        assert_eq!(bound(Some(128), Some(256), MAX_CONTEXT), 128);
        assert_eq!(bound(Some(128), Some(64), MAX_CONTEXT), 64);
        // Never past MAX_CONTEXT.
        assert_eq!(bound(None, Some(100_000), MAX_CONTEXT), MAX_CONTEXT);
    }
}
