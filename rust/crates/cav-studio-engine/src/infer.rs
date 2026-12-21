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

use std::collections::{BTreeMap, HashMap, HashSet};

use candle_core::Tensor;
use cav_studio_proto::{ArchitectureSpec, InferOp, InferResponse, Point2, Scored, Task};

use crate::data::{DatasetContent, Record};
use crate::model::{EMBEDDING, Weights, checked_plan};
use crate::net::{self, Net};
use crate::vocab::Vocab;
use crate::{Result, invalid};

const MAX_CANDIDATE_TEXTS: usize = 5_000;
const ENCODE_CHUNK: usize = 512;

pub fn infer(
    spec: &ArchitectureSpec,
    vocab: &Vocab,
    data: &DatasetContent,
    weights: &Weights,
    op: &InferOp,
    round: u32,
) -> Result<InferResponse> {
    let view = View::new(spec, vocab, weights)?;
    match op {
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
                let exclude: HashSet<u32> = vocab.encode(&view.lookup, query).into_iter().collect();
                let ids: Vec<u32> = (1..vocab.len() as u32)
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
                        item: vocab.tokens[ids[i] as usize].clone(),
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
                    ws.iter()
                        .filter_map(|w| view.lookup.get(w.to_lowercase().as_str()).copied())
                        .filter(|&i| i != 0 && seen.insert(i))
                        .collect()
                }
                None => {
                    let n = if *limit == 0 {
                        200
                    } else {
                        (*limit as usize).min(MAX_CANDIDATE_TEXTS)
                    };
                    (1..vocab.len().min(n + 1) as u32).collect()
                }
            };
            let vecs = view.word_vectors(&ids)?;
            let points = pca2(&vecs)
                .into_iter()
                .zip(&ids)
                .map(|((x, y), &id)| {
                    let item = vocab.tokens[id as usize].clone();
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
            let seq = vocab.encode(&view.lookup, text);
            let logits = view.encode_seqs(&[seq])?.pop().expect("one row");
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = logits.iter().map(|&l| f64::from(l - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let mut labels: Vec<Scored> = exps
                .iter()
                .enumerate()
                .map(|(i, e)| Scored {
                    item: vocab
                        .labels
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
        _ => Err(invalid(
            "this operation is not supported by this engine yet",
        )),
    }
}

/// A trained model seen as vectors.
pub(crate) struct View<'a> {
    spec: &'a ArchitectureSpec,
    vocab: &'a Vocab,
    pub(crate) lookup: HashMap<&'a str, u32>,
    weights: &'a Weights,
    tensors: BTreeMap<String, Tensor>,
}

impl<'a> View<'a> {
    pub(crate) fn new(
        spec: &'a ArchitectureSpec,
        vocab: &'a Vocab,
        weights: &'a Weights,
    ) -> Result<Self> {
        checked_plan(spec, vocab, weights)?;
        Ok(View {
            spec,
            vocab,
            lookup: vocab.lookup(),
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
        let mut out = Vec::with_capacity(seqs.len());
        for chunk in seqs.chunks(ENCODE_CHUNK) {
            let refs: Vec<&[u32]> = chunk.iter().map(Vec::as_slice).collect();
            out.extend(net::rows(&model.encode(&net::token_batch(&refs)?, None)?)?);
        }
        Ok(out)
    }

    /// One vector per word id.
    pub(crate) fn word_vectors(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        if self.spec.task == Task::EmbeddingContrastive {
            let seqs: Vec<Vec<u32>> = ids.iter().map(|&i| vec![i]).collect();
            self.encode_seqs(&seqs)
        } else {
            Ok(ids.iter().map(|&i| self.row(i).to_vec()).collect())
        }
    }

    /// One vector per text; `None` for a text with no known word.
    pub(crate) fn text_vectors(&self, texts: &[&str]) -> Result<Vec<Option<Vec<f32>>>> {
        let seqs: Vec<Vec<u32>> = texts
            .iter()
            .map(|t| self.vocab.encode(&self.lookup, t))
            .collect();
        let known = |s: &Vec<u32>| s.iter().any(|&i| i != 0);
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
                let ids: Vec<u32> = s.iter().copied().filter(|&i| i != 0).collect();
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
}
