//! Weights: named f32 tensors, serialized as safetensors.
//!
//! Tensor names (row-major, f32):
//!
//! | Name | Shape | What |
//! |---|---|---|
//! | `embedding.weight` | `[vocab, dim]` | the Embedding of layer 0 (SGNS: the input vectors, the ones exported) |
//! | `context.weight` | `[vocab, dim]` | SGNS only: the context (output) vectors |
//! | `layers.{i}.weight` | `[out, in]` | Linear at spec index `i` |
//! | `layers.{i}.bias` | `[out]` | its bias, when `bias = true` |
//! | `layers.{i}.weight`, `layers.{i}.bias` | `[dim]` | LayerNorm at index `i`: gain and shift |

use std::collections::BTreeMap;

use cav_studio_proto::{ArchitectureSpec, Task};

use crate::analyze::{PlannedLayer, plan};
use crate::rnd;
use crate::tensors::{self, TensorMap, numel};
use crate::vocab::Vocab;
use crate::{Result, invalid};

/// Name of the embedding table (layer 0).
pub const EMBEDDING: &str = "embedding.weight";
/// Name of the SGNS context table.
pub const CONTEXT: &str = "context.weight";

/// `layers.{index}.{part}`.
pub fn param_name(index: usize, part: &str) -> String {
    format!("layers.{index}.{part}")
}

/// Named f32 tensors.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Weights {
    tensors: TensorMap,
}

impl Weights {
    pub fn new() -> Weights {
        Weights::default()
    }

    /// Adds or replaces a tensor; `data.len()` must be the product of `shape`.
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> Result<()> {
        let name = name.into();
        if numel(&shape) != data.len() {
            return Err(invalid(format!(
                "tensor {name}: shape {shape:?} needs {} values, got {}",
                numel(&shape),
                data.len()
            )));
        }
        self.tensors.insert(name, (shape, data));
        Ok(())
    }

    /// Shape and values of a tensor.
    pub fn get(&self, name: &str) -> Option<(&[usize], &[f32])> {
        self.tensors
            .get(name)
            .map(|(s, d)| (s.as_slice(), d.as_slice()))
    }

    /// Tensor names, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// (name, shape, values), sorted by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[usize], &[f32])> {
        self.tensors
            .iter()
            .map(|(n, (s, d))| (n.as_str(), s.as_slice(), d.as_slice()))
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Number of scalar parameters.
    pub fn param_count(&self) -> u64 {
        self.tensors.values().map(|(_, d)| d.len() as u64).sum()
    }

    /// Same names with the same shapes.
    pub fn same_shapes(&self, other: &Weights) -> bool {
        self.tensors.len() == other.tensors.len()
            && self
                .tensors
                .iter()
                .zip(&other.tensors)
                .all(|((na, (sa, _)), (nb, (sb, _)))| na == nb && sa == sb)
    }

    /// True when every value is finite (no NaN or infinity).
    pub fn all_finite(&self) -> bool {
        self.tensors
            .values()
            .all(|(_, d)| d.iter().all(|x| x.is_finite()))
    }

    /// L2 norm over every tensor.
    pub fn l2_norm(&self) -> f64 {
        self.tensors
            .values()
            .flat_map(|(_, d)| d.iter())
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt()
    }

    pub fn to_safetensors(&self) -> Vec<u8> {
        tensors::to_safetensors(&self.tensors, None)
    }

    pub fn from_safetensors(bytes: &[u8]) -> Result<Weights> {
        let (map, _) = tensors::from_safetensors(bytes)?;
        Ok(Weights { tensors: map })
    }

    pub(crate) fn map(&self) -> &TensorMap {
        &self.tensors
    }

    pub(crate) fn from_map(tensors: TensorMap) -> Weights {
        Weights { tensors }
    }

    /// Fails unless the tensors are exactly the ones `plan` builds.
    pub(crate) fn check_plan(&self, plan: &[PlannedLayer]) -> Result<()> {
        let mut expected = BTreeMap::new();
        for (name, shape) in plan.iter().flat_map(|l| l.params.iter()) {
            expected.insert(name.as_str(), shape.as_slice());
        }
        for (name, shape) in &expected {
            match self.get(name) {
                None => return Err(invalid(format!("the weights lack tensor {name}"))),
                Some((s, _)) if s != *shape => {
                    return Err(invalid(format!(
                        "tensor {name} has shape {s:?}; the architecture needs {shape:?}"
                    )));
                }
                _ => {}
            }
        }
        if let Some(extra) = self.names().find(|n| !expected.contains_key(n)) {
            return Err(invalid(format!(
                "the weights have a tensor the architecture lacks: {extra}"
            )));
        }
        Ok(())
    }
}

/// The width of the classifier's output (the label count) read from weights.
pub(crate) fn num_labels_of(spec: &ArchitectureSpec, weights: &Weights) -> Option<u32> {
    if spec.task != Task::Classifier {
        return None;
    }
    let last = spec.layers.len().checked_sub(1)?;
    weights
        .get(&param_name(last, "weight"))
        .map(|(s, _)| s[0] as u32)
}

/// The layers of `spec` for `vocab` with shapes checked against `weights`.
pub(crate) fn checked_plan(
    spec: &ArchitectureSpec,
    vocab: &Vocab,
    weights: &Weights,
) -> Result<Vec<PlannedLayer>> {
    let plan =
        plan(spec, vocab.len(), num_labels_of(spec, weights)).map_err(|e| invalid(e.join("; ")))?;
    weights.check_plan(&plan)?;
    if let Some(out) = num_labels_of(spec, weights)
        && (out as usize) < vocab.labels.len()
    {
        return Err(invalid(format!(
            "the classifier has {out} outputs but the vocabulary has {} labels",
            vocab.labels.len()
        )));
    }
    Ok(plan)
}

/// Initial weights. SGNS: input vectors uniform in ±0.5/dim and context
/// vectors at 0 (word2vec). Pooled models: embeddings N(0, 1), Linear weight
/// and bias uniform in ±1/√in, LayerNorm gain 1 and shift 0 (PyTorch's
/// defaults). `num_labels` defaults to the vocabulary's label count.
pub fn init(
    spec: &ArchitectureSpec,
    vocab: &Vocab,
    num_labels: Option<u32>,
    seed: u64,
) -> Result<Weights> {
    let labels =
        num_labels.or_else(|| (!vocab.labels.is_empty()).then_some(vocab.labels.len() as u32));
    let plan = plan(spec, vocab.len(), labels).map_err(|e| invalid(e.join("; ")))?;
    let mut r = rnd::rng(seed, "init");
    let mut w = Weights::new();
    for layer in &plan {
        for (name, shape) in &layer.params {
            let n = numel(shape);
            let data: Vec<f32> = match (layer.kind, name.as_str()) {
                ("embedding", _) if spec.task == Task::EmbeddingSgns => {
                    let b = 0.5 / shape[1] as f64;
                    (0..n)
                        .map(|_| ((rnd::unit(&mut r) * 2.0 - 1.0) * b) as f32)
                        .collect()
                }
                ("embedding", _) => (0..n).map(|_| rnd::normal(&mut r) as f32).collect(),
                ("context_embedding", _) => vec![0.0; n],
                ("linear", _) => {
                    // The weight is [out, in]; weight and bias share its fan-in.
                    let fan_in = layer.params[0].1[1];
                    let b = 1.0 / (fan_in as f64).sqrt();
                    (0..n)
                        .map(|_| ((rnd::unit(&mut r) * 2.0 - 1.0) * b) as f32)
                        .collect()
                }
                ("layer_norm", n2) if n2.ends_with(".weight") => vec![1.0; n],
                _ => vec![0.0; n],
            };
            w.insert(name.clone(), shape.clone(), data)?;
        }
    }
    Ok(w)
}

/// `embeddings.tsv` (one row of tab-separated values per word, `<unk>`
/// left out) and `metadata.tsv` (header `word\tgroup`, then each word and
/// its group or empty), the format of the TensorFlow Embedding Projector.
pub fn export_tsv(
    vocab: &Vocab,
    weights: &Weights,
    categories: &BTreeMap<String, String>,
) -> Result<(String, String)> {
    let (shape, data) = weights
        .get(EMBEDDING)
        .ok_or_else(|| invalid("no embedding table"))?;
    if shape.len() != 2 || shape[0] != vocab.len() {
        return Err(invalid("the embedding table does not match the vocabulary"));
    }
    let dim = shape[1];
    let mut emb = String::new();
    let mut meta = String::from("word\tgroup\n");
    for (i, word) in vocab.tokens.iter().enumerate().skip(1) {
        let row = &data[i * dim..(i + 1) * dim];
        let cells: Vec<String> = row.iter().map(|x| format!("{x}")).collect();
        emb.push_str(&cells.join("\t"));
        emb.push('\n');
        meta.push_str(word);
        meta.push('\t');
        meta.push_str(categories.get(word).map(String::as_str).unwrap_or(""));
        meta.push('\n');
    }
    Ok((emb, meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::templates;

    fn vocab(n: usize) -> Vocab {
        let mut tokens = vec!["<unk>".to_string()];
        tokens.extend((1..n).map(|i| format!("w{i}")));
        Vocab {
            counts: vec![1; n],
            tokens,
            labels: vec!["a".into(), "b".into(), "c".into()],
        }
    }

    #[test]
    fn safetensors_round_trip_is_exact() {
        for t in templates::all() {
            let w = init(&t.spec, &vocab(50), None, 3).unwrap();
            let bytes = w.to_safetensors();
            let back = Weights::from_safetensors(&bytes).unwrap();
            assert_eq!(back, w, "{}", t.id);
            assert!(back.same_shapes(&w));
            assert_eq!(back.to_safetensors(), bytes);
        }
        let mut w = Weights::new();
        w.insert("x", vec![2, 2], vec![1.0, -0.0, f32::MIN_POSITIVE, 3.5])
            .unwrap();
        let back = Weights::from_safetensors(&w.to_safetensors()).unwrap();
        let bits: Vec<u32> = back
            .get("x")
            .unwrap()
            .1
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(
            bits,
            [
                1.0f32.to_bits(),
                (-0.0f32).to_bits(),
                f32::MIN_POSITIVE.to_bits(),
                3.5f32.to_bits()
            ]
        );
        assert!(w.insert("y", vec![3], vec![1.0]).is_err());
        assert!(Weights::from_safetensors(b"nope").is_err());
    }

    #[test]
    fn init_names_shapes_and_determinism() {
        let t = templates::all();
        let sgns = &t.iter().find(|t| t.id == "word2vec").unwrap().spec;
        let w = init(sgns, &vocab(10), None, 1).unwrap();
        assert_eq!(w.names().collect::<Vec<_>>(), [CONTEXT, EMBEDDING]);
        assert_eq!(w.get(EMBEDDING).unwrap().0, [10, 64]);
        assert!(w.get(CONTEXT).unwrap().1.iter().all(|&x| x == 0.0));
        assert_eq!(w, init(sgns, &vocab(10), None, 1).unwrap());
        assert_ne!(w, init(sgns, &vocab(10), None, 2).unwrap());

        let cls = &t.iter().find(|t| t.id == "bow-classifier").unwrap().spec;
        let w = init(cls, &vocab(10), None, 1).unwrap();
        assert_eq!(w.get("layers.4.weight").unwrap().0, [3, 64]);
        assert_eq!(w.get("layers.4.bias").unwrap().0, [3]);
        assert_eq!(num_labels_of(cls, &w), Some(3));
        assert_eq!(w.param_count(), 10 * 64 + 64 * 64 + 64 + 3 * 64 + 3);

        let (emb, meta) = export_tsv(
            &vocab(10),
            &init(sgns, &vocab(10), None, 1).unwrap(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(emb.lines().count(), 9);
        assert_eq!(emb.lines().next().unwrap().split('\t').count(), 64);
        assert_eq!(meta.lines().nth(1).unwrap(), "w1\t");
    }
}
