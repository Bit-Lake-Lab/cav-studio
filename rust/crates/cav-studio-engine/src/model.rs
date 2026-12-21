//! Weights: named f32 tensors, serialized as safetensors.
//!
//! Tensor names (row-major, f32) follow docs/ARCHITECTURE.md § Tensor names
//! and math: `embedding.weight` `[vocab, dim]` for the Embedding of layer 0,
//! `context.weight` for the SGNS context table, `layers.{i}.…` for the other
//! layers (`layers.{i}.{j}.…` inside a Residual, `layers.{i}.{r}.{j}.…`
//! inside a Repeat).

use std::collections::BTreeMap;

use cav_studio_proto::{ArchitectureSpec, Task};

use crate::analyze::plan;
use crate::plan::{Init, PNode};
use crate::rnd;
use crate::tensors::{self, TensorMap, numel};
use crate::tokenizer::Tokenizer;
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
    pub(crate) fn check_plan(&self, plan: &[PNode]) -> Result<()> {
        let mut expected = BTreeMap::new();
        for t in crate::plan::tensors(plan) {
            expected.insert(t.name.as_str(), t.shape.as_slice());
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

/// The layers of `spec` for `tok` with shapes checked against `weights`.
pub(crate) fn checked_plan(
    spec: &ArchitectureSpec,
    tok: &Tokenizer,
    weights: &Weights,
) -> Result<Vec<PNode>> {
    design_only(spec)?;
    let plan =
        plan(spec, tok.len(), num_labels_of(spec, weights)).map_err(|e| invalid(e.join("; ")))?;
    weights.check_plan(&plan)?;
    if let Some(out) = num_labels_of(spec, weights)
        && (out as usize) < tok.labels().len()
    {
        return Err(invalid(format!(
            "the classifier has {out} outputs but the vocabulary has {} labels",
            tok.labels().len()
        )));
    }
    Ok(plan)
}

/// Image and audio models are for design and analysis only.
pub(crate) fn design_only(spec: &ArchitectureSpec) -> Result<()> {
    if crate::analyze::token_input(spec.task) {
        Ok(())
    } else {
        Err(invalid(format!(
            "{} models are for design and analysis only: CavStudio cannot train them yet",
            crate::plan::task_name(spec.task)
        )))
    }
}

/// Initial weights, drawn in plan order from the `init` stream of `seed`
/// (docs/ARCHITECTURE.md § Initialization). The v1 tasks keep v1's rules
/// bit for bit: SGNS input vectors uniform in ±0.5/dim and context vectors
/// at 0 (word2vec); pooled models embeddings N(0, 1), Linear weight and bias
/// uniform in ±1/√in, LayerNorm gain 1 and shift 0 (PyTorch's defaults).
/// Language models: embeddings and projections N(0, 0.02), output
/// projections N(0, 0.02/√(2L)), biases 0, norms 1. `num_labels` defaults
/// to the tokenizer's label count.
pub fn init(
    spec: &ArchitectureSpec,
    tok: &Tokenizer,
    num_labels: Option<u32>,
    seed: u64,
) -> Result<Weights> {
    design_only(spec)?;
    let labels =
        num_labels.or_else(|| (!tok.labels().is_empty()).then_some(tok.labels().len() as u32));
    let plan = plan(spec, tok.len(), labels).map_err(|e| invalid(e.join("; ")))?;
    let mut r = rnd::rng(seed, "init");
    let mut w = Weights::new();
    for t in crate::plan::tensors(&plan) {
        let n = numel(&t.shape);
        let data: Vec<f32> = match t.init {
            Init::Normal(s) => (0..n).map(|_| (rnd::normal(&mut r) * s) as f32).collect(),
            Init::Uniform(b) => (0..n)
                .map(|_| ((rnd::unit(&mut r) * 2.0 - 1.0) * b) as f32)
                .collect(),
            Init::Const(c) => vec![c; n],
            Init::ALog => {
                let states = t.shape[1];
                (0..n).map(|i| ((i % states) as f32 + 1.0).ln()).collect()
            }
            Init::DtBias => (0..n)
                .map(|_| {
                    let (lo, hi) = (0.001f64.ln(), 0.1f64.ln());
                    let dt = (lo + rnd::unit(&mut r) * (hi - lo)).exp().max(1e-4);
                    // The inverse of softplus: dt + log(1 − e^−dt).
                    (dt + (-(-dt).exp_m1()).ln()) as f32
                })
                .collect(),
        };
        w.insert(t.name.clone(), t.shape.clone(), data)?;
    }
    Ok(w)
}

/// `embeddings.tsv` (one row of tab-separated values per word, `<unk>`
/// left out) and `metadata.tsv` (header `word\tgroup`, then each word and
/// its group or empty), the format of the TensorFlow Embedding Projector.
pub fn export_tsv(
    tok: &Tokenizer,
    weights: &Weights,
    categories: &BTreeMap<String, String>,
) -> Result<(String, String)> {
    let (shape, data) = weights
        .get(EMBEDDING)
        .ok_or_else(|| invalid("no embedding table"))?;
    if shape.len() != 2 || shape[0] != tok.len() {
        return Err(invalid("the embedding table does not match the vocabulary"));
    }
    let dim = shape[1];
    let mut emb = String::new();
    let mut meta = String::from("word\tgroup\n");
    for i in tok.first_regular_id() as usize..tok.len() {
        let row = &data[i * dim..(i + 1) * dim];
        let cells: Vec<String> = row.iter().map(|x| format!("{x}")).collect();
        emb.push_str(&cells.join("\t"));
        emb.push('\n');
        let word = tok.token(i as u32);
        let shown = word
            .replace('\\', "\\\\")
            .replace('\t', "\\t")
            .replace('\n', "\\n")
            .replace('\r', "\\r");
        meta.push_str(&shown);
        meta.push('\t');
        meta.push_str(categories.get(&word).map(String::as_str).unwrap_or(""));
        meta.push('\n');
    }
    Ok((emb, meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::templates;
    use crate::{Lang, vocab::Vocab};

    fn vocab(n: usize) -> Tokenizer {
        let mut tokens = vec!["<unk>".to_string()];
        tokens.extend((1..n).map(|i| format!("w{i}")));
        Tokenizer::from_vocab(Vocab {
            counts: vec![1; n],
            tokens,
            labels: vec!["a".into(), "b".into(), "c".into()],
        })
    }

    #[test]
    fn safetensors_round_trip_is_exact() {
        for t in templates::all(Lang::En) {
            if !crate::analyze::token_input(t.spec.task) || t.spec.task == Task::CausalLm {
                continue;
            }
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
        let t = templates::all(Lang::En);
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
