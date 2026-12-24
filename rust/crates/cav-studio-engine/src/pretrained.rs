//! Pretrained bases: models trained elsewhere that a run can start from.
//!
//! [`import`] reads a model folder in Hugging Face format (`config.json`,
//! `tokenizer.json`, weights) and gives the same model as CavStudio builds
//! it: an [`ArchitectureSpec`] per task it can start, [`Weights`] under this
//! crate's tensor names, and its tokenizer. No code of the model's repository
//! is run. docs/ARCHITECTURE.md § Pretrained bases has the mapping.
//!
//! [`warm_start`] makes the first weights of a run from those of a base (or
//! of another run): the *body*, every layer before the pooling layer or the
//! `LmHead`, is taken as it is; the *head* is taken when it fits the new
//! task and labels, else initialized.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use cav_studio_proto::{
    Activation, ArchitectureSpec, InputSpec, Layer, MlpActivation, NormKind, Rope, Task,
};
use safetensors::tensor::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::{EMBEDDING, Weights, init};
use crate::tensors::numel;
use crate::tokenizer::Tokenizer;
use crate::{Result, invalid};

/// Tokens an encoder reads per text unless the run asks for others.
pub const DEFAULT_MAX_LEN: u32 = 512;
/// The `model_type`s [`import`] knows.
pub const MODEL_TYPES: [&str; 9] = [
    "modernbert",
    "bert",
    "roberta",
    "xlm-roberta",
    "camembert",
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
];

// ───────────────────────────── tokenizer ─────────────────────────────

/// A tokenizer in Hugging Face's `tokenizer.json` format.
#[derive(Clone)]
pub struct Pretrained {
    hf: Arc<tokenizers::Tokenizer>,
    json: Arc<str>,
    pub labels: Vec<String>,
    vocab_size: u32,
    pad: u32,
    eos: u32,
    /// Texts get the special tokens of the model (`[CLS] … [SEP]`).
    add_special: bool,
    special: Arc<BTreeSet<u32>>,
    prefix: Vec<u32>,
    suffix: Vec<u32>,
}

/// Its JSON, after `"kind": "pretrained"`.
#[derive(Serialize, Deserialize)]
pub(crate) struct TokenizerWire {
    /// The contents of `tokenizer.json`.
    tokenizer: String,
    labels: Vec<String>,
    /// Rows of the embedding table (the tokenizer may use fewer).
    vocab_size: u32,
    pad_id: u32,
    eos_id: u32,
    add_special: bool,
}

fn tok_error(e: tokenizers::Error) -> crate::Error {
    invalid(format!("tokenizer.json: {e}"))
}

/// The special tokens the tokenizer puts before and after a text, read from
/// one that has a plain token.
fn affixes(hf: &tokenizers::Tokenizer) -> Result<(Vec<u32>, Vec<u32>)> {
    let sample = hf.encode("a", true).map_err(tok_error)?;
    let mask = sample.get_special_tokens_mask();
    let ids = sample.get_ids();
    let lead = mask.iter().take_while(|&&m| m == 1).count();
    let trail = if lead == ids.len() {
        0
    } else {
        mask.iter().rev().take_while(|&&m| m == 1).count()
    };
    Ok((ids[..lead].to_vec(), ids[ids.len() - trail..].to_vec()))
}

impl Pretrained {
    fn new(
        mut hf: tokenizers::Tokenizer,
        vocab_size: u32,
        pad: Option<u32>,
        eos: Option<u32>,
    ) -> Result<Pretrained> {
        hf.with_truncation(None).map_err(tok_error)?;
        hf.with_padding(None);
        let json = hf.to_string(false).map_err(tok_error)?;
        let (prefix, suffix) = affixes(&hf)?;
        let eos = eos.or(suffix.last().copied()).or(pad).unwrap_or(0);
        let wire = TokenizerWire {
            tokenizer: json,
            labels: Vec::new(),
            vocab_size,
            pad_id: pad.unwrap_or(eos),
            eos_id: eos,
            add_special: true,
        };
        Pretrained::with(hf, wire, prefix, suffix)
    }

    fn with(
        hf: tokenizers::Tokenizer,
        w: TokenizerWire,
        prefix: Vec<u32>,
        suffix: Vec<u32>,
    ) -> Result<Pretrained> {
        if let Some(top) = hf.get_vocab(true).values().max()
            && *top >= w.vocab_size
        {
            return Err(invalid(format!(
                "the tokenizer has token ids up to {top} but the model has {} embeddings",
                w.vocab_size
            )));
        }
        if w.pad_id >= w.vocab_size || w.eos_id >= w.vocab_size {
            return Err(invalid("the pad or eos token is outside the vocabulary"));
        }
        let special = hf
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, t)| t.special)
            .map(|(&id, _)| id)
            .chain([w.pad_id, w.eos_id])
            .collect();
        Ok(Pretrained {
            hf: Arc::new(hf),
            json: w.tokenizer.into(),
            labels: w.labels,
            vocab_size: w.vocab_size,
            pad: w.pad_id,
            eos: w.eos_id,
            add_special: w.add_special,
            special: Arc::new(special),
            prefix,
            suffix,
        })
    }

    pub(crate) fn from_wire(w: TokenizerWire) -> Result<Pretrained> {
        let hf = tokenizers::Tokenizer::from_bytes(w.tokenizer.as_bytes()).map_err(tok_error)?;
        let (prefix, suffix) = affixes(&hf)?;
        Pretrained::with(hf, w, prefix, suffix)
    }

    pub(crate) fn wire(&self) -> TokenizerWire {
        TokenizerWire {
            tokenizer: self.json.to_string(),
            labels: self.labels.clone(),
            vocab_size: self.vocab_size,
            pad_id: self.pad,
            eos_id: self.eos,
            add_special: self.add_special,
        }
    }

    /// The contents of its `tokenizer.json`.
    pub fn tokenizer_json(&self) -> &str {
        &self.json
    }

    pub(crate) fn retarget(&mut self, labels: Vec<String>, task: Task) {
        self.labels = labels;
        self.add_special = task != Task::CausalLm;
    }

    pub(crate) fn len(&self) -> usize {
        self.vocab_size as usize
    }

    pub(crate) fn pad_id(&self) -> u32 {
        self.pad
    }

    pub(crate) fn eos_id(&self) -> u32 {
        self.eos
    }

    pub(crate) fn is_special(&self, id: u32) -> bool {
        self.special.contains(&id)
    }

    fn ids(&self, text: &str, special: bool) -> Vec<u32> {
        // Encoding only fails on models that miss their own unknown token.
        self.hf
            .encode_fast(text, special)
            .map(|e| e.get_ids().to_vec())
            .unwrap_or_default()
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<u32> {
        self.ids(text, self.add_special)
    }

    /// Without special tokens around the text.
    pub(crate) fn encode_raw(&self, text: &str) -> Vec<u32> {
        self.ids(text, false)
    }

    /// Cuts an encoded text to `max` tokens, the special ones at its end kept.
    pub(crate) fn truncate(&self, ids: &mut Vec<u32>, max: usize) {
        if ids.len() <= max {
            return;
        }
        ids.truncate(max);
        if self.add_special && self.suffix.len() < max {
            ids.truncate(max - self.suffix.len());
            ids.extend_from_slice(&self.suffix);
        }
    }

    /// One token as a whole text.
    pub(crate) fn wrap(&self, id: u32) -> Vec<u32> {
        if !self.add_special {
            return vec![id];
        }
        let mut out = self.prefix.clone();
        out.push(id);
        out.extend_from_slice(&self.suffix);
        out
    }

    pub(crate) fn decode(&self, ids: &[u32]) -> String {
        self.hf.decode(ids, true).unwrap_or_default()
    }

    pub(crate) fn token(&self, id: u32) -> String {
        self.hf.id_to_token(id).unwrap_or_default()
    }
}

// ───────────────────────────── specs and heads ─────────────────────────────

/// Index of the first layer of the head: the pooling layer or the `LmHead`.
fn head_start(spec: &ArchitectureSpec) -> usize {
    spec.layers
        .iter()
        .position(|l| matches!(l, Layer::MeanPool | Layer::ClsPool | Layer::LmHead { .. }))
        .unwrap_or(spec.layers.len())
}

fn in_body(name: &str, head: usize) -> bool {
    if name == EMBEDDING {
        return true;
    }
    name.strip_prefix("layers.")
        .and_then(|r| r.split('.').next())
        .and_then(|i| i.parse::<usize>().ok())
        .is_some_and(|i| i < head)
}

/// The architecture a run of `task` starts with, out of a base's `specs`,
/// reading at most `max_len` tokens per text (512, or fewer if the base takes
/// fewer, when the task is not a language model).
pub fn spec_for(
    specs: &[ArchitectureSpec],
    task: Option<Task>,
    max_len: Option<u32>,
) -> Result<ArchitectureSpec> {
    let mut spec = match task {
        None => specs.first(),
        Some(t) => specs.iter().find(|s| s.task == t),
    }
    .cloned()
    .ok_or_else(|| {
        let can: Vec<&str> = specs
            .iter()
            .map(|s| crate::plan::task_name(s.task))
            .collect();
        invalid(format!(
            "this base cannot start a {} model; it can start: {}",
            task.map_or("", crate::plan::task_name),
            can.join(", ")
        ))
    })?;
    let limit = match &spec.input {
        Some(InputSpec::Tokens { max_len }) => *max_len,
        _ => DEFAULT_MAX_LEN,
    };
    let len = match max_len {
        Some(m) if m < 2 || m > limit => {
            return Err(invalid(format!(
                "max_len must be between 2 and the {limit} tokens the base takes"
            )));
        }
        Some(m) => m,
        None if spec.task == Task::CausalLm => limit,
        None => limit.min(DEFAULT_MAX_LEN),
    };
    spec.input = Some(InputSpec::Tokens { max_len: len });
    for l in &mut spec.layers {
        if let Layer::PositionalEmbedding { max_len } = l {
            *max_len = len.min(*max_len);
        }
    }
    Ok(spec)
}

/// The parent's architecture for `task`: its body, and the usual head of the
/// task (mean pooling and a Linear for a classifier, mean pooling and
/// L2 normalization for a sentence encoder). The parent's own architecture
/// when the task is its own.
pub fn spec_with_head(parent: &ArchitectureSpec, task: Task) -> Result<ArchitectureSpec> {
    if parent.task == task {
        return Ok(parent.clone());
    }
    let mut spec = parent.clone();
    spec.task = task;
    let head = head_start(parent);
    let pool = match parent.layers.get(head) {
        Some(Layer::ClsPool) => Layer::ClsPool,
        _ => Layer::MeanPool,
    };
    spec.layers.truncate(head);
    match task {
        Task::Classifier => spec
            .layers
            .extend([pool, Layer::Linear { out: 0, bias: true }]),
        Task::EmbeddingContrastive => spec.layers.extend([pool, Layer::L2Normalize]),
        _ => {
            return Err(invalid(
                "a new head is for classifiers and sentence encoders",
            ));
        }
    }
    Ok(spec)
}

/// Where the first weights of a run come from.
pub struct Source<'a> {
    pub spec: &'a ArchitectureSpec,
    pub weights: &'a Weights,
    /// Labels of its classifier, in the order of its outputs.
    pub labels: &'a [String],
    /// Whether the head may be reused where it fits.
    pub reuse_head: bool,
}

/// The first weights of a run of `spec` with tokenizer `tok` from `src`:
/// every tensor of the body copied (a positional table may be cut to fewer
/// positions), the tensors of the head copied when `src` allows it, trained
/// the same task and has them in the same shape, and the outputs of a
/// classifier only when both have the same labels (reordered as `tok` has
/// them). What is not copied is initialized with `seed`.
pub fn warm_start(
    src: &Source<'_>,
    spec: &ArchitectureSpec,
    tok: &Tokenizer,
    num_labels: Option<u32>,
    seed: u64,
) -> Result<Weights> {
    let fresh = init(spec, tok, num_labels, seed)?;
    let head = head_start(spec);
    if head_start(src.spec) != head {
        return Err(invalid(format!(
            "the architecture has {head} layers before its head; the pretrained one has {}",
            head_start(src.spec)
        )));
    }
    let same_task = src.reuse_head && src.spec.task == spec.task;
    let last = format!("layers.{}.", spec.layers.len() - 1);
    let rows: Option<Vec<usize>> = tok
        .labels()
        .iter()
        .map(|l| src.labels.iter().position(|s| s == l))
        .collect();
    let rows = rows.filter(|r| r.len() == src.labels.len());
    let mut out = Weights::new();
    for (name, shape, data) in fresh.iter() {
        let from = src.weights.get(name);
        let data = if in_body(name, head) {
            let Some((s, d)) = from else {
                return Err(invalid(format!(
                    "the pretrained weights lack tensor {name}"
                )));
            };
            let cut = positional(spec, name) && s.len() == 2 && s[1] == shape[1] && s[0] > shape[0];
            if s != shape && !cut {
                return Err(invalid(format!(
                    "tensor {name} has shape {s:?} in the pretrained weights; the architecture needs {shape:?}"
                )));
            }
            d[..numel(shape)].to_vec()
        } else {
            match from {
                Some((s, d)) if same_task && s == shape => {
                    if spec.task == Task::Classifier && name.starts_with(&last) {
                        let width = numel(&shape[1..]);
                        match &rows {
                            Some(rows) if rows.len() == shape[0] => rows
                                .iter()
                                .flat_map(|r| d[r * width..(r + 1) * width].iter().copied())
                                .collect(),
                            _ => data.to_vec(),
                        }
                    } else {
                        d.to_vec()
                    }
                }
                _ => data.to_vec(),
            }
        };
        out.insert(name, shape.to_vec(), data)?;
    }
    Ok(out)
}

/// Whether `name` is the table of a top-level `PositionalEmbedding`.
fn positional(spec: &ArchitectureSpec, name: &str) -> bool {
    spec.layers.iter().enumerate().any(|(i, l)| {
        matches!(l, Layer::PositionalEmbedding { .. }) && name == format!("layers.{i}.weight")
    })
}

// ───────────────────────────── import ─────────────────────────────

/// A model folder converted.
pub struct Imported {
    pub model_type: String,
    /// One per task it can start, the one it was trained for first.
    pub specs: Vec<ArchitectureSpec>,
    /// The tensors of `specs[0]`; its head may be missing.
    pub weights: Weights,
    pub tokenizer: Tokenizer,
    pub labels: Vec<String>,
    pub max_len: u32,
}

/// Reads the model folder `dir` (see the module docs).
pub fn import(dir: &Path, name: &str) -> Result<Imported> {
    let config = json_file(dir, "config.json")?;
    let model_type = config
        .get("model_type")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("config.json has no model_type"))?
        .to_string();
    if !MODEL_TYPES.contains(&model_type.as_str()) {
        return Err(invalid(format!(
            "models of type {model_type:?} cannot be imported; the supported types are {}",
            MODEL_TYPES.join(", ")
        )));
    }
    let cfg = Config(config);
    let tokenizer_path = dir.join("tokenizer.json");
    if !tokenizer_path.is_file() {
        return Err(invalid(format!(
            "{} has no tokenizer.json, the tokenizer format CavStudio reads",
            dir.display()
        )));
    }
    let hf = tokenizers::Tokenizer::from_file(&tokenizer_path).map_err(tok_error)?;
    let mut b = Builder {
        cfg: &cfg,
        src: read_tensors(dir)?,
        out: Weights::new(),
        cls_pooling: sentence_pooling(dir)?,
    };
    let arch = match model_type.as_str() {
        "modernbert" => b.modernbert()?,
        "llama" | "mistral" | "qwen2" | "qwen3" => b.decoder(&model_type)?,
        _ => b.bert(&model_type)?,
    };
    let (labels, mut weights) = (arch.labels.clone(), std::mem::take(&mut b.out));
    let specs = arch.specs(name);
    let vocab = weights.get(EMBEDDING).expect("always mapped").0[0];

    // Exactly the shapes the architecture asks for, the body complete.
    let outputs = if labels.is_empty() { 2 } else { labels.len() };
    let plan = crate::analyze::plan(&specs[0], vocab, Some(outputs as u32))
        .map_err(|e| invalid(e.join("; ")))?;
    let head = head_start(&specs[0]);
    let mut expected = BTreeMap::new();
    for t in crate::plan::tensors(&plan) {
        expected.insert(t.name.clone(), t.shape.clone());
    }
    for (name, shape) in &expected {
        match weights.get(name) {
            Some((s, _)) if s != shape.as_slice() => {
                return Err(invalid(format!(
                    "tensor {name} has shape {s:?}; config.json asks for {shape:?}"
                )));
            }
            None if in_body(name, head) => {
                return Err(invalid(format!("the weights lack tensor {name}")));
            }
            _ => {}
        }
    }
    weights = Weights::from_map(
        weights
            .map()
            .iter()
            .filter(|(n, _)| expected.contains_key(*n))
            .map(|(n, t)| (n.clone(), t.clone()))
            .collect(),
    );
    if !weights.all_finite() {
        return Err(invalid("the weights hold a value that is not finite"));
    }

    let special = SpecialTokens::read(dir, &cfg, &hf)?;
    let tokenizer =
        Tokenizer::Pretrained(Pretrained::new(hf, vocab as u32, special.pad, special.eos)?);
    Ok(Imported {
        model_type,
        specs,
        weights,
        tokenizer,
        labels,
        max_len: arch.max_len,
    })
}

fn json_file(dir: &Path, name: &str) -> Result<Value> {
    let bytes = std::fs::read(dir.join(name))
        .map_err(|e| invalid(format!("{}: {e}", dir.join(name).display())))?;
    serde_json::from_slice(&bytes).map_err(|e| invalid(format!("{name}: {e}")))
}

struct SpecialTokens {
    pad: Option<u32>,
    eos: Option<u32>,
}

impl SpecialTokens {
    /// From `config.json` (ids), else `tokenizer_config.json` (texts).
    fn read(dir: &Path, cfg: &Config, hf: &tokenizers::Tokenizer) -> Result<SpecialTokens> {
        let texts = if dir.join("tokenizer_config.json").is_file() {
            json_file(dir, "tokenizer_config.json")?
        } else {
            Value::Null
        };
        let id = |key: &str| {
            let v = cfg.0.get(format!("{key}_token_id"))?;
            v.as_u64()
                .or_else(|| v.as_array()?.first()?.as_u64())
                .map(|i| i as u32)
        };
        let text = |key: &str| {
            let v = texts.get(format!("{key}_token"))?;
            hf.token_to_id(v.as_str().or_else(|| v.get("content")?.as_str())?)
        };
        Ok(SpecialTokens {
            pad: id("pad").or_else(|| text("pad")),
            eos: id("eos")
                .or_else(|| text("eos"))
                .or_else(|| id("sep"))
                .or_else(|| text("sep")),
        })
    }
}

/// Pooling of a sentence-transformers model: `Some(true)` for the first
/// token, `Some(false)` for the mean, `None` when the folder is not one.
fn sentence_pooling(dir: &Path) -> Result<Option<bool>> {
    if !dir.join("1_Pooling/config.json").is_file() {
        return Ok(None);
    }
    let c = json_file(dir, "1_Pooling/config.json")?;
    Ok(Some(
        c.get("pooling_mode_cls_token") == Some(&Value::Bool(true)),
    ))
}

type Raw = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// Every float tensor of the folder's weights, as f32.
fn read_tensors(dir: &Path) -> Result<Raw> {
    let mut out = Raw::new();
    let index = dir.join("model.safetensors.index.json");
    let files: Vec<String> = if dir.join("model.safetensors").is_file() {
        vec!["model.safetensors".into()]
    } else if index.is_file() {
        let v = json_file(dir, "model.safetensors.index.json")?;
        let map = v
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("model.safetensors.index.json has no weight_map"))?;
        let names: BTreeSet<String> = map
            .values()
            .filter_map(|f| f.as_str().map(str::to_string))
            .collect();
        // Only files of this folder.
        if names.iter().any(|n| n.contains(['/', '\\']) || n == "..") {
            return Err(invalid("model.safetensors.index.json names other folders"));
        }
        names.into_iter().collect()
    } else if dir.join("pytorch_model.bin").is_file() {
        return read_pickle(&dir.join("pytorch_model.bin"));
    } else {
        return Err(invalid(format!(
            "{} has no model.safetensors, model.safetensors.index.json or pytorch_model.bin",
            dir.display()
        )));
    };
    for f in files {
        let bytes =
            std::fs::read(dir.join(&f)).map_err(|e| invalid(format!("reading {f}: {e}")))?;
        let st = SafeTensors::deserialize(&bytes)?;
        for (name, view) in st.tensors() {
            let raw = view.data();
            let data: Vec<f32> = match view.dtype() {
                Dtype::F32 => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
                Dtype::F16 => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::f16::from_le_bytes(*c).to_f32())
                    .collect(),
                Dtype::BF16 => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                    .collect(),
                Dtype::F64 => raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| f64::from_le_bytes(*c) as f32)
                    .collect(),
                // Position ids and other buffers; a quantized weight ends as
                // a missing tensor.
                _ => continue,
            };
            out.insert(name, (view.shape().to_vec(), data));
        }
    }
    Ok(out)
}

/// `pytorch_model.bin`, read as data: the pickle is interpreted for tensors
/// only and can run nothing.
fn read_pickle(path: &Path) -> Result<Raw> {
    let mut out = Raw::new();
    for (name, t) in candle_core::pickle::read_all(path)? {
        if t.dtype().is_float() {
            let data = t
                .to_dtype(candle_core::DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            out.insert(name, (t.dims().to_vec(), data));
        }
    }
    Ok(out)
}

struct Config(Value);

impl Config {
    fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key).filter(|v| !v.is_null())
    }

    fn int(&self, key: &str) -> Result<u32> {
        self.int_opt(key)
            .ok_or_else(|| invalid(format!("config.json has no {key}")))
    }

    fn int_opt(&self, key: &str) -> Option<u32> {
        self.get(key)?.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    fn num(&self, key: &str, default: f32) -> f32 {
        self.get(key)
            .and_then(Value::as_f64)
            .map_or(default, |v| v as f32)
    }

    fn flag(&self, key: &str, default: bool) -> bool {
        self.get(key).and_then(Value::as_bool).unwrap_or(default)
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    /// Fails when `key` is there with another value than `want`.
    fn only(&self, key: &str, want: &str) -> Result<()> {
        match self.text(key) {
            Some(v) if v != want => Err(invalid(format!(
                "{key} {v:?} is not supported (only {want:?})"
            ))),
            _ => Ok(()),
        }
    }

    /// Names of the outputs of a classifier, in order.
    fn labels(&self, n: usize) -> Vec<String> {
        let names = self.get("id2label").and_then(Value::as_object);
        (0..n)
            .map(|i| {
                names
                    .and_then(|m| m.get(&i.to_string())?.as_str().map(str::to_string))
                    .unwrap_or_else(|| format!("LABEL_{i}"))
            })
            .collect()
    }

    /// The RoPE base of `kind` (`None`: the only one of the model). Scaled
    /// variants are refused.
    fn rope(&self, kind: Option<&str>, key: &str, default: f32) -> Result<Rope> {
        let plain = |v: &Value| {
            let t = v.get("rope_type").or_else(|| v.get("type"));
            t.and_then(Value::as_str).is_none_or(|t| t == "default")
        };
        if let Some(s) = self.get("rope_scaling")
            && !plain(s)
        {
            return Err(invalid("scaled RoPE (rope_scaling) is not supported"));
        }
        let mut theta = self.num(key, default);
        if let Some(p) = self.get("rope_parameters") {
            let p = kind.and_then(|k| p.get(k)).unwrap_or(p);
            if !plain(p) {
                return Err(invalid("scaled RoPE (rope_parameters) is not supported"));
            }
            if let Some(t) = p.get("rope_theta").and_then(Value::as_f64) {
                theta = t as f32;
            }
        }
        Ok(Rope { theta })
    }
}

/// What a model is made of, before the head of a task is chosen.
struct Arch {
    /// From the `Embedding` to the last layer before the head.
    body: Vec<Layer>,
    /// The classifier's head (pooling to the last Linear).
    classifier: Vec<Layer>,
    /// Pooling of a sentence encoder.
    pool: Layer,
    lm_head: Option<Layer>,
    /// Trained as a sentence encoder.
    sentence: bool,
    labels: Vec<String>,
    max_len: u32,
}

impl Arch {
    fn specs(&self, name: &str) -> Vec<ArchitectureSpec> {
        let spec = |task: Task, head: Vec<Layer>| ArchitectureSpec {
            schema: 2,
            name: name.to_string(),
            task,
            input: Some(InputSpec::Tokens {
                max_len: self.max_len,
            }),
            layers: self.body.iter().cloned().chain(head).collect(),
        };
        let classifier = spec(Task::Classifier, self.classifier.clone());
        let encoder = spec(
            Task::EmbeddingContrastive,
            vec![self.pool.clone(), Layer::L2Normalize],
        );
        match &self.lm_head {
            Some(h) => vec![spec(Task::CausalLm, vec![h.clone()]), classifier, encoder],
            None if self.sentence => vec![encoder, classifier],
            None => vec![classifier, encoder],
        }
    }
}

struct Builder<'a> {
    cfg: &'a Config,
    src: Raw,
    out: Weights,
    cls_pooling: Option<bool>,
}

fn pool_layer(cls: bool) -> Layer {
    if cls { Layer::ClsPool } else { Layer::MeanPool }
}

fn norm(kind: NormKind, eps: f32) -> Layer {
    Layer::Norm { kind, eps }
}

/// `layer`, then a Dropout when `p > 0`.
fn dropped(layer: Layer, p: f32) -> Vec<Layer> {
    let mut v = vec![layer];
    if p > 0.0 {
        v.push(Layer::Dropout { p });
    }
    v
}

impl Builder<'_> {
    fn has(&self, name: &str) -> bool {
        self.src.contains_key(name)
    }

    fn take(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.src
            .remove(name)
            .ok_or_else(|| invalid(format!("the model's weights lack tensor {name}")))
    }

    /// Copies `{from}.weight` (and `.bias`, zeros of the same outputs when
    /// the model has none) to `{to}`.
    fn linear(&mut self, from: &str, to: &str, bias: bool) -> Result<()> {
        let (shape, data) = self.take(&format!("{from}.weight"))?;
        let outputs = shape[0];
        self.out.insert(format!("{to}.weight"), shape, data)?;
        if bias {
            let name = format!("{from}.bias");
            let b = if self.has(&name) {
                self.take(&name)?.1
            } else {
                vec![0.0; outputs]
            };
            self.out.insert(format!("{to}.bias"), vec![outputs], b)?;
        }
        Ok(())
    }

    /// Splits the rows of `from.weight` (and its bias) evenly over `to`.
    fn split(&mut self, from: &str, to: &[String], bias: bool) -> Result<()> {
        let mut parts = vec!["weight"];
        if bias {
            parts.push("bias");
        }
        for part in parts {
            let (mut shape, data) = self.take(&format!("{from}.{part}"))?;
            if shape[0] % to.len() != 0 {
                return Err(invalid(format!("tensor {from}.{part} has shape {shape:?}")));
            }
            shape[0] /= to.len();
            for (t, chunk) in to.iter().zip(data.chunks(numel(&shape).max(1))) {
                self.out
                    .insert(format!("{t}.{part}"), shape.clone(), chunk.to_vec())?;
            }
        }
        Ok(())
    }

    /// The prefix of the encoder's tensors: the one `probe` is found with.
    fn prefix(&self, candidates: &[&str], probe: &str) -> Result<String> {
        candidates
            .iter()
            .find(|p| self.has(&format!("{p}{probe}")))
            .map(|p| p.to_string())
            .ok_or_else(|| invalid(format!("the model's weights lack tensor {probe}")))
    }

    fn embedding(&mut self, name: &str) -> Result<Layer> {
        let (shape, data) = self.take(name)?;
        if shape.len() != 2 {
            return Err(invalid(format!("tensor {name} has shape {shape:?}")));
        }
        let dim = shape[1] as u32;
        self.out.insert(EMBEDDING, shape, data)?;
        Ok(Layer::Embedding {
            dim,
            scale_by_sqrt_dim: false,
        })
    }

    /// Labels of the classifier whose last Linear is `from`, copied to `to`.
    fn outputs(&mut self, from: &str, to: &str) -> Result<Vec<String>> {
        // One output is a score, not a classification.
        match self.src.get(&format!("{from}.weight")) {
            Some((s, _)) if s[0] >= 2 => {
                let n = s[0];
                self.linear(from, to, true)?;
                Ok(self.cfg.labels(n))
            }
            _ => Ok(Vec::new()),
        }
    }

    fn modernbert(&mut self) -> Result<Arch> {
        let cfg = self.cfg;
        cfg.only("hidden_activation", "gelu")?;
        cfg.only("classifier_activation", "gelu")?;
        let p = self.prefix(&["model.", ""], "embeddings.tok_embeddings.weight")?;
        let eps = cfg.num("norm_eps", 1e-5);
        let heads = cfg.int("num_attention_heads")?;
        let (abias, mbias) = (
            cfg.flag("attention_bias", false),
            cfg.flag("mlp_bias", false),
        );
        let mlp_drop = cfg.num("mlp_dropout", 0.0);
        let attention = |rope: Rope, half: Option<u32>| Layer::Attention {
            heads,
            kv_heads: heads,
            head_dim: None,
            causal: false,
            rope: Some(rope),
            qk_norm: false,
            bias: abias,
            window: half.map(|h| h + 1),
            window_ahead: half,
        };
        let global = attention(
            cfg.rope(Some("full_attention"), "global_rope_theta", 160_000.0)?,
            None,
        );
        let local = attention(
            cfg.rope(Some("sliding_attention"), "local_rope_theta", 10_000.0)?,
            Some(cfg.int_opt("local_attention").unwrap_or(128) / 2),
        );
        let every = cfg
            .int_opt("global_attn_every_n_layers")
            .unwrap_or(3)
            .max(1);
        let types = cfg.get("layer_types").and_then(Value::as_array).cloned();
        let ln = norm(NormKind::Layer, eps);

        let mut body = vec![self.embedding(&format!("{p}embeddings.tok_embeddings.weight"))?];
        self.linear(&format!("{p}embeddings.norm"), "layers.1", true)?;
        body.extend(dropped(ln.clone(), cfg.num("embedding_dropout", 0.0)));
        for i in 0..cfg.int("num_hidden_layers")? {
            let from = format!("{p}layers.{i}");
            let is_global = match &types {
                Some(t) => t.get(i as usize).and_then(Value::as_str) == Some("full_attention"),
                None => i % every == 0,
            };
            let at = body.len();
            // The first layer has no norm: the embeddings were just normalized.
            let mut inner = Vec::new();
            if self.has(&format!("{from}.attn_norm.weight")) {
                self.linear(
                    &format!("{from}.attn_norm"),
                    &format!("layers.{at}.0"),
                    true,
                )?;
                inner.push(ln.clone());
            }
            let a = format!("layers.{at}.{}", inner.len());
            self.split(
                &format!("{from}.attn.Wqkv"),
                &["q", "k", "v"].map(|x| format!("{a}.{x}")),
                abias,
            )?;
            self.linear(&format!("{from}.attn.Wo"), &format!("{a}.o"), abias)?;
            inner.push(if is_global {
                global.clone()
            } else {
                local.clone()
            });
            body.push(Layer::Residual { layers: inner });

            let at = body.len();
            self.linear(&format!("{from}.mlp_norm"), &format!("layers.{at}.0"), true)?;
            let m = format!("layers.{at}.1");
            self.split(
                &format!("{from}.mlp.Wi"),
                &["gate", "up"].map(|x| format!("{m}.{x}")),
                mbias,
            )?;
            self.linear(&format!("{from}.mlp.Wo"), &format!("{m}.down"), mbias)?;
            let mlp = Layer::Mlp {
                hidden: cfg.int("intermediate_size")?,
                activation: MlpActivation::GegluExact,
                bias: mbias,
            };
            body.push(Layer::Residual {
                layers: [vec![ln.clone()], dropped(mlp, mlp_drop)].concat(),
            });
        }
        self.linear(
            &format!("{p}final_norm"),
            &format!("layers.{}", body.len()),
            true,
        )?;
        body.push(ln.clone());

        // Pool, dense, gelu, norm, (dropout,) out.
        let head = body.len();
        let dim = cfg.int("hidden_size")?;
        let cls = cfg.text("classifier_pooling") != Some("mean");
        let dbias = cfg.flag("classifier_bias", false);
        let mut classifier = vec![
            pool_layer(cls),
            Layer::Linear {
                out: dim,
                bias: dbias,
            },
            Layer::Activation {
                function: Activation::Gelu,
            },
        ];
        classifier.extend(dropped(ln, cfg.num("classifier_dropout", 0.0)));
        if self.has("head.dense.weight") && self.has("head.norm.weight") {
            self.linear("head.dense", &format!("layers.{}", head + 1), dbias)?;
            self.linear("head.norm", &format!("layers.{}", head + 3), true)?;
        }
        let labels = self.outputs("classifier", &format!("layers.{}", head + classifier.len()))?;
        classifier.push(Layer::Linear { out: 0, bias: true });
        Ok(Arch {
            body,
            classifier,
            pool: pool_layer(self.cls_pooling.unwrap_or(false)),
            lm_head: None,
            sentence: self.cls_pooling.is_some(),
            labels,
            max_len: cfg.int("max_position_embeddings")?,
        })
    }

    /// BERT, and RoBERTa and its descendants (XLM-RoBERTa, CamemBERT).
    fn bert(&mut self, model_type: &str) -> Result<Arch> {
        let cfg = self.cfg;
        let roberta = model_type != "bert";
        cfg.only("position_embedding_type", "absolute")?;
        if cfg.flag("is_decoder", false) {
            return Err(invalid("a BERT decoder (is_decoder) is not supported"));
        }
        let activation = match cfg.text("hidden_act").unwrap_or("gelu") {
            "gelu" => MlpActivation::Gelu,
            "relu" => MlpActivation::Relu,
            "silu" | "swish" => MlpActivation::Silu,
            other => return Err(invalid(format!("hidden_act {other:?} is not supported"))),
        };
        let p = self.prefix(
            &["bert.", "roberta.", ""],
            "embeddings.word_embeddings.weight",
        )?;
        let eps = cfg.num("layer_norm_eps", 1e-12);
        let drop = cfg.num("hidden_dropout_prob", 0.1);
        let ln = norm(NormKind::Layer, eps);
        let mut body = vec![self.embedding(&format!("{p}embeddings.word_embeddings.weight"))?];

        // RoBERTa's positions start after its pad id. Every token is of type 0,
        // so that row is part of the positions.
        let (shape, table) = self.take(&format!("{p}embeddings.position_embeddings.weight"))?;
        let dim = shape[1];
        let first = if roberta {
            cfg.int_opt("pad_token_id").unwrap_or(1) as usize + 1
        } else {
            0
        };
        let positions = shape[0].saturating_sub(first);
        let mut table = table[(shape[0] - positions) * dim..].to_vec();
        let types = format!("{p}embeddings.token_type_embeddings.weight");
        if self.has(&types) {
            let (_, t) = self.take(&types)?;
            for row in table.chunks_mut(dim) {
                row.iter_mut().zip(&t).for_each(|(x, y)| *x += y);
            }
        }
        self.out
            .insert("layers.1.weight", vec![positions, dim], table)?;
        body.push(Layer::PositionalEmbedding {
            max_len: positions as u32,
        });
        self.linear(&format!("{p}embeddings.LayerNorm"), "layers.2", true)?;
        body.extend(dropped(ln.clone(), drop));

        let heads = cfg.int("num_attention_heads")?;
        let count = cfg.int("num_hidden_layers")?;
        let at = body.len();
        for i in 0..count {
            let from = format!("{p}encoder.layer.{i}");
            let to = format!("layers.{at}.{i}");
            for (a, b) in [
                ("attention.self.query", "0.0.q"),
                ("attention.self.key", "0.0.k"),
                ("attention.self.value", "0.0.v"),
                ("attention.output.dense", "0.0.o"),
                ("attention.output.LayerNorm", "1"),
                ("intermediate.dense", "2.0.up"),
                ("output.dense", "2.0.down"),
                ("output.LayerNorm", "3"),
            ] {
                self.linear(&format!("{from}.{a}"), &format!("{to}.{b}"), true)?;
            }
        }
        let attention = Layer::Attention {
            heads,
            kv_heads: heads,
            head_dim: None,
            causal: false,
            rope: None,
            qk_norm: false,
            bias: true,
            window: None,
            window_ahead: None,
        };
        let mlp = Layer::Mlp {
            hidden: cfg.int("intermediate_size")?,
            activation,
            bias: true,
        };
        body.push(Layer::Repeat {
            count,
            layers: vec![
                Layer::Residual {
                    layers: dropped(attention, drop),
                },
                ln.clone(),
                Layer::Residual {
                    layers: dropped(mlp, drop),
                },
                ln,
            ],
        });

        // First token, dense, tanh, dropout, out (RoBERTa drops before too).
        let head = body.len();
        let head_drop = cfg.num("classifier_dropout", drop);
        let mut classifier = vec![Layer::ClsPool];
        if roberta && head_drop > 0.0 {
            classifier.push(Layer::Dropout { p: head_drop });
        }
        let dense = if roberta {
            "classifier.dense".to_string()
        } else {
            format!("{p}pooler.dense")
        };
        if self.has(&format!("{dense}.weight")) {
            self.linear(&dense, &format!("layers.{}", head + classifier.len()), true)?;
        }
        classifier.push(Layer::Linear {
            out: dim as u32,
            bias: true,
        });
        classifier.extend(dropped(
            Layer::Activation {
                function: Activation::Tanh,
            },
            head_drop,
        ));
        let out = if roberta {
            "classifier.out_proj"
        } else {
            "classifier"
        };
        let labels = self.outputs(out, &format!("layers.{}", head + classifier.len()))?;
        classifier.push(Layer::Linear { out: 0, bias: true });
        Ok(Arch {
            body,
            classifier,
            pool: pool_layer(self.cls_pooling.unwrap_or(false)),
            lm_head: None,
            sentence: self.cls_pooling.is_some(),
            labels,
            max_len: positions as u32,
        })
    }

    /// Llama, Mistral, Qwen 2 and Qwen 3.
    fn decoder(&mut self, model_type: &str) -> Result<Arch> {
        let cfg = self.cfg;
        cfg.only("hidden_act", "silu")?;
        let p = self.prefix(&["model.", ""], "embed_tokens.weight")?;
        let eps = cfg.num("rms_norm_eps", 1e-6);
        let heads = cfg.int("num_attention_heads")?;
        let count = cfg.int("num_hidden_layers")?;
        let qk_norm = model_type == "qwen3";
        if qk_norm && (eps - 1e-6).abs() > 1e-9 {
            return Err(invalid(format!(
                "a qwen3 model with rms_norm_eps {eps} is not supported (only 1e-6)"
            )));
        }
        // Qwen 2 has biases in q, k and v; that of o starts at 0.
        let abias = model_type == "qwen2" || cfg.flag("attention_bias", false);
        let mbias = cfg.flag("mlp_bias", false);
        let sliding = match model_type {
            "mistral" => cfg.int_opt("sliding_window"),
            _ if cfg.flag("use_sliding_window", false) => {
                return Err(invalid("use_sliding_window is not supported"));
            }
            _ => None,
        };
        let mut body = vec![self.embedding(&format!("{p}embed_tokens.weight"))?];
        for i in 0..count {
            let from = format!("{p}layers.{i}");
            let to = format!("layers.1.{i}");
            self.linear(
                &format!("{from}.input_layernorm"),
                &format!("{to}.0.0"),
                false,
            )?;
            for x in ["q", "k", "v", "o"] {
                self.linear(
                    &format!("{from}.self_attn.{x}_proj"),
                    &format!("{to}.0.1.{x}"),
                    abias,
                )?;
            }
            if qk_norm {
                for x in ["q_norm", "k_norm"] {
                    self.linear(
                        &format!("{from}.self_attn.{x}"),
                        &format!("{to}.0.1.{x}"),
                        false,
                    )?;
                }
            }
            self.linear(
                &format!("{from}.post_attention_layernorm"),
                &format!("{to}.1.0"),
                false,
            )?;
            for x in ["gate", "up", "down"] {
                self.linear(
                    &format!("{from}.mlp.{x}_proj"),
                    &format!("{to}.1.1.{x}"),
                    mbias,
                )?;
            }
        }
        let rms = norm(NormKind::Rms, eps);
        body.push(Layer::Repeat {
            count,
            layers: vec![
                Layer::Residual {
                    layers: vec![
                        rms.clone(),
                        Layer::Attention {
                            heads,
                            kv_heads: cfg.int_opt("num_key_value_heads").unwrap_or(heads),
                            head_dim: cfg.int_opt("head_dim"),
                            causal: true,
                            rope: Some(cfg.rope(None, "rope_theta", 10_000.0)?),
                            qk_norm,
                            bias: abias,
                            window: sliding,
                            window_ahead: None,
                        },
                    ],
                },
                Layer::Residual {
                    layers: vec![
                        rms.clone(),
                        Layer::Mlp {
                            hidden: cfg.int("intermediate_size")?,
                            activation: MlpActivation::Swiglu,
                            bias: mbias,
                        },
                    ],
                },
            ],
        });
        self.linear(&format!("{p}norm"), "layers.2", false)?;
        body.push(rms);
        let tied = cfg.flag("tie_word_embeddings", false) || !self.has("lm_head.weight");
        if !tied {
            self.linear("lm_head", "layers.3", false)?;
        }
        Ok(Arch {
            body,
            classifier: vec![Layer::MeanPool, Layer::Linear { out: 0, bias: true }],
            pool: Layer::MeanPool,
            lm_head: Some(Layer::LmHead {
                tie_embeddings: tied,
            }),
            sentence: false,
            labels: Vec::new(),
            max_len: cfg
                .int("max_position_embeddings")?
                .min(crate::plan::MAX_POSITIONS),
        })
    }
}
