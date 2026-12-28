//! A toy engine: a quadratic model whose optimum is a fixed vector.
//!
//! It exists to test the scheduler and the DiLoCo coordinator quickly and
//! deterministically. Weights are `TOY_DIM` little-endian `f32`; the loss of
//! weights `w` is `½‖w − target‖²` with `target[k] = (k + 1) / TOY_DIM`. The
//! agent's toy trainer (`cav_studio_agent::toy`) uses the same format.

use std::collections::{BTreeMap, BTreeSet};

use cav_studio_engine::aggregate::Member;
use cav_studio_engine::model::Weights;
use cav_studio_proto::{
    Aggregation, Analysis, AnalyzeRequest, ArchitectureSpec, DatasetKind, DatasetOp, DatasetSource,
    DatasetStats, EngineKind, EvalReport, InferOp, InferResponse, InputSpec, Layer, LayerAnalysis,
    OuterOptimizer, Point2, Recipe, Scored, Task, Template, TemplateFamily, TextSplit,
    TokenizerKind, TokenizerSpec, VocabParams, defaults,
};
use serde_json::{Value, json};

use crate::engine::{
    DatasetRef, Engine, EngineError, EngineResult, JoinedStep, Lang, Materialized, MemberResult,
    MemberVerdict, OuterStep, VocabInfo, VocabRef, err,
};
use crate::util::mix64;

pub const TOY_DIM: usize = 16;

pub fn target(k: usize) -> f32 {
    (k as f32 + 1.0) / TOY_DIM as f32
}

pub fn encode(w: &[f32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn decode(b: &[u8]) -> EngineResult<Vec<f32>> {
    if b.len() != TOY_DIM * 4 {
        return err(format!(
            "toy weights must be {} bytes, got {}",
            TOY_DIM * 4,
            b.len()
        ));
    }
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

pub fn loss(w: &[f32]) -> f64 {
    w.iter()
        .enumerate()
        .map(|(k, x)| 0.5 * ((*x - target(k)) as f64).powi(2))
        .sum()
}

#[derive(Debug, Default, Clone)]
pub struct ToyEngine;

fn unit(seed: u64, i: u64) -> f64 {
    (mix64(seed ^ mix64(i)) >> 11) as f64 / (1u64 << 53) as f64
}

fn records_jsonl(records: &[(Value, bool)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (r, h) in records {
        out.extend_from_slice(json!({"r": r, "h": h}).to_string().as_bytes());
        out.push(b'\n');
    }
    out
}

fn parse_jsonl(b: &[u8]) -> EngineResult<Vec<(Value, bool)>> {
    let text = std::str::from_utf8(b).map_err(|e| crate::engine::EngineError(e.to_string()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Value =
                serde_json::from_str(l).map_err(|e| crate::engine::EngineError(e.to_string()))?;
            Ok((v["r"].clone(), v["h"].as_bool().unwrap_or(false)))
        })
        .collect()
}

fn text_of(r: &Value) -> String {
    match (r.get("text"), r.get("a"), r.get("b")) {
        (Some(t), _, _) => t.as_str().unwrap_or_default().to_string(),
        (None, Some(a), Some(b)) => {
            format!(
                "{} {}",
                a.as_str().unwrap_or_default(),
                b.as_str().unwrap_or_default()
            )
        }
        _ => String::new(),
    }
}

fn materialize(records: Vec<(Value, bool)>, categories: BTreeMap<String, String>) -> Materialized {
    let jsonl = records_jsonl(&records);
    let mut words = BTreeSet::new();
    let mut tokens = 0u64;
    for (r, _) in &records {
        for w in text_of(r).split_whitespace() {
            tokens += 1;
            words.insert(w.to_lowercase());
        }
    }
    let holdout = records.iter().filter(|(_, h)| *h).count() as u64;
    let stats = DatasetStats {
        records: records.len() as u64,
        train_records: records.len() as u64 - holdout,
        holdout_records: holdout,
        tokens,
        distinct_words: words.len() as u64,
        bytes: jsonl.len() as u64,
    };
    let version_id = format!("v_{}", &blake3::hash(&jsonl).to_hex()[..16]);
    Materialized {
        version_id,
        jsonl,
        categories,
        stats,
    }
}

/// Records of a text by `split`.
pub fn split_text(text: &str, split: TextSplit) -> Vec<String> {
    match split {
        TextSplit::Lines => text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(String::from)
            .collect(),
        TextSplit::Paragraphs => {
            let mut out = Vec::new();
            let mut cur: Vec<&str> = Vec::new();
            for l in text.lines() {
                if l.trim().is_empty() {
                    if !cur.is_empty() {
                        out.push(cur.join("\n"));
                        cur.clear();
                    }
                } else {
                    cur.push(l.trim());
                }
            }
            if !cur.is_empty() {
                out.push(cur.join("\n"));
            }
            out
        }
        TextSplit::Document => {
            let t = text.trim();
            if t.is_empty() {
                vec![]
            } else {
                vec![t.to_string()]
            }
        }
    }
}

fn jsonl_records(jsonl: &str) -> EngineResult<Vec<Value>> {
    let mut out = Vec::new();
    for l in jsonl.lines().filter(|l| !l.trim().is_empty()) {
        out.push(
            serde_json::from_str(l)
                .map_err(|e| crate::engine::EngineError(format!("bad JSONL: {e}")))?,
        );
    }
    Ok(out)
}

/// Engines a toy spec trains with: its name may restrict them
/// (`native_only`, `pytorch_only`, `design_only`).
fn toy_engines(spec: &ArchitectureSpec) -> Vec<EngineKind> {
    match spec.name.as_str() {
        "native_only" => vec![EngineKind::Native],
        "pytorch_only" => vec![EngineKind::Pytorch],
        "design_only" => vec![],
        _ => vec![EngineKind::Native, EngineKind::Pytorch],
    }
}

fn split(records: Vec<Value>, fraction: f64, seed: u64) -> Vec<(Value, bool)> {
    records
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let h = unit(seed ^ 0x5151, i as u64) < fraction;
            (r, h)
        })
        .collect()
}

impl Engine for ToyEngine {
    fn templates(&self, lang: Lang) -> Vec<Template> {
        let (toy, toy_lm) = match lang {
            Lang::En => ("Toy", "Toy language model"),
            Lang::Es => ("Juguete", "Modelo de lenguaje de juguete"),
        };
        vec![
            Template {
                id: "toy".into(),
                title: toy.into(),
                description: "Quadratic toy model for tests".into(),
                spec: toy_spec(),
                family: TemplateFamily::Embedding,
                tags: vec!["toy".into()],
                params: TOY_DIM as u64,
                reference_vocab: 0,
                trainable_with: vec![EngineKind::Native, EngineKind::Pytorch],
                dataset_kind: Some(DatasetKind::Text),
                presets: defaults::presets(Task::EmbeddingSgns),
            },
            Template {
                id: "toy_lm".into(),
                title: toy_lm.into(),
                description: "The toy model behind a causal LM spec".into(),
                spec: toy_lm_spec(),
                family: TemplateFamily::Llm,
                tags: vec!["toy".into(), "lm".into()],
                params: 2 * TOY_DIM as u64,
                reference_vocab: 4096,
                trainable_with: vec![EngineKind::Native, EngineKind::Pytorch],
                dataset_kind: Some(DatasetKind::Text),
                presets: defaults::presets(Task::CausalLm),
            },
        ]
    }

    fn analyze(&self, req: &AnalyzeRequest, lang: Lang) -> Analysis {
        let mut errors = Vec::new();
        if !matches!(req.spec.layers.first(), Some(Layer::Embedding { .. })) {
            errors.push(match lang {
                Lang::En => "the first layer must be an embedding".to_string(),
                Lang::Es => "la primera capa debe ser un embedding".to_string(),
            });
        }
        let valid = errors.is_empty();
        Analysis {
            valid,
            errors,
            params: if valid { TOY_DIM as u64 } else { 0 },
            layers: vec![LayerAnalysis {
                index: 0,
                path: "0".into(),
                depth: 0,
                kind: "embedding".into(),
                params: TOY_DIM as u64,
                output_shape: format!("[{TOY_DIM}]"),
            }],
            flops_per_example: 6 * TOY_DIM as u64,
            train_memory_bytes: 16 * TOY_DIM as u64,
            warnings: vec![],
            active_params: if valid { TOY_DIM as u64 } else { 0 },
            kv_cache_bytes_per_token: None,
            suggested_tokens: None,
            trainable_with: if valid {
                toy_engines(&req.spec)
            } else {
                vec![]
            },
        }
    }

    fn dataset_from_source(
        &self,
        kind: DatasetKind,
        source: &DatasetSource,
        holdout_fraction: f64,
        seed: u64,
    ) -> EngineResult<Materialized> {
        let (records, categories): (Vec<Value>, BTreeMap<String, String>) = match source {
            DatasetSource::Text { text, split } => (
                split_text(text, *split)
                    .into_iter()
                    .map(|t| json!({"text": t}))
                    .collect(),
                BTreeMap::new(),
            ),
            DatasetSource::Files { files, split } => {
                let mut out = Vec::new();
                for f in files {
                    if f.name.to_lowercase().ends_with(".jsonl") {
                        out.extend(jsonl_records(&f.text)?);
                    } else {
                        out.extend(
                            split_text(&f.text, *split)
                                .into_iter()
                                .map(|t| json!({"text": t})),
                        );
                    }
                }
                (out, BTreeMap::new())
            }
            DatasetSource::Jsonl { jsonl } => (jsonl_records(jsonl)?, BTreeMap::new()),
            DatasetSource::Synthetic {
                generator,
                records,
                seed,
            } => {
                if generator != "semantic_toy" {
                    return err(format!("unknown generator {generator}"));
                }
                let groups = [("cat", "animals"), ("dog", "animals"), ("red", "colors")];
                let recs = (0..*records)
                    .map(|i| {
                        let (w, _) = groups[(mix64(*seed ^ i as u64) % 3) as usize];
                        match kind {
                            DatasetKind::Text => json!({"text": format!("the {w} number {i}")}),
                            DatasetKind::Pairs => json!({"a": w, "b": format!("a {w}")}),
                            DatasetKind::Labeled => json!({"text": w, "label": w}),
                        }
                    })
                    .collect();
                let cats = groups
                    .iter()
                    .map(|(w, g)| (w.to_string(), g.to_string()))
                    .collect();
                (recs, cats)
            }
            _ => {
                return crate::engine::err(
                    "the toy engine reads text, files, jsonl and synthetic sources",
                );
            }
        };
        if records.is_empty() {
            return err("the dataset has no records");
        }
        Ok(materialize(
            split(records, holdout_fraction, seed),
            categories,
        ))
    }

    fn dataset_apply(&self, base: &DatasetRef, ops: &[DatasetOp]) -> EngineResult<Materialized> {
        let mut records = parse_jsonl(base.jsonl)?;
        for op in ops {
            match op {
                DatasetOp::Subsample { fraction, seed } => {
                    let mut i = 0u64;
                    records.retain(|_| {
                        i += 1;
                        unit(*seed, i) < *fraction
                    });
                }
                DatasetOp::Shuffle { seed } => {
                    let mut keyed: Vec<_> = records
                        .into_iter()
                        .enumerate()
                        .map(|(i, r)| (mix64(*seed ^ i as u64), r))
                        .collect();
                    keyed.sort_by_key(|(k, _)| *k);
                    records = keyed.into_iter().map(|(_, r)| r).collect();
                }
                DatasetOp::Holdout { fraction, seed } => {
                    records = split(
                        records.into_iter().map(|(r, _)| r).collect(),
                        *fraction,
                        *seed,
                    )
                }
                _ => {}
            }
        }
        if records.is_empty() {
            return err("no records left");
        }
        Ok(materialize(records, base.categories.clone()))
    }

    fn vocab_build(
        &self,
        _task: Task,
        data: &DatasetRef,
        tokenizer: &TokenizerSpec,
        params: &VocabParams,
    ) -> EngineResult<VocabInfo> {
        let records = parse_jsonl(data.jsonl)?;
        let train = records.iter().filter(|(_, h)| !*h).map(|(r, _)| r);
        let json = match tokenizer.kind {
            TokenizerKind::Word => {
                let mut words = BTreeSet::new();
                let mut labels = BTreeSet::new();
                for r in train {
                    words.extend(text_of(r).split_whitespace().map(|w| w.to_lowercase()));
                    if let Some(l) = r.get("label").and_then(|l| l.as_str()) {
                        labels.insert(l.to_string());
                    }
                }
                let mut tokens = vec!["<unk>".to_string()];
                tokens.extend(
                    words
                        .into_iter()
                        .take(params.max_size.saturating_sub(1) as usize),
                );
                json!({"tokens": tokens, "labels": labels})
            }
            TokenizerKind::Char => {
                let chars: BTreeSet<char> = train
                    .flat_map(|r| text_of(r).chars().collect::<Vec<_>>())
                    .collect();
                let mut tokens = vec!["<unk>".to_string()];
                tokens.extend(chars.into_iter().map(String::from));
                json!({"kind": "char", "tokens": tokens})
            }
            TokenizerKind::ByteBpe => {
                // A stand-in: the size asked for, trained on nothing.
                let corpus: usize = train.map(|r| text_of(r).len()).sum();
                json!({"kind": "byte_bpe", "size": tokenizer.vocab_size, "corpus_bytes": corpus})
            }
            TokenizerKind::Pretrained => return err("the toy engine has no pretrained bases"),
        };
        self.vocab_parse(json.to_string().as_bytes())
    }

    fn vocab_parse(&self, json: &[u8]) -> EngineResult<VocabInfo> {
        let v: Value = serde_json::from_slice(json)
            .map_err(|e| crate::engine::EngineError(format!("vocab: {e}")))?;
        let size = v["size"]
            .as_u64()
            .map(|s| s as usize)
            .or_else(|| v["tokens"].as_array().map(|a| a.len()))
            .unwrap_or(0) as u32;
        let labels = v["labels"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|l| l.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        Ok(VocabInfo {
            kind: TokenizerKind::Word,
            json: json.to_vec(),
            id: blake3::hash(json).to_hex().to_string(),
            size,
            labels,
        })
    }

    fn init_weights(
        &self,
        _spec: &ArchitectureSpec,
        _vocab: &VocabRef,
        _num_labels: Option<u32>,
        seed: u64,
    ) -> EngineResult<Vec<u8>> {
        let w: Vec<f32> = (0..TOY_DIM)
            .map(|k| (unit(seed, k as u64) * 2.0 - 1.0) as f32)
            .collect();
        Ok(encode(&w))
    }

    fn weights_signature(&self, weights: &[u8]) -> EngineResult<String> {
        let w = decode(weights)?;
        if w.iter().any(|x| !x.is_finite()) {
            return err("the weights hold a non-finite value");
        }
        Ok(format!("toy[{TOY_DIM}]"))
    }

    fn inner_lr(&self, recipe: &Recipe, round: u32) -> f64 {
        if recipe.warmup_rounds > 0 && round <= recipe.warmup_rounds {
            recipe.inner_lr * round as f64 / (recipe.warmup_rounds + 1) as f64
        } else {
            recipe.inner_lr
        }
    }

    fn outer_step(
        &self,
        global: &[u8],
        results: &[(&[u8], f64)],
        opt: &OuterOptimizer,
        state: Option<&[u8]>,
    ) -> EngineResult<OuterStep> {
        let mut theta = decode(global)?;
        let mut m = match state {
            Some(s) => decode(s)?,
            None => vec![0.0; TOY_DIM],
        };
        let mut delta = [0f64; TOY_DIM];
        for (w, weight) in results {
            let wi = decode(w)?;
            for k in 0..TOY_DIM {
                delta[k] += weight * (theta[k] - wi[k]) as f64;
            }
        }
        let norm = delta.iter().map(|d| d * d).sum::<f64>().sqrt();
        for k in 0..TOY_DIM {
            let mk = opt.momentum * m[k] as f64 + delta[k];
            m[k] = mk as f32;
            let step = if opt.nesterov {
                delta[k] + opt.momentum * mk
            } else {
                mk
            };
            theta[k] = (theta[k] as f64 - opt.lr * step) as f32;
        }
        Ok(OuterStep {
            weights: encode(&theta),
            state: encode(&m),
            update_norm: norm,
        })
    }

    fn join_step(
        &self,
        global: &[u8],
        results: &[MemberResult],
        agg: &Aggregation,
        opt: &OuterOptimizer,
        state: Option<&[u8]>,
    ) -> EngineResult<JoinedStep> {
        // The real rules over the toy's one vector.
        let as_weights = |b: &[u8]| {
            let mut w = Weights::new();
            if let Ok(v) = decode(b) {
                w.insert("toy", vec![TOY_DIM], v).expect("TOY_DIM values");
            }
            w
        };
        let members = results
            .iter()
            .map(|r| Member {
                id: r.node_id.to_string(),
                weights: as_weights(r.weights),
                examples: r.examples,
            })
            .collect();
        let joined = cav_studio_engine::aggregate::join(&as_weights(global), members, agg)
            .map_err(|e| EngineError(e.to_string()))?;
        let verdicts = joined
            .verdicts
            .iter()
            .map(|v| MemberVerdict {
                node_id: v.id.clone(),
                weight: v.weight,
                drift: v.drift,
                rejected: v.rejected,
            })
            .collect();
        if !joined.published() {
            return Ok(JoinedStep {
                step: None,
                verdicts,
            });
        }
        let blobs: Vec<(Vec<u8>, f64)> = joined
            .results
            .iter()
            .map(|(w, p)| (encode(w.get("toy").expect("the toy's tensor").1), *p))
            .collect();
        let pairs: Vec<(&[u8], f64)> = blobs.iter().map(|(b, p)| (b.as_slice(), *p)).collect();
        Ok(JoinedStep {
            step: Some(self.outer_step(global, &pairs, opt, state)?),
            verdicts,
        })
    }

    fn evaluate(
        &self,
        spec: &ArchitectureSpec,
        _recipe: &Recipe,
        _vocab: &VocabRef,
        data: &DatasetRef,
        weights: &[u8],
        round: u32,
    ) -> EngineResult<EvalReport> {
        let l = loss(&decode(weights)?);
        let lm = spec.task == Task::CausalLm;
        Ok(EvalReport {
            round,
            holdout_loss: l,
            neighbor_accuracy: (!lm && !data.categories.is_empty()).then_some(1.0 / (1.0 + l)),
            accuracy: None,
            f1: None,
            top_k: None,
            perplexity: lm.then(|| l.exp()),
        })
    }

    fn infer(
        &self,
        _spec: &ArchitectureSpec,
        _recipe: &Recipe,
        _vocab: &VocabRef,
        _data: &DatasetRef,
        weights: &[u8],
        op: &InferOp,
        round: u32,
    ) -> EngineResult<InferResponse> {
        let w = decode(weights)?;
        Ok(match op {
            InferOp::Neighbors { query, k } => InferResponse::Neighbors {
                round,
                items: (0..*k)
                    .map(|i| Scored {
                        item: format!("{query}{i}"),
                        score: 1.0 / (i + 1) as f64,
                    })
                    .collect(),
            },
            InferOp::Similarity { .. } => InferResponse::Similarity {
                round,
                score: 1.0 / (1.0 + loss(&w)),
            },
            InferOp::Project { limit, .. } => InferResponse::Project {
                round,
                points: (0..(*limit as usize).min(TOY_DIM / 2))
                    .map(|i| Point2 {
                        item: format!("w{i}"),
                        x: w[2 * i] as f64,
                        y: w[2 * i + 1] as f64,
                        category: None,
                    })
                    .collect(),
            },
            InferOp::Classify { .. } => InferResponse::Classify {
                round,
                labels: vec![],
            },
            InferOp::Generate {
                prompt, max_tokens, ..
            } => {
                let tokens = (*max_tokens).min(4);
                let words: Vec<String> = (0..tokens).map(|i| format!("w{i}")).collect();
                InferResponse::Generate {
                    round,
                    text: format!("{prompt} {}", words.join(" ")),
                    tokens,
                    tokens_per_sec: 1000.0,
                }
            }
            InferOp::Perplexity { text } => InferResponse::Perplexity {
                round,
                value: loss(&w).exp(),
                tokens: text.split_whitespace().count() as u32,
            },
        })
    }

    fn embeddings_tsv(
        &self,
        spec: &ArchitectureSpec,
        _vocab: &VocabRef,
        _categories: &BTreeMap<String, String>,
        weights: &[u8],
    ) -> EngineResult<Option<(String, String)>> {
        if spec.task != Task::EmbeddingSgns {
            return Ok(None);
        }
        let w = decode(weights)?;
        let row: Vec<String> = w.iter().map(|x| x.to_string()).collect();
        Ok(Some((format!("{}\n", row.join("\t")), "toy\n".into())))
    }
}

/// A causal LM spec the toy engine accepts (it trains the same toy weights).
pub fn toy_lm_spec() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 2,
        name: "toy_lm".into(),
        task: Task::CausalLm,
        input: Some(InputSpec::Tokens { max_len: 512 }),
        layers: vec![
            Layer::Embedding {
                dim: TOY_DIM as u32,
                scale_by_sqrt_dim: false,
            },
            Layer::PositionalEmbedding { max_len: 512 },
            Layer::LmHead {
                tie_embeddings: true,
            },
        ],
    }
}

pub fn toy_spec() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 1,
        name: "toy".into(),
        task: Task::EmbeddingSgns,
        input: None,
        layers: vec![Layer::Embedding {
            dim: TOY_DIM as u32,
            scale_by_sqrt_dim: false,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outer_step_with_one_member_lr1_no_momentum_is_plain_training() {
        let e = ToyEngine;
        let global = encode(&[1.0; TOY_DIM]);
        let local = encode(&[0.5; TOY_DIM]);
        let opt = OuterOptimizer {
            lr: 1.0,
            momentum: 0.0,
            nesterov: false,
        };
        let out = e.outer_step(&global, &[(&local, 1.0)], &opt, None).unwrap();
        assert_eq!(decode(&out.weights).unwrap(), vec![0.5; TOY_DIM]);
        assert!((out.update_norm - (0.25f64 * TOY_DIM as f64).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn outer_step_weights_members() {
        let e = ToyEngine;
        let global = encode(&[0.0; TOY_DIM]);
        let a = encode(&[1.0; TOY_DIM]);
        let b = encode(&[3.0; TOY_DIM]);
        let opt = OuterOptimizer {
            lr: 1.0,
            momentum: 0.0,
            nesterov: false,
        };
        let out = e
            .outer_step(&global, &[(&a, 0.75), (&b, 0.25)], &opt, None)
            .unwrap();
        // θ − Σ wᵢ (θ − θᵢ) = 0.75·1 + 0.25·3 = 1.5
        assert_eq!(decode(&out.weights).unwrap(), vec![1.5; TOY_DIM]);
    }

    #[test]
    fn nesterov_momentum_accumulates() {
        let e = ToyEngine;
        let opt = OuterOptimizer {
            lr: 0.5,
            momentum: 0.9,
            nesterov: true,
        };
        let global = encode(&[1.0; TOY_DIM]);
        let local = encode(&[0.0; TOY_DIM]);
        let s1 = e.outer_step(&global, &[(&local, 1.0)], &opt, None).unwrap();
        // Δ = 1, m = 1, step = 1 + 0.9 = 1.9, θ = 1 − 0.95 = 0.05
        assert!((decode(&s1.weights).unwrap()[0] - 0.05).abs() < 1e-6);
        assert_eq!(decode(&s1.state).unwrap()[0], 1.0);
    }
}
