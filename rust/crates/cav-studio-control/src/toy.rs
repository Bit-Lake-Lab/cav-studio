//! A toy engine: a quadratic model whose optimum is a fixed vector.
//!
//! It exists to test the scheduler and the DiLoCo coordinator quickly and
//! deterministically. Weights are `TOY_DIM` little-endian `f32`; the loss of
//! weights `w` is `½‖w − target‖²` with `target[k] = (k + 1) / TOY_DIM`. The
//! agent's toy trainer (`cav_studio_agent::toy`) uses the same format.

use std::collections::{BTreeMap, BTreeSet};

use cav_studio_proto::{
    Analysis, AnalyzeRequest, ArchitectureSpec, DatasetKind, DatasetOp, DatasetSource,
    DatasetStats, EvalReport, InferOp, InferResponse, Layer, LayerAnalysis, OuterOptimizer, Point2,
    Recipe, Scored, Task, Template, VocabParams, defaults,
};
use serde_json::{Value, json};

use crate::engine::{
    DatasetRef, Engine, EngineResult, Materialized, OuterStep, VocabInfo, VocabRef, err,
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
    fn templates(&self) -> Vec<Template> {
        vec![Template {
            id: "toy".into(),
            title: "Toy".into(),
            description: "Quadratic toy model for tests".into(),
            spec: toy_spec(),
            family: cav_studio_proto::TemplateFamily::Embedding,
            tags: vec![],
            params: TOY_DIM as u64,
            reference_vocab: 0,
            trainable_with: vec![cav_studio_proto::EngineKind::Native],
            dataset_kind: Some(DatasetKind::Text),
            presets: defaults::presets(Task::EmbeddingSgns),
        }]
    }

    fn analyze(&self, req: &AnalyzeRequest) -> Analysis {
        let mut errors = Vec::new();
        if !matches!(req.spec.layers.first(), Some(Layer::Embedding { .. })) {
            errors.push("the first layer must be an embedding".to_string());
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
            trainable_with: vec![cav_studio_proto::EngineKind::Native],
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
            DatasetSource::Text { text, .. } => (
                text.lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| json!({"text": l.trim()}))
                    .collect(),
                BTreeMap::new(),
            ),
            DatasetSource::Jsonl { jsonl } => {
                let mut out = Vec::new();
                for l in jsonl.lines().filter(|l| !l.trim().is_empty()) {
                    out.push(
                        serde_json::from_str(l)
                            .map_err(|e| crate::engine::EngineError(format!("bad JSONL: {e}")))?,
                    );
                }
                (out, BTreeMap::new())
            }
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
                    "the toy engine reads text, jsonl and synthetic sources",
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

    fn vocab_build(&self, data: &DatasetRef, params: &VocabParams) -> EngineResult<VocabInfo> {
        let records = parse_jsonl(data.jsonl)?;
        let mut words = BTreeSet::new();
        let mut labels = BTreeSet::new();
        for (r, h) in &records {
            if !*h {
                words.extend(text_of(r).split_whitespace().map(|w| w.to_lowercase()));
                if let Some(l) = r.get("label").and_then(|l| l.as_str()) {
                    labels.insert(l.to_string());
                }
            }
        }
        let mut tokens = vec!["<unk>".to_string()];
        tokens.extend(
            words
                .into_iter()
                .take(params.max_size.saturating_sub(1) as usize),
        );
        let json = json!({"tokens": tokens, "labels": labels})
            .to_string()
            .into_bytes();
        self.vocab_parse(&json)
    }

    fn vocab_parse(&self, json: &[u8]) -> EngineResult<VocabInfo> {
        let v: Value = serde_json::from_slice(json)
            .map_err(|e| crate::engine::EngineError(format!("vocab: {e}")))?;
        let size = v["tokens"].as_array().map(|a| a.len()).unwrap_or(0) as u32;
        let labels = v["labels"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|l| l.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        Ok(VocabInfo {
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

    fn evaluate(
        &self,
        _spec: &ArchitectureSpec,
        _recipe: &Recipe,
        _vocab: &VocabRef,
        data: &DatasetRef,
        weights: &[u8],
        round: u32,
    ) -> EngineResult<EvalReport> {
        let l = loss(&decode(weights)?);
        Ok(EvalReport {
            round,
            holdout_loss: l,
            neighbor_accuracy: (!data.categories.is_empty()).then(|| 1.0 / (1.0 + l)),
            accuracy: None,
            perplexity: None,
        })
    }

    fn infer(
        &self,
        _spec: &ArchitectureSpec,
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
            _ => return crate::engine::err("the toy engine has no language model"),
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
