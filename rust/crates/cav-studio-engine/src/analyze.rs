//! Static analysis of an architecture: validity, parameters, shapes, cost.
//!
//! Formulas (per example; an SGNS example is one (center, context) pair with
//! its negatives, a contrastive example is one pair of texts, a classifier
//! example is one text):
//!
//! - **Parameters** are exact: `vocab × dim` per embedding table (SGNS has a
//!   second, context table of the same shape), `in × out (+ out)` per
//!   Linear, `2 × dim` per LayerNorm, 0 for the rest.
//! - **FLOPs** ≈ 6 × the parameters an example touches (2 forward, 4
//!   backward). SGNS touches `(2 + negatives) × dim` (one input row, one
//!   positive and `negatives` negative context rows). Pooled models touch
//!   [`ASSUMED_SEQ`] embedding rows plus every dense parameter (Linear and
//!   LayerNorm), twice for a contrastive pair.
//! - **Training memory** = 16 B per parameter (weights, gradients and the two
//!   AdamW moments in f32) plus, when a recipe is given, the activations of
//!   one whole `global_batch` (every layer output, kept for the backward
//!   pass, 2 × 4 B per value), and the `batch × batch` similarity matrix of
//!   a contrastive batch.

use cav_studio_proto::{
    Activation, Analysis, AnalyzeRequest, ArchitectureSpec, ContrastiveParams, Layer,
    LayerAnalysis, Recipe, SgnsParams, Task, defaults,
};

use crate::model::{CONTEXT, EMBEDDING, param_name};

/// Tokens per text assumed by the cost estimates of pooled models.
pub const ASSUMED_SEQ: u64 = 16;

/// Largest embedding or Linear width accepted.
pub const MAX_DIM: u32 = 65_536;

/// One layer as built: its parameter tensors and the width it outputs.
#[derive(Debug, Clone)]
pub(crate) struct PlannedLayer {
    pub kind: &'static str,
    pub params: Vec<(String, Vec<usize>)>,
    pub out: usize,
}

pub(crate) fn plan_params(plan: &[PlannedLayer]) -> u64 {
    plan.iter()
        .flat_map(|l| l.params.iter())
        .map(|(_, s)| s.iter().product::<usize>() as u64)
        .sum()
}

/// Structural rules of a spec, independent of the vocabulary. Empty = valid.
pub fn spec_errors(spec: &ArchitectureSpec) -> Vec<String> {
    let mut e = Vec::new();
    if spec.schema != 1 {
        e.push(format!(
            "schema {} is not supported (expected 1)",
            spec.schema
        ));
    }
    let layers = &spec.layers;
    match layers.first() {
        None => {
            e.push("the architecture has no layers".into());
            return e;
        }
        Some(Layer::Embedding { dim, .. }) => {
            if *dim == 0 || *dim > MAX_DIM {
                e.push(format!("layer 0: Embedding dim must be 1 to {MAX_DIM}"));
            }
        }
        Some(_) => e.push("layer 0 must be Embedding".into()),
    }
    match spec.task {
        Task::EmbeddingSgns => {
            if layers.len() != 1 {
                e.push(
                    "embedding_sgns takes exactly one Embedding layer (its context table is implicit)"
                        .into(),
                );
            }
        }
        Task::EmbeddingContrastive | Task::Classifier => {
            if layers.get(1) != Some(&Layer::MeanPool) {
                e.push("layer 1 must be MeanPool".into());
            }
            let last = layers.len() - 1;
            for (i, layer) in layers.iter().enumerate().skip(2) {
                match layer {
                    Layer::Embedding { .. } => {
                        e.push(format!("layer {i}: Embedding is only allowed as layer 0"))
                    }
                    Layer::MeanPool => {
                        e.push(format!("layer {i}: MeanPool is only allowed as layer 1"))
                    }
                    Layer::Linear { out, .. } => {
                        let labels_slot = spec.task == Task::Classifier && i == last;
                        if *out == 0 && !labels_slot {
                            e.push(format!(
                                "layer {i}: Linear out must be > 0 (0 means the number of labels, only in the last Linear of a classifier)"
                            ));
                        }
                        if *out > MAX_DIM {
                            e.push(format!("layer {i}: Linear out must be at most {MAX_DIM}"));
                        }
                    }
                    Layer::Dropout { p } => {
                        if !p.is_finite() || *p < 0.0 || *p >= 1.0 {
                            e.push(format!("layer {i}: Dropout p must be in [0, 1)"));
                        }
                    }
                    Layer::L2Normalize => {
                        if spec.task != Task::EmbeddingContrastive || i != last {
                            e.push(format!(
                                "layer {i}: L2Normalize is only allowed as the last layer of a sentence encoder"
                            ));
                        }
                    }
                    Layer::Activation { .. } | Layer::LayerNorm => {}
                    other => e.push(format!(
                        "layer {i}: {other:?} is not supported by this engine yet"
                    )),
                }
            }
            if spec.task == Task::Classifier
                && (layers.len() < 3 || !matches!(layers[last], Layer::Linear { .. }))
            {
                e.push(
                    "a classifier ends in a Linear layer (out = number of labels, or 0 for \"as many as the data has\")"
                        .into(),
                );
            }
        }
        other => e.push(format!("{other:?} is not supported by this engine yet")),
    }
    e
}

/// The layers as built for a vocabulary and a label count, or the reasons
/// they cannot be built.
pub(crate) fn plan(
    spec: &ArchitectureSpec,
    vocab_size: usize,
    num_labels: Option<u32>,
) -> std::result::Result<Vec<PlannedLayer>, Vec<String>> {
    let mut errors = spec_errors(spec);
    if vocab_size < 2 {
        errors.push("the vocabulary has no word besides <unk>".into());
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let last = spec.layers.len() - 1;
    let mut out = Vec::with_capacity(spec.layers.len() + 1);
    let mut width = 0usize;
    for (i, layer) in spec.layers.iter().enumerate() {
        let planned = match layer {
            Layer::Embedding { dim, .. } => {
                width = *dim as usize;
                PlannedLayer {
                    kind: "embedding",
                    params: vec![(EMBEDDING.into(), vec![vocab_size, width])],
                    out: width,
                }
            }
            Layer::MeanPool => PlannedLayer {
                kind: "mean_pool",
                params: vec![],
                out: width,
            },
            Layer::Linear { out: o, bias } => {
                let o = if *o == 0 && i == last {
                    match num_labels {
                        Some(n) if n >= 2 => n as usize,
                        Some(_) => return Err(vec!["a classifier needs at least 2 labels".into()]),
                        None => {
                            return Err(vec![
                                "num_labels is needed: the last Linear has out = 0".into(),
                            ]);
                        }
                    }
                } else {
                    if i == last
                        && spec.task == Task::Classifier
                        && let Some(n) = num_labels
                        && (*o as usize) < n as usize
                    {
                        return Err(vec![format!(
                            "the last Linear has out = {o} but the data has {n} labels"
                        )]);
                    }
                    *o as usize
                };
                let mut params = vec![(param_name(i, "weight"), vec![o, width])];
                if *bias {
                    params.push((param_name(i, "bias"), vec![o]));
                }
                width = o;
                PlannedLayer {
                    kind: "linear",
                    params,
                    out: o,
                }
            }
            Layer::Activation { .. } => PlannedLayer {
                kind: "activation",
                params: vec![],
                out: width,
            },
            Layer::LayerNorm => PlannedLayer {
                kind: "layer_norm",
                params: vec![
                    (param_name(i, "weight"), vec![width]),
                    (param_name(i, "bias"), vec![width]),
                ],
                out: width,
            },
            Layer::Dropout { .. } => PlannedLayer {
                kind: "dropout",
                params: vec![],
                out: width,
            },
            Layer::L2Normalize => PlannedLayer {
                kind: "l2_normalize",
                params: vec![],
                out: width,
            },
            _ => unreachable!("spec_errors rejects layers this engine cannot build"),
        };
        out.push(planned);
    }
    if spec.task == Task::EmbeddingSgns {
        out.push(PlannedLayer {
            kind: "context_embedding",
            params: vec![(CONTEXT.into(), vec![vocab_size, width])],
            out: width,
        });
    }
    Ok(out)
}

/// Recipe values that make training impossible. Empty = usable.
pub fn recipe_errors(task: Task, recipe: &Recipe) -> Vec<String> {
    let mut e = Vec::new();
    let pos = |x: f64| x.is_finite() && x > 0.0;
    if recipe.rounds == 0 {
        e.push("rounds must be at least 1".into());
    }
    if recipe.inner_steps == 0 {
        e.push("inner_steps must be at least 1".into());
    }
    if recipe.global_batch == 0 {
        e.push("global_batch must be at least 1".into());
    }
    if !pos(recipe.inner_lr) {
        e.push("inner_lr must be > 0".into());
    }
    if !recipe.weight_decay.is_finite() || recipe.weight_decay < 0.0 {
        e.push("weight_decay must be ≥ 0".into());
    }
    if !recipe.outer.lr.is_finite() || recipe.outer.lr < 0.0 {
        e.push("outer.lr must be ≥ 0".into());
    }
    if !(0.0..1.0).contains(&recipe.outer.momentum) {
        e.push("outer.momentum must be in [0, 1)".into());
    }
    if let cav_studio_proto::Schedule::Wsd { decay_fraction } = recipe.schedule
        && !(0.0..=1.0).contains(&decay_fraction)
    {
        e.push("schedule decay_fraction must be in [0, 1]".into());
    }
    match task {
        Task::EmbeddingSgns => {
            let s = sgns_params(recipe);
            if s.window == 0 {
                e.push("sgns.window must be at least 1".into());
            }
            if !s.subsample_t.is_finite() || s.subsample_t < 0.0 {
                e.push("sgns.subsample_t must be ≥ 0".into());
            }
        }
        Task::EmbeddingContrastive => {
            if !pos(temperature(recipe)) {
                e.push("contrastive.temperature must be > 0".into());
            }
            if recipe.global_batch < 2 {
                e.push("global_batch must be at least 2: in-batch InfoNCE needs negatives".into());
            }
        }
        Task::Classifier => {}
        _ => e.push(format!("{task:?} is not supported by this engine yet")),
    }
    e
}

/// The recipe's SGNS parameters, or the defaults.
pub(crate) fn sgns_params(recipe: &Recipe) -> SgnsParams {
    recipe.sgns.clone().unwrap_or_else(|| {
        defaults::recipe(Task::EmbeddingSgns)
            .sgns
            .expect("the SGNS default recipe has sgns")
    })
}

/// The recipe's InfoNCE temperature, or the default.
pub(crate) fn temperature(recipe: &Recipe) -> f64 {
    recipe
        .contrastive
        .clone()
        .or_else(|| defaults::recipe(Task::EmbeddingContrastive).contrastive)
        .map(|c: ContrastiveParams| c.temperature)
        .unwrap_or(0.05)
}

pub fn analyze(req: &AnalyzeRequest) -> Analysis {
    let spec = &req.spec;
    let vocab = req.vocab_size as usize;
    let mut warnings = spec_warnings(spec, req.vocab_size);
    let mut errors = Vec::new();
    if let Some(r) = &req.recipe {
        errors.extend(recipe_errors(spec.task, r));
        warnings.extend(recipe_warnings(spec.task, r));
    }
    let plan = match plan(spec, vocab, req.num_labels) {
        Ok(p) => p,
        Err(e) => {
            errors.splice(0..0, e);
            return Analysis {
                valid: false,
                errors,
                params: 0,
                layers: vec![],
                flops_per_example: 0,
                train_memory_bytes: 0,
                warnings,
                active_params: 0,
                kv_cache_bytes_per_token: None,
                suggested_tokens: None,
                trainable_with: vec![],
            };
        }
    };
    let params = plan_params(&plan);
    if let (Task::Classifier, Some(n), Some(PlannedLayer { out, .. })) =
        (spec.task, req.num_labels, plan.last())
        && *out > n as usize
    {
        warnings.push(format!(
                "the last Linear has out = {out} for {n} labels: the extra outputs are never trained toward"
            ));
    }
    let dim = plan[0].out as u64;
    let sequence = spec.task != Task::EmbeddingSgns;
    let layers: Vec<LayerAnalysis> = plan
        .iter()
        .enumerate()
        .map(|(i, l)| LayerAnalysis {
            index: i as u32,
            path: i.to_string(),
            depth: 0,
            kind: l.kind.to_string(),
            params: l
                .params
                .iter()
                .map(|(_, s)| s.iter().product::<usize>() as u64)
                .sum(),
            output_shape: if i == 0 && sequence {
                format!("[seq, {}]", l.out)
            } else {
                format!("[{}]", l.out)
            },
        })
        .collect();
    let (flops, activations_per_example) = match spec.task {
        Task::EmbeddingSgns => {
            let k = req
                .recipe
                .as_ref()
                .map(|r| sgns_params(r).negatives)
                .unwrap_or(5) as u64;
            let touched = (2 + k) * dim;
            (6 * touched, touched)
        }
        Task::EmbeddingContrastive | Task::Classifier => {
            let dense: u64 = plan
                .iter()
                .skip(1)
                .flat_map(|l| l.params.iter())
                .map(|(_, s)| s.iter().product::<usize>() as u64)
                .sum();
            let texts = if spec.task == Task::EmbeddingContrastive {
                2
            } else {
                1
            };
            let touched = ASSUMED_SEQ * dim + dense;
            let acts = ASSUMED_SEQ * dim + plan.iter().skip(1).map(|l| l.out as u64).sum::<u64>();
            (6 * touched * texts, acts * texts)
        }
        _ => unreachable!("spec_errors rejects tasks this engine cannot train"),
    };
    let mut memory = 16 * params;
    if let Some(r) = &req.recipe {
        let b = u64::from(r.global_batch);
        memory += b * activations_per_example * 4 * 2;
        if spec.task == Task::EmbeddingContrastive {
            memory += b * b * 4 * 2;
        }
    }
    if params > 200_000_000 {
        warnings.push(format!("{params} parameters is a lot for CPU training"));
    }
    let errors_empty = errors.is_empty();
    Analysis {
        valid: errors.is_empty(),
        errors,
        params,
        layers,
        flops_per_example: flops,
        train_memory_bytes: memory,
        warnings,
        active_params: params,
        kv_cache_bytes_per_token: None,
        suggested_tokens: None,
        trainable_with: if errors_empty {
            vec![cav_studio_proto::EngineKind::Native]
        } else {
            vec![]
        },
    }
}

fn spec_warnings(spec: &ArchitectureSpec, vocab_size: u32) -> Vec<String> {
    let mut w = Vec::new();
    if let Some(Layer::Embedding { dim, .. }) = spec.layers.first() {
        if vocab_size >= 2 && *dim > vocab_size {
            w.push(format!(
                "dim {dim} for a vocabulary of {vocab_size}: more dimensions than words rarely helps"
            ));
        }
        if *dim > 1024 {
            w.push(format!(
                "dim {dim} is large for word embeddings; 64–300 is usual"
            ));
        }
    }
    if vocab_size > 500_000 {
        w.push(format!(
            "a vocabulary of {vocab_size} words is large; raise min_count or lower max_size"
        ));
    }
    let mut prev_linear: Option<usize> = None;
    for (i, layer) in spec.layers.iter().enumerate() {
        match layer {
            Layer::Linear { .. } => {
                if let Some(j) = prev_linear {
                    w.push(format!(
                        "Linear {i} follows Linear {j} with no activation between them: the two collapse into one linear map"
                    ));
                }
                prev_linear = Some(i);
            }
            Layer::Activation { .. } => prev_linear = None,
            Layer::Dropout { p } if *p >= 0.5 => {
                w.push(format!("layer {i}: dropout {p} is high; 0.1–0.3 is usual"))
            }
            _ => {}
        }
        if i > 0
            && let (Layer::Activation { function: a }, Some(Layer::Activation { function: b })) =
                (layer, spec.layers.get(i - 1))
            && a == b
            && *a == Activation::Relu
        {
            w.push(format!("layer {i}: two ReLU in a row do the same as one"));
        }
    }
    if spec.task == Task::EmbeddingContrastive && spec.layers.last() != Some(&Layer::L2Normalize) {
        w.push(
            "no L2Normalize at the end: the InfoNCE temperature then scales raw dot products; normalized embeddings train more stably"
                .into(),
        );
    }
    w
}

fn recipe_warnings(task: Task, r: &Recipe) -> Vec<String> {
    let mut w = Vec::new();
    if r.inner_lr > 0.1 {
        w.push(format!(
            "inner_lr {} is high for AdamW; 0.001–0.03 is usual",
            r.inner_lr
        ));
    }
    if r.outer.lr > 1.0 {
        w.push(format!(
            "outer.lr {} > 1 extrapolates past the workers' average",
            r.outer.lr
        ));
    }
    match task {
        Task::EmbeddingSgns => {
            if r.sgns.is_none() {
                w.push(
                    "the recipe has no sgns parameters; window 5, negatives 5, t = 1e-4 are used"
                        .into(),
                );
            } else if sgns_params(r).negatives == 0 {
                w.push(
                    "sgns.negatives = 0: without negatives all embeddings drift together".into(),
                );
            }
        }
        Task::EmbeddingContrastive => {
            if r.contrastive.is_none() {
                w.push("the recipe has no contrastive parameters; temperature 0.05 is used".into());
            }
            if r.global_batch < 16 {
                w.push(format!(
                    "global_batch {} gives InfoNCE few negatives; 64 or more works better",
                    r.global_batch
                ));
            }
        }
        Task::Classifier => {}
        _ => {}
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::templates;

    fn req(spec: ArchitectureSpec, vocab: u32, labels: Option<u32>) -> AnalyzeRequest {
        AnalyzeRequest {
            spec,
            vocab_size: vocab,
            num_labels: labels,
            recipe: None,
        }
    }

    fn template(id: &str) -> ArchitectureSpec {
        templates::all()
            .into_iter()
            .find(|t| t.id == id)
            .unwrap()
            .spec
    }

    #[test]
    fn template_param_counts_are_exact() {
        let v = 1000u64;
        let a = analyze(&req(template("word2vec"), v as u32, None));
        assert!(a.valid, "{:?}", a.errors);
        assert_eq!(a.params, 2 * v * 64);
        assert_eq!(a.layers.len(), 2);
        assert_eq!(a.layers[1].kind, "context_embedding");
        assert_eq!(a.flops_per_example, 6 * (2 + 5) * 64);

        let a = analyze(&req(template("sentence-encoder"), v as u32, None));
        assert!(a.valid, "{:?}", a.errors);
        let expect = v * 128 + (128 * 128 + 128) + (128 * 128 + 128);
        assert_eq!(a.params, expect);
        let per_layer: Vec<u64> = a.layers.iter().map(|l| l.params).collect();
        assert_eq!(per_layer, [v * 128, 0, 16_512, 0, 16_512, 0]);
        assert_eq!(a.layers[0].output_shape, "[seq, 128]");
        assert_eq!(a.layers[5].output_shape, "[128]");
        assert_eq!(a.train_memory_bytes, 16 * expect);

        let a = analyze(&req(template("bow-classifier"), v as u32, Some(7)));
        assert!(a.valid, "{:?}", a.errors);
        assert_eq!(a.params, v * 64 + (64 * 64 + 64) + (7 * 64 + 7));
        assert_eq!(a.layers[4].output_shape, "[7]");
        assert_eq!(
            a.flops_per_example,
            6 * (16 * 64 + 64 * 64 + 64 + 7 * 64 + 7)
        );
    }

    #[test]
    fn invalid_specs_are_explained() {
        let mut s = template("bow-classifier");
        let a = analyze(&req(s.clone(), 100, None));
        assert!(!a.valid);
        assert!(a.errors[0].contains("num_labels"), "{:?}", a.errors);

        s.layers.swap(0, 1);
        let a = analyze(&req(s, 100, Some(3)));
        assert!(
            a.errors
                .iter()
                .any(|e| e.contains("layer 0 must be Embedding"))
        );

        let mut s = template("word2vec");
        s.layers.push(Layer::MeanPool);
        assert!(!analyze(&req(s, 100, None)).valid);

        let mut s = template("sentence-encoder");
        s.layers.insert(2, Layer::L2Normalize);
        s.layers.push(Layer::Dropout { p: 1.5 });
        let a = analyze(&req(s, 100, None));
        assert!(a.errors.iter().any(|e| e.contains("L2Normalize")));
        assert!(a.errors.iter().any(|e| e.contains("Dropout")));

        let a = analyze(&req(template("word2vec"), 1, None));
        assert!(!a.valid);
    }

    #[test]
    fn warnings_and_recipe_checks() {
        let mut s = template("sentence-encoder");
        s.layers = vec![
            Layer::Embedding {
                dim: 2048,
                scale_by_sqrt_dim: false,
            },
            Layer::MeanPool,
            Layer::Linear { out: 8, bias: true },
            Layer::Linear {
                out: 8,
                bias: false,
            },
        ];
        let mut r = defaults::recipe(Task::EmbeddingContrastive);
        r.inner_lr = 0.5;
        r.global_batch = 1;
        let a = analyze(&AnalyzeRequest {
            spec: s,
            vocab_size: 500,
            num_labels: None,
            recipe: Some(r),
        });
        assert!(!a.valid);
        assert!(a.errors.iter().any(|e| e.contains("global_batch")));
        let all = a.warnings.join("\n");
        assert!(all.contains("dim 2048 for a vocabulary of 500"), "{all}");
        assert!(all.contains("collapse"), "{all}");
        assert!(all.contains("L2Normalize"), "{all}");
        assert!(all.contains("inner_lr"), "{all}");
    }
}
