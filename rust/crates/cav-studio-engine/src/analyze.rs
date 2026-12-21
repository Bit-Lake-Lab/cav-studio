//! Static analysis of an architecture: validity, parameters, shapes, cost.
//!
//! Formulas (per example; an SGNS example is one (center, context) pair with
//! its negatives, a contrastive example is one pair of texts, a classifier
//! example is one text, a language-model "example" is one token):
//!
//! - **Parameters** are exact (see `plan`): `vocab × dim` per embedding
//!   table (SGNS has a second, context table of the same shape), `in × out
//!   (+ out)` per Linear, `2 × dim` per LayerNorm, the tensors of the
//!   contract for the other token layers, and the documented formulas for
//!   image and audio layers. `active_params` leaves out the experts a token
//!   is not routed to (a `Moe` counts its router, `top_k` experts and its
//!   shared experts).
//! - **FLOPs** ≈ 6 × the parameters an example touches (2 forward, 4
//!   backward). SGNS touches `(2 + negatives) × dim`. Pooled models touch
//!   [`ASSUMED_SEQ`] embedding rows, the active parameters of the sequence
//!   layers once per token, every parameter after the pooling once, and
//!   `2 · S² · H·hd` per attention layer; twice for a contrastive pair. A
//!   language model: `6 × active params + 12 · Σ_attention S·H·hd` per token
//!   (`S` = `recipe.lm.seq_len`, else the input's `max_len`, else 256; the
//!   window when shorter). Image and audio models: 6 × their multiply-adds.
//! - **Training memory** = 16 B per parameter (weights, gradients and the two
//!   AdamW moments in f32) plus, when a recipe is given, the activations of
//!   one whole `global_batch` (every layer output and the tensors inside
//!   attention, MLP, MoE, SSM and recurrent layers, the attention scores and
//!   the logits, kept for the backward pass, 2 × 4 B per value), and the
//!   `batch × batch` similarity matrix of a contrastive batch.
//! - **KV cache** (language models): `2 · KV · hd` values per attention layer
//!   and token, in f16.

use cav_studio_proto::{
    Activation, Analysis, AnalyzeRequest, ArchitectureSpec, ContrastiveParams, EngineKind, Layer,
    LayerAnalysis, Recipe, SgnsParams, Task, TokenizerKind, defaults,
};

use crate::Lang;
use crate::plan::{PNode, Planned, Sh, plan_spec};

pub use crate::plan::MAX_DIM;

/// Tokens per text assumed by the cost estimates of pooled models.
pub const ASSUMED_SEQ: u64 = 16;
/// Sequence length assumed by the cost of a language model without a recipe
/// or an input `max_len`.
pub const ASSUMED_LM_SEQ: u64 = 256;
/// Longest training window accepted.
pub const MAX_SEQ_LEN: u32 = 16_384;

/// The layers as built for a vocabulary and a label count, or the reasons
/// (in English) they cannot be built.
pub(crate) fn plan(
    spec: &ArchitectureSpec,
    vocab_size: usize,
    num_labels: Option<u32>,
) -> std::result::Result<Vec<PNode>, Vec<String>> {
    let p = plan_spec(spec, vocab_size, num_labels, false, Lang::En);
    if p.errors.is_empty() {
        Ok(p.nodes)
    } else {
        Err(p.errors)
    }
}

pub(crate) fn plan_params(nodes: &[PNode]) -> u64 {
    nodes.iter().map(PNode::params).sum()
}

/// Structural rules of a spec, independent of the vocabulary and the
/// labels, in English. Empty = valid.
pub fn spec_errors(spec: &ArchitectureSpec) -> Vec<String> {
    spec_errors_in(spec, Lang::En)
}

pub fn spec_errors_in(spec: &ArchitectureSpec, lang: Lang) -> Vec<String> {
    plan_spec(spec, 1000, None, true, lang).errors
}

/// The training windows of a `causal_lm` recipe.
pub(crate) fn seq_len(recipe: &Recipe) -> Option<usize> {
    recipe.lm.as_ref().map(|l| l.seq_len as usize)
}

/// Recipe values that make training impossible, in English. Empty = usable.
pub fn recipe_errors(task: Task, recipe: &Recipe) -> Vec<String> {
    recipe_errors_in(task, recipe, Lang::En)
}

pub fn recipe_errors_in(task: Task, recipe: &Recipe, lang: Lang) -> Vec<String> {
    let mut e = Vec::new();
    let mut push = |en: String, es: String| e.push(lang.t(en, es));
    let pos = |x: f64| x.is_finite() && x > 0.0;
    if recipe.rounds == 0 {
        push(
            "rounds must be at least 1".into(),
            "rounds debe ser al menos 1".into(),
        );
    }
    if recipe.inner_steps == 0 {
        push(
            "inner_steps must be at least 1".into(),
            "inner_steps debe ser al menos 1".into(),
        );
    }
    if recipe.global_batch == 0 {
        push(
            "global_batch must be at least 1".into(),
            "global_batch debe ser al menos 1".into(),
        );
    }
    if !pos(recipe.inner_lr) {
        push(
            "inner_lr must be > 0".into(),
            "inner_lr debe ser > 0".into(),
        );
    }
    if !recipe.weight_decay.is_finite() || recipe.weight_decay < 0.0 {
        push(
            "weight_decay must be ≥ 0".into(),
            "weight_decay debe ser ≥ 0".into(),
        );
    }
    if !recipe.grad_clip.is_finite() || recipe.grad_clip < 0.0 {
        push(
            "grad_clip must be ≥ 0 (0 turns clipping off)".into(),
            "grad_clip debe ser ≥ 0 (0 desactiva el recorte)".into(),
        );
    }
    if !recipe.outer.lr.is_finite() || recipe.outer.lr < 0.0 {
        push(
            "outer.lr must be ≥ 0".into(),
            "outer.lr debe ser ≥ 0".into(),
        );
    }
    if !(0.0..1.0).contains(&recipe.outer.momentum) {
        push(
            "outer.momentum must be in [0, 1)".into(),
            "outer.momentum debe estar en [0, 1)".into(),
        );
    }
    if let cav_studio_proto::Schedule::Wsd { decay_fraction } = recipe.schedule
        && !(0.0..=1.0).contains(&decay_fraction)
    {
        push(
            "schedule decay_fraction must be in [0, 1]".into(),
            "el decay_fraction del schedule debe estar en [0, 1]".into(),
        );
    }
    if recipe.tokenizer.kind == TokenizerKind::ByteBpe
        && !(258..=1_048_576).contains(&recipe.tokenizer.vocab_size)
    {
        push(
            "a byte-level BPE tokenizer needs vocab_size 258 to 1,048,576".into(),
            "un tokenizador BPE de bytes necesita un vocab_size de 258 a 1.048.576".into(),
        );
    }
    match task {
        Task::EmbeddingSgns => {
            let s = sgns_params(recipe);
            if s.window == 0 {
                push(
                    "sgns.window must be at least 1".into(),
                    "sgns.window debe ser al menos 1".into(),
                );
            }
            if !s.subsample_t.is_finite() || s.subsample_t < 0.0 {
                push(
                    "sgns.subsample_t must be ≥ 0".into(),
                    "sgns.subsample_t debe ser ≥ 0".into(),
                );
            }
        }
        Task::EmbeddingContrastive => {
            if !pos(temperature(recipe)) {
                push(
                    "contrastive.temperature must be > 0".into(),
                    "contrastive.temperature debe ser > 0".into(),
                );
            }
            if recipe.global_batch < 2 {
                push(
                    "global_batch must be at least 2: in-batch InfoNCE needs negatives".into(),
                    "global_batch debe ser al menos 2: InfoNCE dentro del lote necesita negativos"
                        .into(),
                );
            }
        }
        Task::CausalLm => match &recipe.lm {
            None => push(
                "a language model needs recipe.lm (its seq_len)".into(),
                "un modelo de lenguaje necesita recipe.lm (su seq_len)".into(),
            ),
            Some(l) if l.seq_len == 0 || l.seq_len > MAX_SEQ_LEN => push(
                format!("lm.seq_len must be 1 to {MAX_SEQ_LEN}"),
                format!("lm.seq_len debe ir de 1 a {MAX_SEQ_LEN}"),
            ),
            Some(_) => {}
        },
        _ => {}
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

pub(crate) fn token_input(task: Task) -> bool {
    matches!(
        task,
        Task::EmbeddingSgns | Task::EmbeddingContrastive | Task::Classifier | Task::CausalLm
    )
}

/// The analysis of `req`, its errors and warnings in `lang`.
pub fn analyze(req: &AnalyzeRequest, lang: Lang) -> Analysis {
    let spec = &req.spec;
    let vocab = req.vocab_size as usize;
    let planned = plan_spec(spec, vocab, req.num_labels, false, lang);
    let mut warnings = spec_warnings(spec, req.vocab_size, lang);
    let mut errors = Vec::new();
    if let Some(r) = &req.recipe {
        errors.extend(recipe_errors_in(spec.task, r, lang));
        warnings.extend(recipe_warnings(spec.task, r, lang));
    }
    if !planned.errors.is_empty() {
        errors.splice(0..0, planned.errors);
        return Analysis {
            valid: false,
            errors,
            params: 0,
            active_params: 0,
            layers: vec![],
            flops_per_example: 0,
            train_memory_bytes: 0,
            kv_cache_bytes_per_token: None,
            suggested_tokens: None,
            trainable_with: vec![],
            warnings,
        };
    }
    let nodes = &planned.nodes;
    let params = plan_params(nodes);
    let active: u64 = nodes.iter().map(PNode::active).sum();
    plan_warnings(spec, &planned, req, lang, &mut warnings, &mut errors);
    let mut layers = Vec::new();
    for n in nodes {
        rows(n, &mut layers);
    }
    let (flops, acts) = cost(spec, &planned, req);
    let mut memory = 16 * params;
    if let Some(r) = &req.recipe {
        let b = u64::from(r.global_batch);
        memory += b * acts * 4 * 2;
        if spec.task == Task::EmbeddingContrastive {
            memory += b * b * 4 * 2;
        }
    }
    if params > 200_000_000 {
        warnings.push(lang.t(
            format!("{params} parameters is a lot for CPU training"),
            format!("{params} parámetros son muchos para entrenar en CPU"),
        ));
    }
    let lm = spec.task == Task::CausalLm;
    let mut kv = 0;
    for n in nodes {
        n.walk(&mut |p| kv += p.attn.map_or(0, |a| a.kv));
    }
    Analysis {
        valid: errors.is_empty(),
        errors,
        params,
        active_params: active,
        layers,
        flops_per_example: flops,
        train_memory_bytes: memory,
        kv_cache_bytes_per_token: lm.then_some(kv * 2),
        suggested_tokens: lm.then_some(20 * params),
        trainable_with: if token_input(spec.task) {
            vec![EngineKind::Native, EngineKind::Pytorch]
        } else {
            vec![]
        },
        warnings,
    }
}

/// One row per layer; repetitions after the first are summarized in their
/// `Repeat` row.
fn rows(n: &PNode, out: &mut Vec<LayerAnalysis>) {
    out.push(LayerAnalysis {
        index: out.len() as u32,
        path: n.path.clone(),
        depth: n.depth,
        kind: n.kind.to_string(),
        params: n.params(),
        output_shape: n.out.show(),
    });
    for c in &n.children {
        rows(c, out);
    }
}

/// FLOPs per example (per token for language models) and activation values
/// per example kept for the backward pass.
fn cost(spec: &ArchitectureSpec, p: &Planned, req: &AnalyzeRequest) -> (u64, u64) {
    let nodes = &p.nodes;
    let dim = p.dim.unwrap_or(0) as u64;
    let leaf = |n: &&&PNode| n.kind != "repeat";
    match spec.task {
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
            let s = ASSUMED_SEQ;
            let pool = nodes.iter().position(|n| n.kind == "mean_pool");
            let (mut seq_active, mut post_active) = (0u64, 0u64);
            let (mut seq_acts, mut post_acts, mut attn_flops, mut attn_acts) = (0u64, 0, 0, 0);
            for (i, n) in nodes.iter().enumerate().skip(1) {
                let before = pool.is_none_or(|p| i < p);
                let mut sub: Vec<&PNode> = Vec::new();
                n.walk(&mut |x| sub.push(x));
                for x in sub.iter().filter(leaf) {
                    let a = if x.kind == "positional_embedding" {
                        dim
                    } else {
                        x.own_params() - x.inactive
                    };
                    let (per_pos, per_ex) = x.out.numel();
                    if before {
                        seq_active += a;
                        seq_acts += per_pos + x.inner;
                    } else {
                        post_active += a;
                        post_acts += per_ex;
                    }
                    if let Some(at) = x.attn {
                        attn_flops += 2 * s * s * at.width;
                        attn_acts += at.heads * s * s;
                    }
                }
            }
            let texts = if spec.task == Task::EmbeddingContrastive {
                2
            } else {
                1
            };
            let touched = s * dim + s * seq_active + post_active + attn_flops;
            let acts = s * dim + s * seq_acts + post_acts + attn_acts;
            (6 * touched * texts, acts * texts)
        }
        Task::CausalLm => {
            let s = req
                .recipe
                .as_ref()
                .and_then(seq_len)
                .map(|x| x as u64)
                .or(p.max_positions.map(|x| x as u64))
                .unwrap_or(ASSUMED_LM_SEQ);
            let active: u64 = nodes.iter().map(PNode::active).sum();
            let (mut attn, mut acts, mut scores) = (0u64, dim, 0u64);
            for n in nodes.iter().skip(1) {
                let mut sub: Vec<&PNode> = Vec::new();
                n.walk(&mut |x| sub.push(x));
                for x in sub.iter().filter(leaf) {
                    acts += x.out.numel().0 + x.inner;
                    if let Some(a) = x.attn {
                        let eff = a.window.map_or(s, |w| w.min(s));
                        attn += 12 * eff * a.width;
                        scores += a.heads * s * eff;
                    }
                }
            }
            (6 * active + attn, s * acts + scores)
        }
        _ => {
            let mut macs = 0u64;
            let mut acts = 0u64;
            for n in nodes {
                n.walk(&mut |x| {
                    macs += x.macs;
                    if x.kind != "repeat" {
                        let (per_pos, per_ex) = x.out.numel();
                        acts += per_ex + per_pos;
                        if let Some(a) = x.attn {
                            let l = a.len.unwrap_or(1);
                            acts += a.heads * l * l;
                        }
                    }
                });
            }
            (6 * macs, acts)
        }
    }
}

fn each_layer<'a>(layers: &'a [Layer], f: &mut impl FnMut(&'a Layer)) {
    for l in layers {
        f(l);
        match l {
            Layer::Residual { layers } | Layer::Repeat { layers, .. } => each_layer(layers, f),
            _ => {}
        }
    }
}

fn push_once(w: &mut Vec<String>, m: String) {
    if !w.contains(&m) {
        w.push(m);
    }
}

/// Warnings that need the plan, and recipe errors that need the spec.
fn plan_warnings(
    spec: &ArchitectureSpec,
    p: &Planned,
    req: &AnalyzeRequest,
    lang: Lang,
    w: &mut Vec<String>,
    errors: &mut Vec<String>,
) {
    let task = spec.task;
    if !token_input(task) {
        w.push(lang.t(
            "image and audio models are for design and analysis for now: CavStudio cannot train them until it has image and audio datasets",
            "los modelos de imagen y audio son, por ahora, solo para diseñar y analizar: CavStudio no podrá entrenarlos hasta que tenga datos de imagen y audio",
        ));
    }
    let (mut positions, mut attention, mut recurrent) = (false, false, false);
    each_layer(&spec.layers, &mut |l| match l {
        Layer::PositionalEmbedding { .. } => positions = true,
        Layer::Attention { rope, causal, .. } => {
            attention = true;
            positions |= rope.is_some();
            if *causal && matches!(task, Task::EmbeddingContrastive | Task::Classifier) {
                push_once(w, lang.t(
                    "causal attention in an encoder lets each token see only the words before it; encoders usually set causal = false",
                    "la atención causal en un codificador hace que cada token vea solo las palabras anteriores; los codificadores suelen usar causal = false",
                ));
            }
        }
        Layer::Ssm { .. } | Layer::Recurrent { .. } => recurrent = true,
        Layer::Moe { experts, top_k, .. } if top_k == experts && *experts > 1 => {
            push_once(w, lang.t(
                format!("Moe top_k = experts ({experts}): every expert runs for every token, a dense layer {experts} times as costly"),
                format!("Moe con top_k = experts ({experts}): todos los expertos trabajan para cada token, una capa densa {experts} veces más cara"),
            ));
        }
        Layer::Dropout { p } if *p >= 0.5 => {
            push_once(
                w,
                lang.t(
                    format!("dropout {p} is high; 0.1–0.3 is usual"),
                    format!("un dropout de {p} es alto; lo habitual es 0,1–0,3"),
                ),
            );
        }
        _ => {}
    });
    if attention && !positions && !recurrent && token_input(task) {
        w.push(lang.t(
            "no RoPE and no PositionalEmbedding: attention alone does not know the order of the tokens",
            "sin RoPE ni PositionalEmbedding: la atención por sí sola no conoce el orden de los tokens",
        ));
    }
    if task == Task::CausalLm
        && let Some(r) = &req.recipe
    {
        if r.tokenizer.kind == TokenizerKind::Word {
            w.push(lang.t(
                "the word tokenizer lowercases and drops punctuation: generated text will have neither; byte_bpe suits language models",
                "el tokenizador de palabras pasa todo a minúsculas y quita la puntuación: el texto generado no la tendrá; byte_bpe es el adecuado para modelos de lenguaje",
            ));
        }
        if let (Some(s), Some(m)) = (seq_len(r), p.max_positions)
            && s > m
        {
            errors.push(lang.t(
                format!("lm.seq_len {s} is longer than the {m} positions the model takes"),
                format!("lm.seq_len {s} es más largo que las {m} posiciones que admite el modelo"),
            ));
        }
        if let Some(s) = seq_len(r) {
            let mut wide = None;
            each_layer(&spec.layers, &mut |l| {
                if let Layer::Attention {
                    window: Some(win), ..
                } = l
                    && *win as usize >= s
                {
                    wide = Some(*win);
                }
            });
            if let Some(win) = wide {
                w.push(lang.t(
                    format!("attention window {win} ≥ seq_len {s}: the window never limits what a token sees while training"),
                    format!("ventana de atención {win} ≥ seq_len {s}: la ventana nunca limita lo que ve un token al entrenar"),
                ));
            }
        }
    }
    if let (
        Task::Classifier,
        Some(n),
        Some(PNode {
            out: Sh::Vec(o), ..
        }),
    ) = (task, req.num_labels, p.nodes.last())
        && *o > n as usize
    {
        w.push(lang.t(
            format!("the last Linear has out = {o} for {n} labels: the extra outputs are never trained toward"),
            format!("la última Linear tiene out = {o} para {n} etiquetas: las salidas de más nunca se entrenan"),
        ));
    }
}

fn spec_warnings(spec: &ArchitectureSpec, vocab_size: u32, lang: Lang) -> Vec<String> {
    let mut w = Vec::new();
    let v1 = matches!(
        spec.task,
        Task::EmbeddingSgns | Task::EmbeddingContrastive | Task::Classifier
    );
    if let Some(Layer::Embedding { dim, .. }) = spec.layers.first()
        && v1
    {
        if vocab_size >= 2 && *dim > vocab_size {
            w.push(lang.t(
                format!("dim {dim} for a vocabulary of {vocab_size}: more dimensions than words rarely helps"),
                format!("dim {dim} para un vocabulario de {vocab_size}: más dimensiones que palabras rara vez ayuda"),
            ));
        }
        if *dim > 1024 {
            w.push(lang.t(
                format!("dim {dim} is large for word embeddings; 64–300 is usual"),
                format!("dim {dim} es grande para embeddings de palabras; lo habitual es 64–300"),
            ));
        }
    }
    if vocab_size > 500_000 && token_input(spec.task) {
        w.push(lang.t(
            format!(
                "a vocabulary of {vocab_size} words is large; raise min_count or lower max_size"
            ),
            format!(
                "un vocabulario de {vocab_size} palabras es grande; sube min_count o baja max_size"
            ),
        ));
    }
    let mut prev_linear: Option<usize> = None;
    for (i, layer) in spec.layers.iter().enumerate() {
        match layer {
            Layer::Linear { .. } => {
                if let Some(j) = prev_linear {
                    w.push(lang.t(
                        format!("Linear {i} follows Linear {j} with no activation between them: the two collapse into one linear map"),
                        format!("la Linear {i} sigue a la Linear {j} sin activación entre ellas: las dos se reducen a una sola transformación lineal"),
                    ));
                }
                prev_linear = Some(i);
            }
            Layer::Dropout { .. } => {}
            _ => prev_linear = None,
        }
        if i > 0
            && let (Layer::Activation { function: a }, Some(Layer::Activation { function: b })) =
                (layer, spec.layers.get(i - 1))
            && a == b
            && *a == Activation::Relu
        {
            w.push(lang.t(
                format!("layer {i}: two ReLU in a row do the same as one"),
                format!("capa {i}: dos ReLU seguidas hacen lo mismo que una"),
            ));
        }
    }
    if spec.task == Task::EmbeddingContrastive && spec.layers.last() != Some(&Layer::L2Normalize) {
        w.push(lang.t(
            "no L2Normalize at the end: the InfoNCE temperature then scales raw dot products; normalized embeddings train more stably",
            "sin L2Normalize al final: la temperatura de InfoNCE escala productos escalares sin normalizar; los embeddings normalizados entrenan de forma más estable",
        ));
    }
    w
}

fn recipe_warnings(task: Task, r: &Recipe, lang: Lang) -> Vec<String> {
    let mut w = Vec::new();
    if r.inner_lr > 0.1 {
        w.push(lang.t(
            format!(
                "inner_lr {} is high for AdamW; 0.001–0.03 is usual",
                r.inner_lr
            ),
            format!(
                "inner_lr {} es alto para AdamW; lo habitual es 0,001–0,03",
                r.inner_lr
            ),
        ));
    }
    if r.outer.lr > 1.0 {
        w.push(lang.t(
            format!(
                "outer.lr {} > 1 extrapolates past the workers' average",
                r.outer.lr
            ),
            format!(
                "outer.lr {} > 1 extrapola más allá de la media de los trabajadores",
                r.outer.lr
            ),
        ));
    }
    match task {
        Task::EmbeddingSgns => {
            if r.sgns.is_none() {
                w.push(lang.t(
                    "the recipe has no sgns parameters; window 5, negatives 5, t = 1e-4 are used",
                    "la receta no tiene parámetros sgns; se usan window 5, negatives 5 y t = 1e-4",
                ));
            } else if sgns_params(r).negatives == 0 {
                w.push(lang.t(
                    "sgns.negatives = 0: without negatives all embeddings drift together",
                    "sgns.negatives = 0: sin negativos todos los embeddings acaban juntos",
                ));
            }
        }
        Task::EmbeddingContrastive => {
            if r.contrastive.is_none() {
                w.push(lang.t(
                    "the recipe has no contrastive parameters; temperature 0.05 is used",
                    "la receta no tiene parámetros contrastive; se usa temperature 0,05",
                ));
            }
            if r.global_batch < 16 {
                w.push(lang.t(
                    format!(
                        "global_batch {} gives InfoNCE few negatives; 64 or more works better",
                        r.global_batch
                    ),
                    format!(
                        "global_batch {} da a InfoNCE pocos negativos; 64 o más funciona mejor",
                        r.global_batch
                    ),
                ));
            }
        }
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
        templates::all(Lang::En)
            .into_iter()
            .find(|t| t.id == id)
            .unwrap()
            .spec
    }

    fn en(r: &AnalyzeRequest) -> Analysis {
        analyze(r, Lang::En)
    }

    #[test]
    fn template_param_counts_are_exact() {
        let v = 1000u64;
        let a = en(&req(template("word2vec"), v as u32, None));
        assert!(a.valid, "{:?}", a.errors);
        assert_eq!(a.params, 2 * v * 64);
        assert_eq!(a.layers.len(), 2);
        assert_eq!(a.layers[1].kind, "context_embedding");
        assert_eq!(a.flops_per_example, 6 * (2 + 5) * 64);

        let a = en(&req(template("sentence-encoder"), v as u32, None));
        assert!(a.valid, "{:?}", a.errors);
        let expect = v * 128 + (128 * 128 + 128) + (128 * 128 + 128);
        assert_eq!(a.params, expect);
        let per_layer: Vec<u64> = a.layers.iter().map(|l| l.params).collect();
        assert_eq!(per_layer, [v * 128, 0, 16_512, 0, 16_512, 0]);
        assert_eq!(a.layers[0].output_shape, "[seq, 128]");
        assert_eq!(a.layers[5].output_shape, "[128]");
        assert_eq!(a.train_memory_bytes, 16 * expect);

        let a = en(&req(template("bow-classifier"), v as u32, Some(7)));
        assert!(a.valid, "{:?}", a.errors);
        assert_eq!(a.params, v * 64 + (64 * 64 + 64) + (7 * 64 + 7));
        assert_eq!(a.layers[4].output_shape, "[7]");
        assert_eq!(
            a.flops_per_example,
            6 * (16 * 64 + 64 * 64 + 64 + 7 * 64 + 7)
        );
        assert_eq!(a.trainable_with, [EngineKind::Native, EngineKind::Pytorch]);
    }

    #[test]
    fn invalid_specs_are_explained() {
        let mut s = template("bow-classifier");
        let a = en(&req(s.clone(), 100, None));
        assert!(!a.valid);
        assert!(a.errors[0].contains("num_labels"), "{:?}", a.errors);

        s.layers.swap(0, 1);
        let a = en(&req(s, 100, Some(3)));
        assert!(
            a.errors
                .iter()
                .any(|e| e.contains("layer 0 must be Embedding"))
        );

        let mut s = template("word2vec");
        s.layers.push(Layer::MeanPool);
        assert!(!en(&req(s, 100, None)).valid);

        let mut s = template("sentence-encoder");
        s.layers.insert(2, Layer::L2Normalize);
        let a = en(&req(s.clone(), 100, None));
        assert!(
            a.errors.iter().any(|e| e.contains("L2Normalize")),
            "{:?}",
            a.errors
        );
        s.layers.remove(2);
        s.layers.push(Layer::Dropout { p: 1.5 });
        let a = en(&req(s, 100, None));
        assert!(!a.valid);

        let a = en(&req(template("word2vec"), 1, None));
        assert!(!a.valid);
        assert!(a.trainable_with.is_empty());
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
        let a = en(&AnalyzeRequest {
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
