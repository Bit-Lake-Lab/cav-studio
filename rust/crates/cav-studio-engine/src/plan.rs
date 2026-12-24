//! An architecture as built: the tree of its layers with their tensors
//! (names, shapes, initialization), the shape of what flows between them,
//! and the reasons it cannot be built. Analysis, initialization and the
//! network all read this one plan, so they never disagree.
//!
//! Tensor names follow docs/ARCHITECTURE.md § Tensor names and math: a
//! layer's prefix is `layers.{i}` at the top level, `{p}.{j}` for layer `j`
//! of the `Residual` at `p`, `{p}.{r}.{j}` for layer `j` of repetition `r`
//! of the `Repeat` at `p`. Paths shown to people use `{p}.r{r}.{j}`.

use cav_studio_proto::{
    ArchitectureSpec, InputSpec, Layer, MlpActivation, Norm2dKind, NormKind, RnnCell, Task,
};

use crate::Lang;
use crate::model::{CONTEXT, EMBEDDING};

/// Largest width (embedding, Linear, hidden…) accepted.
pub const MAX_DIM: u32 = 65_536;
/// Largest `max_len` of a positional table or a token input.
pub const MAX_POSITIONS: u32 = 1 << 20;

/// How a tensor starts (native `model::init`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Init {
    /// N(0, σ).
    Normal(f64),
    /// Uniform in ±bound.
    Uniform(f64),
    Const(f32),
    /// Mamba's `A_log[c, n] = ln(n + 1)`.
    ALog,
    /// Mamba's `dt_proj.bias`: `softplus(bias)` log-uniform in [0.001, 0.1].
    DtBias,
}

#[derive(Debug, Clone)]
pub(crate) struct PTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub init: Init,
}

/// What flows between layers, per example.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sh {
    /// Token ids (before the embedding).
    Ids,
    /// `[seq, d]`; the length when known (images, audio).
    Seq(Option<usize>, usize),
    /// `[d]`.
    Vec(usize),
    /// `[C, H, W]`.
    Img(usize, usize, usize),
    /// `[C, L]` (audio, 1-D convolutions).
    Sig(usize, usize),
}

impl Sh {
    pub(crate) fn show(self) -> String {
        match self {
            Sh::Ids => "[seq]".into(),
            Sh::Seq(None, d) => format!("[seq, {d}]"),
            Sh::Seq(Some(n), d) => format!("[{n}, {d}]"),
            Sh::Vec(d) => format!("[{d}]"),
            Sh::Img(c, h, w) => format!("[{c}, {h}, {w}]"),
            Sh::Sig(c, l) => format!("[{c}, {l}]"),
        }
    }

    /// As a sequence `(len, width)`: `[C, L]` is `L` positions of width `C`.
    fn as_seq(self) -> Option<(Option<usize>, usize)> {
        match self {
            Sh::Seq(n, d) => Some((n, d)),
            Sh::Sig(c, l) => Some((Some(l), c)),
            _ => None,
        }
    }

    /// Values per position (sequences) or per example (the rest).
    pub(crate) fn numel(self) -> (u64, u64) {
        match self {
            Sh::Ids => (1, 0),
            Sh::Seq(None, d) => (d as u64, 0),
            Sh::Seq(Some(n), d) => (0, (n * d) as u64),
            Sh::Vec(d) => (0, d as u64),
            Sh::Img(c, h, w) => (0, (c * h * w) as u64),
            Sh::Sig(c, l) => (0, (c * l) as u64),
        }
    }
}

/// Attention's share of the cost.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnCost {
    /// `H · hd`.
    pub width: u64,
    pub heads: u64,
    /// Values cached per token: `2 · KV · hd`.
    pub kv: u64,
    pub window: Option<u64>,
    /// Sequence length when known (images, audio).
    pub len: Option<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct PNode {
    pub kind: &'static str,
    /// `2`, `2.0`, `2.r0.1`.
    pub path: String,
    pub depth: u32,
    pub tensors: Vec<PTensor>,
    /// Parameters of a design-only layer (it has no tensors).
    pub extra_params: u64,
    pub out: Sh,
    /// `Residual`: its layers; `Repeat`: repetition 0.
    pub children: Vec<PNode>,
    /// `Repeat`: repetitions 1….
    pub more: Vec<Vec<PNode>>,
    pub attn: Option<AttnCost>,
    /// Parameters a token does not use (experts it is not routed to).
    pub inactive: u64,
    /// Multiply-adds per example of image and audio layers.
    pub macs: u64,
    /// Activations kept inside the layer, per position.
    pub inner: u64,
}

impl PNode {
    fn new(kind: &'static str, at: &At, out: Sh) -> PNode {
        PNode {
            kind,
            path: at.path.clone(),
            depth: at.depth,
            tensors: Vec::new(),
            extra_params: 0,
            out,
            children: Vec::new(),
            more: Vec::new(),
            attn: None,
            inactive: 0,
            macs: 0,
            inner: 0,
        }
    }

    fn t(&mut self, name: String, shape: Vec<usize>, init: Init) {
        self.tensors.push(PTensor { name, shape, init });
    }

    pub(crate) fn own_params(&self) -> u64 {
        self.extra_params
            + self
                .tensors
                .iter()
                .map(|t| t.shape.iter().product::<usize>() as u64)
                .sum::<u64>()
    }

    /// Every parameter of the layer, its layers and repetitions included.
    pub(crate) fn params(&self) -> u64 {
        let mut n = 0;
        self.walk(&mut |p| n += p.own_params());
        n
    }

    pub(crate) fn active(&self) -> u64 {
        let mut n = 0;
        self.walk(&mut |p| n += p.own_params() - p.inactive);
        n
    }

    /// This node, then its layers, then the other repetitions, in order.
    pub(crate) fn walk<'a>(&'a self, f: &mut impl FnMut(&'a PNode)) {
        f(self);
        for c in &self.children {
            c.walk(f);
        }
        for rep in &self.more {
            for c in rep {
                c.walk(f);
            }
        }
    }
}

/// Every tensor of a plan, in initialization order.
pub(crate) fn tensors(nodes: &[PNode]) -> Vec<&PTensor> {
    let mut out = Vec::new();
    for n in nodes {
        n.walk(&mut |p| out.extend(p.tensors.iter()));
    }
    out
}

/// The plan of a spec, with what is wrong with it.
pub(crate) struct Planned {
    pub nodes: Vec<PNode>,
    pub errors: Vec<String>,
    /// The embedding width (token inputs).
    pub dim: Option<usize>,
    /// Positions the model can take (input `max_len`, positional tables).
    pub max_positions: Option<usize>,
}

/// Where a layer sits.
#[derive(Clone)]
struct At {
    path: String,
    prefix: String,
    depth: u32,
    /// Index at the top level.
    top: Option<usize>,
    /// The last layer of the top level.
    last: bool,
}

impl At {
    fn name(&self, part: &str) -> String {
        format!("{}.{part}", self.prefix)
    }
}

struct Planner<'a> {
    spec: &'a ArchitectureSpec,
    lang: Lang,
    vocab: usize,
    num_labels: Option<u32>,
    /// Structure only: the label count is not known (out = 0 is fine).
    structural: bool,
    errors: Vec<String>,
    /// Errors are reported (false while planning repetitions ≥ 1).
    report: bool,
    out_std: f64,
    dim: Option<usize>,
    max_positions: Option<usize>,
    pooled: bool,
}

fn token_task(t: Task) -> bool {
    matches!(
        t,
        Task::EmbeddingSgns | Task::EmbeddingContrastive | Task::Classifier | Task::CausalLm
    )
}

fn v1_task(t: Task) -> bool {
    matches!(
        t,
        Task::EmbeddingSgns | Task::EmbeddingContrastive | Task::Classifier
    )
}

fn residual_blocks(layers: &[Layer]) -> usize {
    layers
        .iter()
        .map(|l| match l {
            Layer::Residual { layers } => 1 + residual_blocks(layers),
            Layer::Repeat { count, layers } => *count as usize * residual_blocks(layers),
            _ => 0,
        })
        .sum()
}

pub(crate) fn layer_name(l: &Layer) -> &'static str {
    match l {
        Layer::Embedding { .. } => "Embedding",
        Layer::PositionalEmbedding { .. } => "PositionalEmbedding",
        Layer::MeanPool => "MeanPool",
        Layer::ClsPool => "ClsPool",
        Layer::Linear { .. } => "Linear",
        Layer::Activation { .. } => "Activation",
        Layer::LayerNorm => "LayerNorm",
        Layer::Norm { .. } => "Norm",
        Layer::Dropout { .. } => "Dropout",
        Layer::L2Normalize => "L2Normalize",
        Layer::Attention { .. } => "Attention",
        Layer::Mlp { .. } => "Mlp",
        Layer::Moe { .. } => "Moe",
        Layer::Recurrent { .. } => "Recurrent",
        Layer::Ssm { .. } => "Ssm",
        Layer::Residual { .. } => "Residual",
        Layer::Repeat { .. } => "Repeat",
        Layer::LmHead { .. } => "LmHead",
        Layer::PatchEmbed { .. } => "PatchEmbed",
        Layer::Conv2d { .. } => "Conv2d",
        Layer::Conv1d { .. } => "Conv1d",
        Layer::Norm2d { .. } => "Norm2d",
        Layer::Pool2d { .. } => "Pool2d",
        Layer::GlobalPool => "GlobalPool",
        Layer::Flatten => "Flatten",
        Layer::Upsample { .. } => "Upsample",
        Layer::UNet { .. } => "UNet",
    }
}

pub(crate) fn task_name(t: Task) -> &'static str {
    match t {
        Task::EmbeddingSgns => "embedding_sgns",
        Task::EmbeddingContrastive => "embedding_contrastive",
        Task::Classifier => "classifier",
        Task::CausalLm => "causal_lm",
        Task::ImageClassifier => "image_classifier",
        Task::ImageDiffusion => "image_diffusion",
        Task::SpeechToText => "speech_to_text",
    }
}

/// Plans `spec` for a vocabulary and a label count.
/// `num_labels = None` with `structural` skips the checks that need the
/// label count.
pub(crate) fn plan_spec(
    spec: &ArchitectureSpec,
    vocab: usize,
    num_labels: Option<u32>,
    structural: bool,
    lang: Lang,
) -> Planned {
    let l_blocks = residual_blocks(&spec.layers);
    let mut p = Planner {
        spec,
        lang,
        vocab,
        num_labels,
        structural,
        errors: Vec::new(),
        report: true,
        out_std: if l_blocks > 0 {
            0.02 / ((2 * l_blocks) as f64).sqrt()
        } else {
            0.02
        },
        dim: None,
        max_positions: None,
        pooled: false,
    };
    let input = p.input();
    let mut nodes = Vec::new();
    if spec.schema != 1 && spec.schema != 2 {
        p.error(
            format!("schema {} is not supported (expected 1 or 2)", spec.schema),
            format!(
                "el esquema {} no es compatible (se espera 1 o 2)",
                spec.schema
            ),
        );
    }
    if spec.layers.is_empty() {
        p.error(
            "the architecture has no layers",
            "la arquitectura no tiene capas",
        );
        return p.finish(nodes);
    }
    if let Some(sh) = input {
        if sh == Sh::Ids && !matches!(spec.layers[0], Layer::Embedding { .. }) {
            p.error("layer 0 must be Embedding", "la capa 0 debe ser Embedding");
        } else {
            let last = spec.layers.len() - 1;
            let mut cur = sh;
            for (i, layer) in spec.layers.iter().enumerate() {
                let at = At {
                    path: i.to_string(),
                    prefix: format!("layers.{i}"),
                    depth: 0,
                    top: Some(i),
                    last: i == last,
                };
                match p.layer(layer, cur, &at) {
                    Some(n) => {
                        cur = n.out;
                        nodes.push(n);
                    }
                    None => break,
                }
            }
            if p.errors.is_empty() {
                p.task_rules(&nodes);
            }
        }
    }
    if spec.task == Task::EmbeddingSgns
        && p.errors.is_empty()
        && let Some(d) = p.dim
    {
        let at = At {
            path: spec.layers.len().to_string(),
            prefix: String::new(),
            depth: 0,
            top: None,
            last: false,
        };
        let mut n = PNode::new("context_embedding", &at, Sh::Vec(d));
        n.t(CONTEXT.into(), vec![vocab, d], Init::Const(0.0));
        nodes.push(n);
    }
    p.finish(nodes)
}

impl Planner<'_> {
    fn finish(self, nodes: Vec<PNode>) -> Planned {
        Planned {
            nodes,
            errors: self.errors,
            dim: self.dim,
            max_positions: self.max_positions,
        }
    }

    fn error(&mut self, en: impl Into<String>, es: impl Into<String>) {
        if self.report {
            let m = self.lang.t(en, es);
            if !self.errors.contains(&m) {
                self.errors.push(m);
            }
        }
    }

    /// `layer {path}: …` / `capa {path}: …`.
    fn at_error(&mut self, at: &At, en: impl AsRef<str>, es: impl AsRef<str>) {
        let (p, en, es) = (&at.path, en.as_ref(), es.as_ref());
        self.error(format!("layer {p}: {en}"), format!("capa {p}: {es}"));
    }

    fn input(&mut self) -> Option<Sh> {
        let task = self.spec.task;
        let tn = task_name(task);
        match (&self.spec.input, token_task(task)) {
            (None, true) => Some(Sh::Ids),
            (Some(InputSpec::Tokens { max_len }), true) => {
                if *max_len == 0 || *max_len > MAX_POSITIONS {
                    self.error(
                        format!("the token input's max_len must be 1 to {MAX_POSITIONS}"),
                        format!(
                            "el max_len de la entrada de tokens debe ir de 1 a {MAX_POSITIONS}"
                        ),
                    );
                    return None;
                }
                self.max_positions = Some(*max_len as usize);
                Some(Sh::Ids)
            }
            (Some(_), true) => {
                self.error(
                    format!("the {tn} task takes token input"),
                    format!("la tarea {tn} recibe tokens como entrada"),
                );
                None
            }
            (
                Some(InputSpec::Image {
                    channels,
                    height,
                    width,
                }),
                false,
            ) if task != Task::SpeechToText => {
                if *channels == 0 || *height == 0 || *width == 0 || *channels > MAX_DIM {
                    self.error(
                        "the image input needs channels, height and width ≥ 1",
                        "la entrada de imagen necesita canales, alto y ancho ≥ 1",
                    );
                    return None;
                }
                Some(Sh::Img(
                    *channels as usize,
                    *height as usize,
                    *width as usize,
                ))
            }
            (Some(InputSpec::Audio { mels, frames }), false) if task == Task::SpeechToText => {
                if *mels == 0 || *frames == 0 || *mels > MAX_DIM {
                    self.error(
                        "the audio input needs mels and frames ≥ 1",
                        "la entrada de audio necesita mels y frames ≥ 1",
                    );
                    return None;
                }
                Some(Sh::Sig(*mels as usize, *frames as usize))
            }
            _ => {
                if task == Task::SpeechToText {
                    self.error(
                        "the speech_to_text task needs an Audio input",
                        "la tarea speech_to_text necesita una entrada Audio",
                    );
                } else {
                    self.error(
                        format!("the {tn} task needs an Image input"),
                        format!("la tarea {tn} necesita una entrada Image"),
                    );
                }
                None
            }
        }
    }

    fn width_ok(&mut self, at: &At, what: &str, v: u32) -> bool {
        if v == 0 || v > MAX_DIM {
            self.at_error(
                at,
                format!("{what} must be 1 to {MAX_DIM}"),
                format!("{what} debe ir de 1 a {MAX_DIM}"),
            );
            false
        } else {
            true
        }
    }

    /// Where a layer may go for the task, before its shape is checked.
    fn placement(&mut self, l: &Layer, at: &At) -> bool {
        let task = self.spec.task;
        let name = layer_name(l);
        let nested = at.top.is_none();
        let fail = |p: &mut Planner, en: String, es: String| {
            p.at_error(at, en, es);
            false
        };
        match l {
            Layer::Embedding { .. } if at.top != Some(0) => {
                return fail(
                    self,
                    "Embedding is only allowed as layer 0".into(),
                    "Embedding solo puede ser la capa 0".into(),
                );
            }
            Layer::MeanPool | Layer::ClsPool if nested => {
                return fail(
                    self,
                    format!("{name} goes at the top level, not inside a block"),
                    format!("{name} va en el nivel superior, no dentro de un bloque"),
                );
            }
            Layer::PositionalEmbedding { .. } if nested => {
                return fail(
                    self,
                    "PositionalEmbedding goes at the top level, right after the embedding".into(),
                    "PositionalEmbedding va en el nivel superior, justo después del embedding"
                        .into(),
                );
            }
            Layer::LmHead { .. } if task != Task::CausalLm => {
                return fail(
                    self,
                    "LmHead is only for causal_lm".into(),
                    "LmHead es solo para causal_lm".into(),
                );
            }
            Layer::LmHead { .. } if !at.last => {
                return fail(
                    self,
                    "LmHead must be the last layer".into(),
                    "LmHead debe ser la última capa".into(),
                );
            }
            Layer::L2Normalize if task != Task::EmbeddingContrastive || !at.last => {
                return fail(
                    self,
                    "L2Normalize is only allowed as the last layer of a sentence encoder".into(),
                    "L2Normalize solo puede ser la última capa de un codificador de frases".into(),
                );
            }
            _ => {}
        }
        let image_layer = matches!(
            l,
            Layer::PatchEmbed { .. }
                | Layer::Conv2d { .. }
                | Layer::Conv1d { .. }
                | Layer::Norm2d { .. }
                | Layer::Pool2d { .. }
                | Layer::GlobalPool
                | Layer::Flatten
                | Layer::Upsample { .. }
                | Layer::UNet { .. }
        );
        if token_task(task) && image_layer {
            return fail(
                self,
                format!(
                    "{name} is for image and audio models, not {}",
                    task_name(task)
                ),
                format!(
                    "{name} es para modelos de imagen y audio, no para {}",
                    task_name(task)
                ),
            );
        }
        match task {
            Task::EmbeddingSgns => true,
            Task::EmbeddingContrastive | Task::Classifier if self.pooled => {
                let ok = matches!(
                    l,
                    Layer::Linear { .. }
                        | Layer::Activation { .. }
                        | Layer::Norm { .. }
                        | Layer::LayerNorm
                        | Layer::Dropout { .. }
                        | Layer::L2Normalize
                );
                ok || fail(
                    self,
                    format!(
                        "{name} cannot come after the pooling layer (only Linear, Activation, Norm, LayerNorm, Dropout)"
                    ),
                    format!(
                        "{name} no puede ir después de la capa de pooling (solo Linear, Activation, Norm, LayerNorm o Dropout)"
                    ),
                )
            }
            Task::CausalLm => {
                let ok = !matches!(l, Layer::MeanPool | Layer::ClsPool | Layer::L2Normalize);
                ok || fail(
                    self,
                    format!("{name} has no place in a language model"),
                    format!("{name} no tiene cabida en un modelo de lenguaje"),
                )
            }
            _ => true,
        }
    }

    fn layer(&mut self, l: &Layer, sh: Sh, at: &At) -> Option<PNode> {
        if !self.placement(l, at) {
            return None;
        }
        let task = self.spec.task;
        let lm = task == Task::CausalLm;
        let v1 = v1_task(task);
        let name = layer_name(l);
        let shape_error = |p: &mut Planner, needs_en: &str, needs_es: &str| {
            p.at_error(
                at,
                format!("{name} needs {needs_en}; it gets {}", sh.show()),
                format!("{name} necesita {needs_es}; recibe {}", sh.show()),
            );
            None
        };
        match l {
            Layer::Embedding {
                dim,
                scale_by_sqrt_dim: _,
            } => {
                if sh != Sh::Ids {
                    return shape_error(self, "token ids", "ids de tokens");
                }
                if *dim == 0 || *dim > MAX_DIM {
                    self.error(
                        format!("layer 0: Embedding dim must be 1 to {MAX_DIM}"),
                        format!("capa 0: el dim de Embedding debe ir de 1 a {MAX_DIM}"),
                    );
                    return None;
                }
                if self.vocab < 2 {
                    self.error(
                        "the vocabulary has no word besides <unk>",
                        "el vocabulario no tiene ninguna palabra además de <unk>",
                    );
                    return None;
                }
                let d = *dim as usize;
                self.dim = Some(d);
                let init = match task {
                    Task::EmbeddingSgns => Init::Uniform(0.5 / d as f64),
                    Task::CausalLm => Init::Normal(0.02),
                    _ => Init::Normal(1.0),
                };
                let out = if task == Task::EmbeddingSgns {
                    Sh::Vec(d)
                } else {
                    Sh::Seq(None, d)
                };
                let mut n = PNode::new("embedding", at, out);
                n.t(EMBEDDING.into(), vec![self.vocab, d], init);
                Some(n)
            }
            Layer::PositionalEmbedding { max_len } => {
                let Sh::Seq(len, d) = sh else {
                    return shape_error(self, "a sequence", "una secuencia");
                };
                if *max_len == 0 || *max_len > MAX_POSITIONS {
                    self.at_error(
                        at,
                        format!("PositionalEmbedding max_len must be 1 to {MAX_POSITIONS}"),
                        format!("el max_len de PositionalEmbedding debe ir de 1 a {MAX_POSITIONS}"),
                    );
                    return None;
                }
                let m = *max_len as usize;
                if let Some(n) = len
                    && n > m
                {
                    self.at_error(
                        at,
                        format!("{n} positions do not fit in max_len {m}"),
                        format!("{n} posiciones no caben en max_len {m}"),
                    );
                    return None;
                }
                self.max_positions = Some(self.max_positions.map_or(m, |x| x.min(m)));
                let mut n = PNode::new("positional_embedding", at, sh);
                let init = if lm {
                    Init::Normal(0.02)
                } else {
                    Init::Normal(1.0)
                };
                n.t(at.name("weight"), vec![m, d], init);
                Some(n)
            }
            Layer::MeanPool | Layer::ClsPool => {
                let Some((_, d)) = sh.as_seq() else {
                    return shape_error(self, "a sequence", "una secuencia");
                };
                self.pooled = true;
                let k = if matches!(l, Layer::ClsPool) {
                    "cls_pool"
                } else {
                    "mean_pool"
                };
                Some(PNode::new(k, at, Sh::Vec(d)))
            }
            Layer::Linear { out, bias } => {
                let (len, d, vec) = match sh {
                    Sh::Vec(d) => (None, d, true),
                    s => match s.as_seq() {
                        Some((len, d)) => (len, d, false),
                        None => {
                            return shape_error(
                                self,
                                "vectors or a sequence",
                                "vectores o una secuencia",
                            );
                        }
                    },
                };
                let o = if *out == 0 {
                    let labels_slot =
                        at.last && matches!(task, Task::Classifier | Task::ImageClassifier);
                    if labels_slot && self.structural && self.num_labels.is_none() {
                        2
                    } else if labels_slot {
                        match self.num_labels {
                            Some(n) if n >= 2 => n as usize,
                            Some(_) => {
                                self.error(
                                    "a classifier needs at least 2 labels",
                                    "un clasificador necesita al menos 2 etiquetas",
                                );
                                return None;
                            }
                            None => {
                                self.error(
                                    "num_labels is needed: the last Linear has out = 0",
                                    "hace falta num_labels: la última Linear tiene out = 0",
                                );
                                return None;
                            }
                        }
                    } else if at.last && task == Task::SpeechToText {
                        self.vocab.max(2)
                    } else {
                        self.at_error(
                            at,
                            "Linear out must be > 0 (0 means the number of labels, only in the last Linear of a classifier)",
                            "el out de Linear debe ser > 0 (0 significa el número de etiquetas, solo en la última Linear de un clasificador)",
                        );
                        return None;
                    }
                } else {
                    if *out > MAX_DIM {
                        self.at_error(
                            at,
                            format!("Linear out must be at most {MAX_DIM}"),
                            format!("el out de Linear debe ser como mucho {MAX_DIM}"),
                        );
                        return None;
                    }
                    if at.last
                        && matches!(task, Task::Classifier | Task::ImageClassifier)
                        && let Some(n) = self.num_labels
                        && *out < n
                    {
                        self.error(
                            format!("the last Linear has out = {out} but the data has {n} labels"),
                            format!(
                                "la última Linear tiene out = {out} pero los datos tienen {n} etiquetas"
                            ),
                        );
                        return None;
                    }
                    *out as usize
                };
                let out_sh = if vec { Sh::Vec(o) } else { Sh::Seq(len, o) };
                let mut n = PNode::new("linear", at, out_sh);
                let (wi, bi) = if v1 {
                    let b = 1.0 / (d as f64).sqrt();
                    (Init::Uniform(b), Init::Uniform(b))
                } else {
                    (Init::Normal(0.02), Init::Const(0.0))
                };
                n.t(at.name("weight"), vec![o, d], wi);
                if *bias {
                    n.t(at.name("bias"), vec![o], bi);
                }
                if let Some(len) = len {
                    n.macs = (len * o * d) as u64;
                } else if vec && !token_task(task) {
                    n.macs = (o * d) as u64;
                }
                Some(n)
            }
            Layer::Activation { .. } => {
                if sh == Sh::Ids {
                    return shape_error(self, "vectors", "vectores");
                }
                Some(PNode::new("activation", at, sh))
            }
            Layer::Dropout { p } => {
                if !p.is_finite() || *p < 0.0 || *p >= 1.0 {
                    self.at_error(
                        at,
                        "Dropout p must be in [0, 1)",
                        "el p de Dropout debe estar en [0, 1)",
                    );
                    return None;
                }
                Some(PNode::new("dropout", at, sh))
            }
            Layer::LayerNorm | Layer::Norm { .. } => {
                let (kind, eps) = match l {
                    Layer::Norm { kind, eps } => (*kind, *eps),
                    _ => (NormKind::Layer, 1e-5),
                };
                if !eps.is_finite() || eps <= 0.0 {
                    self.at_error(at, "Norm eps must be > 0", "el eps de Norm debe ser > 0");
                    return None;
                }
                let d = match sh {
                    Sh::Vec(d) => d,
                    s => match s.as_seq() {
                        Some((_, d)) => d,
                        None => {
                            return shape_error(
                                self,
                                "vectors or a sequence",
                                "vectores o una secuencia",
                            );
                        }
                    },
                };
                let out = match sh {
                    Sh::Sig(c, len) => Sh::Seq(Some(len), c),
                    s => s,
                };
                let k = if matches!(l, Layer::LayerNorm) {
                    "layer_norm"
                } else {
                    "norm"
                };
                let mut n = PNode::new(k, at, out);
                n.t(at.name("weight"), vec![d], Init::Const(1.0));
                if kind == NormKind::Layer {
                    n.t(at.name("bias"), vec![d], Init::Const(0.0));
                }
                Some(n)
            }
            Layer::L2Normalize => {
                if !matches!(sh, Sh::Vec(_)) {
                    return shape_error(self, "a vector", "un vector");
                }
                Some(PNode::new("l2_normalize", at, sh))
            }
            Layer::Attention {
                heads,
                kv_heads,
                head_dim,
                causal,
                rope,
                qk_norm,
                bias,
                window,
                window_ahead,
            } => {
                let Some((len, d)) = sh.as_seq() else {
                    return shape_error(self, "a sequence", "una secuencia");
                };
                if *heads == 0 || *kv_heads == 0 {
                    self.at_error(
                        at,
                        "Attention needs heads and kv_heads ≥ 1",
                        "Attention necesita heads y kv_heads ≥ 1",
                    );
                    return None;
                }
                if heads % kv_heads != 0 {
                    self.at_error(
                        at,
                        format!("kv_heads ({kv_heads}) must divide heads ({heads})"),
                        format!("kv_heads ({kv_heads}) debe dividir a heads ({heads})"),
                    );
                    return None;
                }
                let hd = match head_dim {
                    Some(h) => {
                        if !self.width_ok(at, "head_dim", *h) {
                            return None;
                        }
                        *h as usize
                    }
                    None => {
                        if d % *heads as usize != 0 {
                            self.at_error(
                                at,
                                format!(
                                    "heads ({heads}) must divide the width {d} (or set head_dim)"
                                ),
                                format!(
                                    "heads ({heads}) debe dividir el ancho {d} (o fija head_dim)"
                                ),
                            );
                            return None;
                        }
                        d / *heads as usize
                    }
                };
                if let Some(r) = rope {
                    if hd % 2 != 0 {
                        self.at_error(
                            at,
                            format!("RoPE needs an even head_dim; it is {hd}"),
                            format!("RoPE necesita un head_dim par; es {hd}"),
                        );
                        return None;
                    }
                    if !r.theta.is_finite() || r.theta <= 1.0 {
                        self.at_error(
                            at,
                            "RoPE theta must be > 1",
                            "el theta de RoPE debe ser > 1",
                        );
                        return None;
                    }
                }
                if *window == Some(0) {
                    self.at_error(
                        at,
                        "the attention window must be ≥ 1",
                        "la ventana de atención debe ser ≥ 1",
                    );
                    return None;
                }
                if window_ahead.is_some() && *causal {
                    self.at_error(
                        at,
                        "window_ahead is for non-causal attention (a causal one never looks ahead)",
                        "window_ahead es para atención no causal (una causal nunca mira hacia delante)",
                    );
                    return None;
                }
                if lm && !causal {
                    self.at_error(
                        at,
                        "a language model needs causal attention (each token sees only the past)",
                        "un modelo de lenguaje necesita atención causal (cada token ve solo el pasado)",
                    );
                    return None;
                }
                let (h, kv) = (*heads as usize, *kv_heads as usize);
                if (h * hd) as u64 > u64::from(MAX_DIM) {
                    self.at_error(
                        at,
                        format!("heads × head_dim must be at most {MAX_DIM}"),
                        format!("heads × head_dim debe ser como mucho {MAX_DIM}"),
                    );
                    return None;
                }
                let mut n = PNode::new("attention", at, Sh::Seq(len, d));
                let lin = |n: &mut PNode, part: &str, o: usize, i: usize, std: f64| {
                    n.t(
                        at.name(&format!("{part}.weight")),
                        vec![o, i],
                        Init::Normal(std),
                    );
                    if *bias {
                        n.t(at.name(&format!("{part}.bias")), vec![o], Init::Const(0.0));
                    }
                };
                lin(&mut n, "q", h * hd, d, 0.02);
                lin(&mut n, "k", kv * hd, d, 0.02);
                lin(&mut n, "v", kv * hd, d, 0.02);
                lin(&mut n, "o", d, h * hd, self.out_std);
                if *qk_norm {
                    n.t(at.name("q_norm.weight"), vec![hd], Init::Const(1.0));
                    n.t(at.name("k_norm.weight"), vec![hd], Init::Const(1.0));
                }
                n.attn = Some(AttnCost {
                    width: (h * hd) as u64,
                    heads: h as u64,
                    kv: (2 * kv * hd) as u64,
                    window: match (window, window_ahead) {
                        (Some(w), Some(a)) => Some(u64::from(*w) + u64::from(*a)),
                        _ => window.map(u64::from),
                    },
                    len: len.map(|x| x as u64),
                });
                n.inner = ((2 * h + 2 * kv) * hd) as u64;
                if let Some(len) = len {
                    n.macs = (len as u64) * n.own_params() + 2 * (len * len * h * hd) as u64;
                }
                Some(n)
            }
            Layer::Mlp {
                hidden,
                activation,
                bias,
            } => {
                let Some((len, d)) = sh.as_seq() else {
                    return shape_error(self, "a sequence", "una secuencia");
                };
                if !self.width_ok(at, "Mlp hidden", *hidden) {
                    return None;
                }
                let h = *hidden as usize;
                let mut n = PNode::new("mlp", at, Sh::Seq(len, d));
                self.mlp_tensors(&mut n, at, "", d, h, *activation, *bias);
                n.inner = (h * if gated(*activation) { 3 } else { 2 }) as u64;
                if let Some(len) = len {
                    n.macs = len as u64 * n.own_params();
                }
                Some(n)
            }
            Layer::Moe {
                experts,
                top_k,
                hidden,
                activation,
                shared_experts,
            } => {
                let Some((len, d)) = sh.as_seq() else {
                    return shape_error(self, "a sequence", "una secuencia");
                };
                if *experts == 0 || *experts > 1024 {
                    self.at_error(
                        at,
                        "Moe experts must be 1 to 1024",
                        "los experts de Moe deben ir de 1 a 1024",
                    );
                    return None;
                }
                if *top_k == 0 || top_k > experts {
                    self.at_error(
                        at,
                        format!("Moe top_k must be 1 to experts ({experts})"),
                        format!("el top_k de Moe debe ir de 1 a experts ({experts})"),
                    );
                    return None;
                }
                if *shared_experts > 64 {
                    self.at_error(
                        at,
                        "Moe shared_experts must be at most 64",
                        "los shared_experts de Moe deben ser como mucho 64",
                    );
                    return None;
                }
                if !self.width_ok(at, "Moe hidden", *hidden) {
                    return None;
                }
                let h = *hidden as usize;
                let mut n = PNode::new("moe", at, Sh::Seq(len, d));
                n.t(
                    at.name("router.weight"),
                    vec![*experts as usize, d],
                    Init::Normal(0.02),
                );
                let before = n.own_params();
                for e in 0..*experts {
                    self.mlp_tensors(
                        &mut n,
                        at,
                        &format!("experts.{e}."),
                        d,
                        h,
                        *activation,
                        false,
                    );
                }
                let per_expert = (n.own_params() - before) / u64::from(*experts);
                for s in 0..*shared_experts {
                    self.mlp_tensors(
                        &mut n,
                        at,
                        &format!("shared.{s}."),
                        d,
                        h,
                        *activation,
                        false,
                    );
                }
                n.inactive = per_expert * u64::from(experts - top_k);
                n.inner = (*experts as usize
                    + (*top_k + shared_experts) as usize
                        * h
                        * if gated(*activation) { 3 } else { 2 }) as u64;
                if let Some(len) = len {
                    n.macs = len as u64 * (n.own_params() - n.inactive);
                }
                Some(n)
            }
            Layer::Ssm {
                state,
                conv,
                expand,
            } => {
                let Some((len, d)) = sh.as_seq() else {
                    return shape_error(self, "a sequence", "una secuencia");
                };
                if *state == 0
                    || *state > 1024
                    || *conv == 0
                    || *conv > 64
                    || *expand == 0
                    || *expand > 16
                {
                    self.at_error(
                        at,
                        "Ssm needs state 1–1024, conv 1–64 and expand 1–16",
                        "Ssm necesita state de 1 a 1024, conv de 1 a 64 y expand de 1 a 16",
                    );
                    return None;
                }
                let (nst, k) = (*state as usize, *conv as usize);
                let inner = *expand as usize * d;
                let r = d.div_ceil(16);
                let mut n = PNode::new("ssm", at, Sh::Seq(len, d));
                let cb = 1.0 / (k as f64).sqrt();
                n.t(
                    at.name("in_proj.weight"),
                    vec![2 * inner, d],
                    Init::Normal(0.02),
                );
                n.t(at.name("conv.weight"), vec![inner, 1, k], Init::Uniform(cb));
                n.t(at.name("conv.bias"), vec![inner], Init::Uniform(cb));
                n.t(
                    at.name("x_proj.weight"),
                    vec![r + 2 * nst, inner],
                    Init::Normal(0.02),
                );
                n.t(
                    at.name("dt_proj.weight"),
                    vec![inner, r],
                    Init::Normal(0.02),
                );
                n.t(at.name("dt_proj.bias"), vec![inner], Init::DtBias);
                n.t(at.name("A_log"), vec![inner, nst], Init::ALog);
                n.t(at.name("D"), vec![inner], Init::Const(1.0));
                n.t(
                    at.name("out_proj.weight"),
                    vec![d, inner],
                    Init::Normal(self.out_std),
                );
                n.inner = (inner * (6 + 3 * nst)) as u64;
                if let Some(len) = len {
                    n.macs = len as u64 * (n.own_params() + (3 * inner * nst) as u64);
                }
                Some(n)
            }
            Layer::Recurrent { cell, hidden } => {
                let Some((len, d)) = sh.as_seq() else {
                    return shape_error(self, "a sequence", "una secuencia");
                };
                if !self.width_ok(at, "Recurrent hidden", *hidden) {
                    return None;
                }
                let h = *hidden as usize;
                let g = match cell {
                    RnnCell::Lstm => 4,
                    RnnCell::Gru => 3,
                };
                let b = 1.0 / (h as f64).sqrt();
                let mut n = PNode::new("recurrent", at, Sh::Seq(len, h));
                n.t(at.name("weight_ih"), vec![g * h, d], Init::Uniform(b));
                n.t(at.name("weight_hh"), vec![g * h, h], Init::Uniform(b));
                n.t(at.name("bias_ih"), vec![g * h], Init::Uniform(b));
                n.t(at.name("bias_hh"), vec![g * h], Init::Uniform(b));
                n.inner = (3 * g * h) as u64;
                if let Some(len) = len {
                    n.macs = len as u64 * n.own_params();
                }
                Some(n)
            }
            Layer::Residual { layers } => {
                if layers.is_empty() {
                    self.at_error(
                        at,
                        "a Residual needs at least one layer",
                        "un Residual necesita al menos una capa",
                    );
                    return None;
                }
                let mut n = PNode::new("residual", at, sh);
                let mut cur = sh;
                for (j, c) in layers.iter().enumerate() {
                    let cat = At {
                        path: format!("{}.{j}", at.path),
                        prefix: format!("{}.{j}", at.prefix),
                        depth: at.depth + 1,
                        top: None,
                        last: false,
                    };
                    let child = self.layer(c, cur, &cat)?;
                    cur = child.out;
                    n.children.push(child);
                }
                let same = match (cur, sh) {
                    (a, b) if a == b => true,
                    (Sh::Seq(_, a), Sh::Seq(_, b)) => a == b,
                    (Sh::Seq(Some(n1), a), Sh::Sig(c, l)) => a == c && n1 == l,
                    _ => false,
                };
                if !same {
                    self.at_error(
                        at,
                        format!("the layers of a Residual must give back the shape they get ({} → {})", sh.show(), cur.show()),
                        format!("las capas de un Residual deben devolver la forma que reciben ({} → {})", sh.show(), cur.show()),
                    );
                    return None;
                }
                n.out = cur;
                Some(n)
            }
            Layer::Repeat { count, layers } => {
                if *count == 0 || *count > 1024 {
                    self.at_error(
                        at,
                        "Repeat count must be 1 to 1024",
                        "el count de Repeat debe ir de 1 a 1024",
                    );
                    return None;
                }
                if layers.is_empty() {
                    self.at_error(
                        at,
                        "a Repeat needs at least one layer",
                        "un Repeat necesita al menos una capa",
                    );
                    return None;
                }
                let mut n = PNode::new("repeat", at, sh);
                let mut cur = sh;
                let report = self.report;
                for r in 0..*count {
                    let mut rep = Vec::with_capacity(layers.len());
                    for (j, c) in layers.iter().enumerate() {
                        let cat = At {
                            path: format!("{}.r{r}.{j}", at.path),
                            prefix: format!("{}.{r}.{j}", at.prefix),
                            depth: at.depth + 1,
                            top: None,
                            last: false,
                        };
                        let child = self.layer(c, cur, &cat);
                        let Some(child) = child else {
                            self.report = report;
                            return None;
                        };
                        cur = child.out;
                        rep.push(child);
                    }
                    if r == 0 {
                        if *count > 1 && cur != sh {
                            self.at_error(
                                at,
                                format!("the layers of a Repeat must give back the shape they get to run again ({} → {})", sh.show(), cur.show()),
                                format!("las capas de un Repeat deben devolver la forma que reciben para repetirse ({} → {})", sh.show(), cur.show()),
                            );
                            self.report = report;
                            return None;
                        }
                        n.children = rep;
                        self.report = false;
                    } else {
                        n.more.push(rep);
                    }
                }
                self.report = report;
                n.out = cur;
                Some(n)
            }
            Layer::LmHead { tie_embeddings } => {
                let Some((len, d)) = sh.as_seq() else {
                    return shape_error(self, "a sequence", "una secuencia");
                };
                let mut n = PNode::new("lm_head", at, Sh::Seq(len, self.vocab));
                if *tie_embeddings {
                    let e = self.dim.unwrap_or(0);
                    if d != e {
                        self.at_error(
                            at,
                            format!(
                                "a tied LmHead needs the width of the embedding ({e}); it gets {d}"
                            ),
                            format!(
                                "un LmHead atado necesita el ancho del embedding ({e}); recibe {d}"
                            ),
                        );
                        return None;
                    }
                } else {
                    n.t(at.name("weight"), vec![self.vocab, d], Init::Normal(0.02));
                }
                n.inner = self.vocab as u64;
                Some(n)
            }
            Layer::PatchEmbed { patch, dim } => {
                let Sh::Img(c, h, w) = sh else {
                    return shape_error(self, "an image [C, H, W]", "una imagen [C, H, W]");
                };
                if !self.width_ok(at, "PatchEmbed dim", *dim) || *patch == 0 {
                    if *patch == 0 {
                        self.at_error(
                            at,
                            "PatchEmbed patch must be ≥ 1",
                            "el patch de PatchEmbed debe ser ≥ 1",
                        );
                    }
                    return None;
                }
                let (p, dm) = (*patch as usize, *dim as usize);
                if h % p != 0 || w % p != 0 {
                    self.at_error(
                        at,
                        format!("patch {p} must divide the image size {h}×{w}"),
                        format!("el patch {p} debe dividir el tamaño de la imagen {h}×{w}"),
                    );
                    return None;
                }
                let tokens = (h / p) * (w / p);
                let mut n = PNode::new("patch_embed", at, Sh::Seq(Some(tokens), dm));
                n.extra_params = (dm * c * p * p + dm) as u64;
                n.macs = (tokens * dm * c * p * p) as u64;
                Some(n)
            }
            Layer::Conv2d {
                out,
                kernel,
                stride,
                padding,
                bias,
            } => {
                let Sh::Img(c, h, w) = sh else {
                    return shape_error(self, "an image [C, H, W]", "una imagen [C, H, W]");
                };
                if !self.width_ok(at, "Conv2d out", *out) || !self.kernel_ok(at, *kernel, *stride) {
                    return None;
                }
                let (o, k, s) = (*out as usize, *kernel as usize, *stride as usize);
                let pad = padding.map_or(k / 2, |p| p as usize);
                let (Some(h2), Some(w2)) = (conv_out(h, k, s, pad), conv_out(w, k, s, pad)) else {
                    self.at_error(
                        at,
                        format!("kernel {k} is larger than the padded image {h}×{w}"),
                        format!("el kernel {k} es mayor que la imagen con relleno {h}×{w}"),
                    );
                    return None;
                };
                let mut n = PNode::new("conv2d", at, Sh::Img(o, h2, w2));
                n.extra_params = (o * c * k * k + if *bias { o } else { 0 }) as u64;
                n.macs = (o * h2 * w2 * c * k * k) as u64;
                Some(n)
            }
            Layer::Conv1d {
                out,
                kernel,
                stride,
                padding,
                bias,
            } => {
                let (c, len) = match sh {
                    Sh::Sig(c, l) => (c, l),
                    Sh::Seq(Some(n), d) => (d, n),
                    _ => return shape_error(self, "a signal [C, L]", "una señal [C, L]"),
                };
                if !self.width_ok(at, "Conv1d out", *out) || !self.kernel_ok(at, *kernel, *stride) {
                    return None;
                }
                let (o, k, s) = (*out as usize, *kernel as usize, *stride as usize);
                let pad = padding.map_or(k / 2, |p| p as usize);
                let Some(l2) = conv_out(len, k, s, pad) else {
                    self.at_error(
                        at,
                        format!("kernel {k} is longer than the padded signal ({len})"),
                        format!("el kernel {k} es más largo que la señal con relleno ({len})"),
                    );
                    return None;
                };
                let mut n = PNode::new("conv1d", at, Sh::Sig(o, l2));
                n.extra_params = (o * c * k + if *bias { o } else { 0 }) as u64;
                n.macs = (o * l2 * c * k) as u64;
                Some(n)
            }
            Layer::Norm2d { kind, groups } => {
                let c = match sh {
                    Sh::Img(c, _, _) | Sh::Sig(c, _) => c,
                    _ => {
                        return shape_error(self, "an image or a signal", "una imagen o una señal");
                    }
                };
                if *kind == Norm2dKind::Group {
                    let g = groups.map_or(32.min(c), |g| g as usize);
                    if g == 0 || c % g != 0 {
                        self.at_error(
                            at,
                            format!("groups ({g}) must divide the channels ({c})"),
                            format!("groups ({g}) debe dividir los canales ({c})"),
                        );
                        return None;
                    }
                }
                let mut n = PNode::new("norm2d", at, sh);
                n.extra_params = 2 * c as u64;
                Some(n)
            }
            Layer::Pool2d { kernel, stride, .. } => {
                let Sh::Img(c, h, w) = sh else {
                    return shape_error(self, "an image [C, H, W]", "una imagen [C, H, W]");
                };
                let s = stride.unwrap_or(*kernel);
                if !self.kernel_ok(at, *kernel, s) {
                    return None;
                }
                let (k, s) = (*kernel as usize, s as usize);
                let (Some(h2), Some(w2)) = (conv_out(h, k, s, 0), conv_out(w, k, s, 0)) else {
                    self.at_error(
                        at,
                        format!("pool kernel {k} is larger than the image {h}×{w}"),
                        format!("el kernel de pool {k} es mayor que la imagen {h}×{w}"),
                    );
                    return None;
                };
                Some(PNode::new("pool2d", at, Sh::Img(c, h2, w2)))
            }
            Layer::GlobalPool => match sh {
                Sh::Img(c, _, _) | Sh::Sig(c, _) => Some(PNode::new("global_pool", at, Sh::Vec(c))),
                _ => shape_error(self, "an image or a signal", "una imagen o una señal"),
            },
            Layer::Flatten => {
                let n = match sh {
                    Sh::Img(c, h, w) => c * h * w,
                    Sh::Sig(c, l) => c * l,
                    Sh::Seq(Some(n), d) => n * d,
                    Sh::Vec(d) => d,
                    _ => {
                        return shape_error(
                            self,
                            "a shape of known size",
                            "una forma de tamaño conocido",
                        );
                    }
                };
                Some(PNode::new("flatten", at, Sh::Vec(n)))
            }
            Layer::Upsample { factor } => {
                if *factor == 0 || *factor > 64 {
                    self.at_error(
                        at,
                        "Upsample factor must be 1 to 64",
                        "el factor de Upsample debe ir de 1 a 64",
                    );
                    return None;
                }
                let f = *factor as usize;
                match sh {
                    Sh::Img(c, h, w) => Some(PNode::new("upsample", at, Sh::Img(c, h * f, w * f))),
                    Sh::Sig(c, l) => Some(PNode::new("upsample", at, Sh::Sig(c, l * f))),
                    _ => shape_error(self, "an image or a signal", "una imagen o una señal"),
                }
            }
            Layer::UNet {
                channels,
                levels,
                blocks_per_level,
                attention_levels,
            } => {
                let Sh::Img(c, h, w) = sh else {
                    return shape_error(self, "an image [C, H, W]", "una imagen [C, H, W]");
                };
                if !self.width_ok(at, "UNet channels", *channels)
                    || *levels == 0
                    || *levels > 8
                    || *blocks_per_level == 0
                    || *blocks_per_level > 16
                {
                    self.at_error(
                        at,
                        "UNet needs levels 1–8 and blocks_per_level 1–16",
                        "UNet necesita levels de 1 a 8 y blocks_per_level de 1 a 16",
                    );
                    return None;
                }
                if let Some(bad) = attention_levels.iter().find(|&&a| a >= *levels) {
                    self.at_error(
                        at,
                        format!(
                            "attention level {bad} does not exist (levels 0 to {})",
                            levels - 1
                        ),
                        format!(
                            "el nivel de atención {bad} no existe (niveles de 0 a {})",
                            levels - 1
                        ),
                    );
                    return None;
                }
                let div = 1usize << (levels - 1);
                if h % div != 0 || w % div != 0 {
                    self.at_error(
                        at,
                        format!("the image size {h}×{w} must be divisible by {div} for {levels} levels"),
                        format!("el tamaño de la imagen {h}×{w} debe ser divisible por {div} para {levels} niveles"),
                    );
                    return None;
                }
                let (params, macs) = unet_cost(
                    c,
                    h,
                    w,
                    *channels as u64,
                    *levels,
                    *blocks_per_level,
                    attention_levels,
                );
                let mut n = PNode::new("unet", at, Sh::Img(c, h, w));
                n.extra_params = params;
                n.macs = macs;
                Some(n)
            }
        }
    }

    fn kernel_ok(&mut self, at: &At, kernel: u32, stride: u32) -> bool {
        if kernel == 0 || kernel > 64 || stride == 0 || stride > 64 {
            self.at_error(
                at,
                "kernel and stride must be 1 to 64",
                "kernel y stride deben ir de 1 a 64",
            );
            false
        } else {
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_tensors(
        &self,
        n: &mut PNode,
        at: &At,
        sub: &str,
        d: usize,
        h: usize,
        act: MlpActivation,
        bias: bool,
    ) {
        let lin = |n: &mut PNode, part: &str, o: usize, i: usize, std: f64| {
            n.t(
                at.name(&format!("{sub}{part}.weight")),
                vec![o, i],
                Init::Normal(std),
            );
            if bias {
                n.t(
                    at.name(&format!("{sub}{part}.bias")),
                    vec![o],
                    Init::Const(0.0),
                );
            }
        };
        if gated(act) {
            lin(n, "gate", h, d, 0.02);
        }
        lin(n, "up", h, d, 0.02);
        lin(n, "down", d, h, self.out_std);
    }

    /// Rules on the whole top level, once every layer planned.
    fn task_rules(&mut self, nodes: &[PNode]) {
        let layers = &self.spec.layers;
        let last = layers.last().expect("non-empty");
        match self.spec.task {
            Task::EmbeddingSgns => {
                if layers.len() != 1 {
                    self.error(
                        "embedding_sgns takes exactly one Embedding layer (its context table is implicit)",
                        "embedding_sgns lleva exactamente una capa Embedding (su tabla de contexto es implícita)",
                    );
                }
            }
            Task::EmbeddingContrastive | Task::Classifier => {
                if !self.pooled {
                    self.error(
                        "a sentence encoder or a classifier needs a MeanPool or ClsPool layer that turns the sequence into one vector",
                        "un codificador de frases o un clasificador necesita una capa MeanPool o ClsPool que convierta la secuencia en un vector",
                    );
                }
                if self.spec.task == Task::Classifier && !matches!(last, Layer::Linear { .. }) {
                    self.error(
                        "a classifier ends in a Linear layer (out = number of labels, or 0 for \"as many as the data has\")",
                        "un clasificador termina en una capa Linear (out = número de etiquetas, o 0 para «tantas como tengan los datos»)",
                    );
                }
            }
            Task::CausalLm => {
                if !matches!(last, Layer::LmHead { .. }) {
                    self.error(
                        "a language model ends in an LmHead layer",
                        "un modelo de lenguaje termina en una capa LmHead",
                    );
                }
            }
            Task::ImageClassifier => {
                if !matches!(nodes.last().map(|n| n.out), Some(Sh::Vec(_))) {
                    self.error(
                        "an image classifier ends in one vector of scores (GlobalPool or Flatten, then Linear)",
                        "un clasificador de imágenes termina en un vector de puntuaciones (GlobalPool o Flatten y luego Linear)",
                    );
                }
            }
            Task::ImageDiffusion | Task::SpeechToText => {}
        }
    }
}

pub(crate) fn gated(a: MlpActivation) -> bool {
    matches!(
        a,
        MlpActivation::Swiglu | MlpActivation::Geglu | MlpActivation::GegluExact
    )
}

fn conv_out(n: usize, k: usize, s: usize, pad: usize) -> Option<usize> {
    (n + 2 * pad).checked_sub(k).map(|x| x / s + 1)
}

/// Parameters and multiply-adds per example of a DDPM-style U-Net, as
/// documented in docs/ARCHITECTURE.md (§ Analysis).
fn unet_cost(
    c_in: usize,
    h: usize,
    w: usize,
    c0: u64,
    levels: u32,
    blocks: u32,
    attention: &[u32],
) -> (u64, u64) {
    let ci = c_in as u64;
    let temb = 4 * c0;
    let mut params = c0 * temb + temb + temb * temb + temb; // time MLP
    let mut macs = c0 * temb + temb * temb;
    let pos = |l: u32| ((h >> l) * (w >> l)) as u64;
    let res = |a: u64, b: u64| -> u64 {
        2 * a
            + 9 * a * b
            + b
            + 2 * b
            + 9 * b * b
            + b
            + temb * b
            + b
            + if a != b { a * b + b } else { 0 }
    };
    let res_macs = |a: u64, b: u64| 9 * a * b + 9 * b * b + if a != b { a * b } else { 0 };
    let attn = |c: u64| 2 * c + 4 * c * c + 4 * c;
    let ch = |l: u32| c0 << l;
    // in conv
    params += ci * c0 * 9 + c0;
    macs += pos(0) * ci * c0 * 9;
    for l in 0..levels {
        let mut prev = if l == 0 { c0 } else { ch(l - 1) };
        for _ in 0..blocks {
            params += res(prev, ch(l));
            macs += pos(l) * res_macs(prev, ch(l));
            if attention.contains(&l) {
                params += attn(ch(l));
                macs += pos(l) * 4 * ch(l) * ch(l) + 2 * pos(l) * pos(l) * ch(l);
            }
            prev = ch(l);
        }
        if l + 1 < levels {
            params += 9 * ch(l) * ch(l) + ch(l);
            macs += pos(l + 1) * 9 * ch(l) * ch(l);
        }
    }
    let top = ch(levels - 1);
    let deep = levels - 1;
    params += 2 * res(top, top) + attn(top);
    macs += pos(deep) * (2 * res_macs(top, top) + 4 * top * top) + 2 * pos(deep) * pos(deep) * top;
    for l in (0..levels).rev() {
        for _ in 0..blocks {
            params += res(2 * ch(l), ch(l));
            macs += pos(l) * res_macs(2 * ch(l), ch(l));
            if attention.contains(&l) {
                params += attn(ch(l));
                macs += pos(l) * 4 * ch(l) * ch(l) + 2 * pos(l) * pos(l) * ch(l);
            }
        }
        if l > 0 {
            params += 9 * ch(l) * ch(l - 1) + ch(l - 1);
            macs += pos(l - 1) * 9 * ch(l) * ch(l - 1);
        }
    }
    params += 2 * c0 + 9 * c0 * ci + ci;
    macs += pos(0) * 9 * c0 * ci;
    (params, macs)
}
