//! The built-in architectures the editor starts from (docs/ARCHITECTURE.md
//! § Template catalog), with their titles and descriptions in English and
//! Spanish, their parameters at `reference_vocab` (computed by the
//! analysis) and their recipe presets.
//!
//! The language models come in sizes that train on a laptop and keep the
//! architecture of the family they name. Where a family needs a block the
//! editor does not have, the template says what it approximates:
//! `phi-tiny` runs attention and MLP one after the other (Phi runs them in
//! parallel from one norm) with full RoPE (Phi rotates part of each head);
//! `olmo2-tiny` normalizes each head of q and k (OLMo 2 normalizes q and k
//! whole); `gemma-tiny` uses a plain RMSNorm weight (Gemma scales by
//! `1 + w`); `resnet18` downsamples without the 1×1 shortcut convolution;
//! `mobilenet-like` uses full 3×3 convolutions (no depthwise convolution in
//! the editor yet); `dit-tiny` leaves out the timestep and class
//! conditioning (adaLN).
//!
//! The `quick` preset of a language model is a demo that shows the loss and
//! the perplexity falling within minutes on a laptop CPU: windows of 128
//! tokens, a 4,096-token byte BPE (characters for `char-lm`), small batches.
//! `balanced` trains longer on longer windows; `quality` is for a GPU.

use std::collections::BTreeMap;

use cav_studio_proto::{
    Activation, AnalyzeRequest, ArchitectureSpec, DatasetKind, EngineKind, InputSpec, Layer,
    LmParams, MlpActivation, Norm2dKind, NormKind, PoolKind, Recipe, RnnCell, Rope, Task, Template,
    TemplateFamily, TokenizerKind, TokenizerSpec, defaults,
};

use crate::Lang;
use crate::analyze::analyze;

/// Vocabulary of the parameter counts of word-tokenizer templates.
pub const REFERENCE_VOCAB: u32 = 5_000;
/// Vocabulary of the parameter counts of language models (the default BPE).
pub const LM_REFERENCE_VOCAB: u32 = 4_096;
/// Vocabulary of the parameter count of `char-lm`.
pub const CHAR_REFERENCE_VOCAB: u32 = 128;
/// Windows of the `quick` language-model preset.
pub const QUICK_SEQ_LEN: u32 = 128;

struct T {
    id: &'static str,
    family: TemplateFamily,
    task: Task,
    title: (&'static str, &'static str),
    description: (&'static str, &'static str),
    tags: &'static [&'static str],
    input: Option<InputSpec>,
    layers: Vec<Layer>,
    vocab: u32,
    tokenizer: TokenizerKind,
    schema: u32,
    /// Scales the inner learning rate of the language-model presets.
    lr_scale: f64,
}

impl T {
    fn new(
        id: &'static str,
        family: TemplateFamily,
        task: Task,
        title: (&'static str, &'static str),
        description: (&'static str, &'static str),
        tags: &'static [&'static str],
        layers: Vec<Layer>,
    ) -> T {
        let lm = task == Task::CausalLm;
        T {
            id,
            family,
            task,
            title,
            description,
            tags,
            input: None,
            layers,
            vocab: if lm {
                LM_REFERENCE_VOCAB
            } else {
                REFERENCE_VOCAB
            },
            tokenizer: if lm {
                TokenizerKind::ByteBpe
            } else {
                TokenizerKind::Word
            },
            schema: 2,
            lr_scale: 1.0,
        }
    }

    fn input(self, input: InputSpec) -> T {
        T {
            input: Some(input),
            ..self
        }
    }
}

fn emb(dim: u32) -> Layer {
    Layer::Embedding {
        dim,
        scale_by_sqrt_dim: false,
    }
}

fn rms(eps: f32) -> Layer {
    Layer::Norm {
        kind: NormKind::Rms,
        eps,
    }
}

fn ln() -> Layer {
    Layer::Norm {
        kind: NormKind::Layer,
        eps: 1e-5,
    }
}

fn linear(out: u32) -> Layer {
    Layer::Linear { out, bias: true }
}

fn act(function: Activation) -> Layer {
    Layer::Activation { function }
}

#[derive(Clone, Copy, Default)]
struct A {
    heads: u32,
    kv: u32,
    head_dim: Option<u32>,
    causal: bool,
    rope: Option<f32>,
    qk_norm: bool,
    bias: bool,
    window: Option<u32>,
}

fn attn(a: A) -> Layer {
    Layer::Attention {
        heads: a.heads,
        kv_heads: a.kv,
        head_dim: a.head_dim,
        causal: a.causal,
        rope: a.rope.map(|theta| Rope { theta }),
        qk_norm: a.qk_norm,
        bias: a.bias,
        window: a.window,
        window_ahead: None,
    }
}

fn mlp(hidden: u32, activation: MlpActivation, bias: bool) -> Layer {
    Layer::Mlp {
        hidden,
        activation,
        bias,
    }
}

fn moe(experts: u32, top_k: u32, hidden: u32, shared_experts: u32) -> Layer {
    Layer::Moe {
        experts,
        top_k,
        hidden,
        activation: MlpActivation::Swiglu,
        shared_experts,
    }
}

fn res(layers: Vec<Layer>) -> Layer {
    Layer::Residual { layers }
}

fn repeat(count: u32, layers: Vec<Layer>) -> Layer {
    Layer::Repeat { count, layers }
}

fn head(tie_embeddings: bool) -> Layer {
    Layer::LmHead { tie_embeddings }
}

/// A pre-norm block: `x + attn(norm(x))`, then `x + ffn(norm(x))`.
fn pre_norm(norm: &Layer, attention: Layer, ffn: Layer) -> Vec<Layer> {
    vec![
        res(vec![norm.clone(), attention]),
        res(vec![norm.clone(), ffn]),
    ]
}

/// A post-norm encoder block (BERT): `norm(x + attn(x))`, `norm(x + ffn(x))`.
fn post_norm(attention: Layer, ffn: Layer) -> Vec<Layer> {
    vec![res(vec![attention]), ln(), res(vec![ffn]), ln()]
}

fn decoder(dim: u32, n: u32, block: Vec<Layer>, norm: Layer, tied: bool) -> Vec<Layer> {
    vec![emb(dim), repeat(n, block), norm, head(tied)]
}

fn conv(out: u32, kernel: u32, stride: u32, bias: bool) -> Layer {
    Layer::Conv2d {
        out,
        kernel,
        stride,
        padding: None,
        bias,
    }
}

fn conv1d(out: u32, stride: u32) -> Layer {
    Layer::Conv1d {
        out,
        kernel: 3,
        stride,
        padding: None,
        bias: true,
    }
}

fn bn() -> Layer {
    Layer::Norm2d {
        kind: Norm2dKind::Batch,
        groups: None,
    }
}

fn pool(kind: PoolKind, kernel: u32, stride: u32) -> Layer {
    Layer::Pool2d {
        kind,
        kernel,
        stride: Some(stride),
    }
}

fn image(channels: u32, height: u32, width: u32) -> InputSpec {
    InputSpec::Image {
        channels,
        height,
        width,
    }
}

fn mamba(norm: &Layer) -> Layer {
    res(vec![
        norm.clone(),
        Layer::Ssm {
            state: 16,
            conv: 4,
            expand: 2,
        },
    ])
}

fn catalog() -> Vec<T> {
    use Activation::{Gelu, Relu, Tanh};
    use MlpActivation::{Geglu, Swiglu};
    use TemplateFamily as F;
    let gelu = MlpActivation::Gelu;
    let llama = A {
        heads: 4,
        kv: 2,
        causal: true,
        rope: Some(10_000.0),
        ..A::default()
    };
    let enc = |heads| A {
        heads,
        kv: heads,
        bias: true,
        ..A::default()
    };
    let r = rms(1e-5);
    let lm = Task::CausalLm;

    vec![
        // ── embedding ──
        T {
            schema: 1,
            ..T::new(
                "word2vec",
                F::Embedding,
                Task::EmbeddingSgns,
                ("Word embeddings (word2vec)", "Embeddings de palabras (word2vec)"),
                (
                    "Skip-gram with negative sampling: words that appear in the same contexts end up close. Trains on plain text.",
                    "Skip-gram con muestreo negativo: las palabras que aparecen en los mismos contextos acaban cerca. Se entrena con texto.",
                ),
                &["sgns", "word2vec"],
                vec![emb(64)],
            )
        },
        T {
            schema: 1,
            ..T::new(
                "sentence-encoder",
                F::Embedding,
                Task::EmbeddingContrastive,
                ("Sentence encoder", "Codificador de frases"),
                (
                    "Averages word vectors and refines them with two layers; trained so the two texts of a pair land close and the others far (in-batch InfoNCE). Trains on pairs.",
                    "Promedia los vectores de las palabras y los ajusta con dos capas; aprende a acercar los dos textos de cada par y a alejar el resto (InfoNCE dentro del lote). Se entrena con pares.",
                ),
                &["infonce", "mean-pool"],
                vec![
                    emb(128),
                    Layer::MeanPool,
                    linear(128),
                    act(Gelu),
                    linear(128),
                    Layer::L2Normalize,
                ],
            )
        },
        T::new(
            "minilm-encoder",
            F::Embedding,
            Task::EmbeddingContrastive,
            ("MiniLM-style encoder", "Codificador tipo MiniLM"),
            (
                "A small bidirectional transformer whose token outputs are averaged into one normalized vector per text, like MiniLM sentence embeddings. Trains on pairs.",
                "Un transformer bidireccional pequeño cuyas salidas se promedian en un vector normalizado por texto, como los embeddings de frases de MiniLM. Se entrena con pares.",
            ),
            &["attention", "post-norm", "infonce"],
            vec![
                emb(128),
                Layer::PositionalEmbedding { max_len: 256 },
                ln(),
                repeat(4, post_norm(attn(enc(4)), mlp(512, gelu, true))),
                Layer::MeanPool,
                Layer::L2Normalize,
            ],
        ),
        // ── classifier ──
        T {
            schema: 1,
            ..T::new(
                "bow-classifier",
                F::Classifier,
                Task::Classifier,
                ("Text classifier (bag of words)", "Clasificador de textos (bolsa de palabras)"),
                (
                    "Averages word vectors and classifies them with a small network; the last layer has one output per label. Trains on labeled texts.",
                    "Promedia los vectores de las palabras y los clasifica con una red pequeña; la última capa tiene una salida por etiqueta. Se entrena con textos etiquetados.",
                ),
                &["mean-pool"],
                vec![emb(64), Layer::MeanPool, linear(64), act(Relu), linear(0)],
            )
        },
        T::new(
            "transformer-classifier",
            F::Classifier,
            Task::Classifier,
            ("Transformer text classifier", "Clasificador de textos con transformer"),
            (
                "Two pre-norm attention blocks read the words in context before averaging them and choosing a label. Trains on labeled texts.",
                "Dos bloques de atención con normalización previa leen las palabras en contexto antes de promediarlas y elegir una etiqueta. Se entrena con textos etiquetados.",
            ),
            &["attention", "pre-norm"],
            vec![
                emb(64),
                Layer::PositionalEmbedding { max_len: 256 },
                repeat(2, pre_norm(&ln(), attn(enc(4)), mlp(256, gelu, true))),
                ln(),
                Layer::MeanPool,
                linear(0),
            ],
        ),
        T::new(
            "lstm-classifier",
            F::Classifier,
            Task::Classifier,
            ("LSTM text classifier", "Clasificador de textos con LSTM"),
            (
                "An LSTM reads the text word by word; its outputs are averaged and classified. Trains on labeled texts.",
                "Una LSTM lee el texto palabra a palabra; sus salidas se promedian y se clasifican. Se entrena con textos etiquetados.",
            ),
            &["lstm", "recurrent"],
            vec![
                emb(64),
                Layer::Recurrent {
                    cell: RnnCell::Lstm,
                    hidden: 128,
                },
                Layer::MeanPool,
                linear(0),
            ],
        ),
        // ── llm ──
        T::new(
            "gpt2-tiny",
            F::Llm,
            lm,
            ("GPT-2 tiny", "GPT-2 mini"),
            (
                "A small GPT-2: learned positions, LayerNorm, GELU MLP, multi-head attention and an output layer tied to the embeddings.",
                "Un GPT-2 pequeño: posiciones aprendidas, LayerNorm, MLP con GELU, atención multicabeza y capa de salida atada a los embeddings.",
            ),
            &["gpt-2", "mha", "learned-positions", "gelu", "tied"],
            vec![
                emb(128),
                Layer::PositionalEmbedding { max_len: 512 },
                repeat(
                    4,
                    pre_norm(
                        &ln(),
                        attn(A {
                            kv: 4,
                            rope: None,
                            bias: true,
                            ..llama
                        }),
                        mlp(512, gelu, true),
                    ),
                ),
                ln(),
                head(true),
            ],
        ),
        T::new(
            "llama-tiny",
            F::Llm,
            lm,
            ("Llama tiny", "Llama mini"),
            (
                "A small Llama: RMSNorm, rotary positions, grouped-query attention and a SwiGLU MLP.",
                "Un Llama pequeño: RMSNorm, posiciones rotatorias, atención con consultas agrupadas y MLP SwiGLU.",
            ),
            &["llama", "rope", "gqa", "swiglu", "rmsnorm"],
            decoder(128, 4, pre_norm(&r, attn(llama), mlp(384, Swiglu, false)), r.clone(), false),
        ),
        T::new(
            "qwen3-tiny",
            F::Llm,
            lm,
            ("Qwen3 tiny", "Qwen3 mini"),
            (
                "A small Qwen3: like Llama, plus an RMS norm on each query and key head, and an output layer tied to the embeddings.",
                "Un Qwen3 pequeño: como Llama, con una norma RMS en cada cabeza de consulta y de clave, y la capa de salida atada a los embeddings.",
            ),
            &["qwen3", "rope", "gqa", "swiglu", "qk-norm", "tied"],
            decoder(
                128,
                4,
                pre_norm(
                    &rms(1e-6),
                    attn(A {
                        qk_norm: true,
                        rope: Some(1_000_000.0),
                        ..llama
                    }),
                    mlp(384, Swiglu, false),
                ),
                rms(1e-6),
                true,
            ),
        ),
        T::new(
            "mistral-tiny",
            F::Llm,
            lm,
            ("Mistral tiny", "Mistral mini"),
            (
                "A small Mistral: like Llama, with sliding-window attention so each token sees only the last 64.",
                "Un Mistral pequeño: como Llama, con atención de ventana deslizante para que cada token vea solo los 64 últimos.",
            ),
            &["mistral", "rope", "gqa", "swiglu", "sliding-window"],
            decoder(
                128,
                4,
                pre_norm(
                    &r,
                    attn(A {
                        window: Some(64),
                        ..llama
                    }),
                    mlp(384, Swiglu, false),
                ),
                r.clone(),
                false,
            ),
        ),
        T::new(
            "gemma-tiny",
            F::Llm,
            lm,
            ("Gemma tiny", "Gemma mini"),
            (
                "A small Gemma: embeddings scaled by √d, multi-query attention, a GeGLU MLP and an output layer tied to the embeddings.",
                "Un Gemma pequeño: embeddings escalados por √d, atención multiconsulta, MLP GeGLU y capa de salida atada a los embeddings.",
            ),
            &["gemma", "rope", "mqa", "geglu", "tied"],
            vec![
                Layer::Embedding {
                    dim: 128,
                    scale_by_sqrt_dim: true,
                },
                repeat(
                    4,
                    pre_norm(
                        &rms(1e-6),
                        attn(A {
                            kv: 1,
                            head_dim: Some(32),
                            ..llama
                        }),
                        mlp(512, Geglu, false),
                    ),
                ),
                rms(1e-6),
                head(true),
            ],
        ),
        T::new(
            "phi-tiny",
            F::Llm,
            lm,
            ("Phi tiny", "Phi mini"),
            (
                "A small Phi-style model: LayerNorm, rotary positions, a GELU MLP and biases. Phi runs attention and MLP in parallel; here they run one after the other.",
                "Un modelo pequeño al estilo Phi: LayerNorm, posiciones rotatorias, MLP con GELU y sesgos. Phi ejecuta la atención y el MLP en paralelo; aquí van uno detrás de otro.",
            ),
            &["phi", "rope", "mha", "gelu", "approximation"],
            decoder(
                128,
                4,
                pre_norm(
                    &ln(),
                    attn(A {
                        kv: 4,
                        bias: true,
                        ..llama
                    }),
                    mlp(512, gelu, true),
                ),
                ln(),
                false,
            ),
        ),
        T::new(
            "olmo2-tiny",
            F::Llm,
            lm,
            ("OLMo 2 tiny", "OLMo 2 mini"),
            (
                "A small OLMo 2: the norm comes after attention and after the MLP inside each residual, with RMS-normalized queries and keys and a SwiGLU MLP.",
                "Un OLMo 2 pequeño: la norma va después de la atención y del MLP dentro de cada residual, con consultas y claves normalizadas y MLP SwiGLU.",
            ),
            &["olmo2", "rope", "post-norm", "qk-norm", "swiglu"],
            decoder(
                128,
                4,
                vec![
                    res(vec![
                        attn(A {
                            kv: 4,
                            qk_norm: true,
                            rope: Some(500_000.0),
                            ..llama
                        }),
                        rms(1e-6),
                    ]),
                    res(vec![mlp(384, Swiglu, false), rms(1e-6)]),
                ],
                rms(1e-6),
                false,
            ),
        ),
        T::new(
            "smollm-small",
            F::Llm,
            lm,
            ("SmolLM small", "SmolLM pequeño"),
            (
                "A deeper, narrower Llama-style model of about 30 million parameters, like SmolLM: 32 blocks of width 288. Best on a GPU.",
                "Un modelo al estilo Llama más profundo y estrecho, de unos 30 millones de parámetros, como SmolLM: 32 bloques de ancho 288. Mejor con una GPU.",
            ),
            &["smollm", "rope", "gqa", "swiglu", "tied", "≈30M"],
            decoder(
                288,
                32,
                pre_norm(
                    &r,
                    attn(A {
                        heads: 9,
                        kv: 3,
                        ..llama
                    }),
                    mlp(768, Swiglu, false),
                ),
                r.clone(),
                true,
            ),
        ),
        T {
            vocab: CHAR_REFERENCE_VOCAB,
            tokenizer: TokenizerKind::Char,
            ..T::new(
                "char-lm",
                F::Llm,
                lm,
                ("Character language model", "Modelo de lenguaje de caracteres"),
                (
                    "A small Llama-style decoder that writes one character at a time; quick to train, and you can watch it learn to spell.",
                    "Un decodificador pequeño al estilo Llama que escribe carácter a carácter; se entrena rápido y se ve cómo aprende a escribir palabras.",
                ),
                &["char", "rope", "swiglu", "tied"],
                decoder(128, 4, pre_norm(&r, attn(llama), mlp(384, Swiglu, false)), r.clone(), true),
            )
        },
        // Without normalization layers the recurrent model needs a larger
        // step to leave the unigram plateau early (measured on the stories).
        T {
            lr_scale: 3.0,
            ..T::new(
                "lstm-lm",
                F::Llm,
                lm,
                ("LSTM language model", "Modelo de lenguaje LSTM"),
                (
                    "Two LSTM layers predict the next token: the classic recurrent language model, with no attention.",
                    "Dos capas LSTM predicen el siguiente token: el modelo de lenguaje recurrente clásico, sin atención.",
                ),
                &["lstm", "recurrent"],
                vec![
                    emb(128),
                    Layer::Recurrent {
                        cell: RnnCell::Lstm,
                        hidden: 256,
                    },
                    Layer::Dropout { p: 0.1 },
                    Layer::Recurrent {
                        cell: RnnCell::Lstm,
                        hidden: 256,
                    },
                    head(false),
                ],
            )
        },
        // ── moe ──
        T::new(
            "mixtral-tiny",
            F::Moe,
            lm,
            ("Mixtral tiny", "Mixtral mini"),
            (
                "A small Mixtral: a Llama-style decoder whose MLP is 8 SwiGLU experts, of which each token uses 2.",
                "Un Mixtral pequeño: un decodificador al estilo Llama cuyo MLP son 8 expertos SwiGLU, de los que cada token usa 2.",
            ),
            &["mixtral", "moe", "top-2", "rope", "gqa"],
            decoder(128, 4, pre_norm(&r, attn(llama), moe(8, 2, 256, 0)), r.clone(), false),
        ),
        T::new(
            "deepseek-moe-tiny",
            F::Moe,
            lm,
            ("DeepSeekMoE tiny", "DeepSeekMoE mini"),
            (
                "Many small experts (16, with 4 per token) plus one shared expert that every token uses, as in DeepSeekMoE; the first block keeps a dense MLP.",
                "Muchos expertos pequeños (16, con 4 por token) y uno compartido que usan todos los tokens, como en DeepSeekMoE; el primer bloque mantiene un MLP denso.",
            ),
            &["deepseek", "moe", "fine-grained", "shared-expert", "rope"],
            vec![
                emb(128),
                res(vec![r.clone(), attn(A { kv: 4, ..llama })]),
                res(vec![r.clone(), mlp(384, Swiglu, false)]),
                repeat(3, pre_norm(&r, attn(A { kv: 4, ..llama }), moe(16, 4, 64, 1))),
                r.clone(),
                head(false),
            ],
        ),
        T::new(
            "qwen-moe-tiny",
            F::Moe,
            lm,
            ("Qwen MoE tiny", "Qwen MoE mini"),
            (
                "A small Qwen3-MoE: normalized query and key heads, and 32 narrow SwiGLU experts with 4 per token.",
                "Un Qwen3-MoE pequeño: cabezas de consulta y de clave normalizadas y 32 expertos SwiGLU estrechos, 4 por token.",
            ),
            &["qwen", "moe", "qk-norm", "rope", "gqa"],
            decoder(
                128,
                4,
                pre_norm(
                    &rms(1e-6),
                    attn(A {
                        qk_norm: true,
                        rope: Some(1_000_000.0),
                        ..llama
                    }),
                    moe(32, 4, 64, 0),
                ),
                rms(1e-6),
                false,
            ),
        ),
        // ── ssm ──
        T::new(
            "mamba-tiny",
            F::Ssm,
            lm,
            ("Mamba tiny", "Mamba mini"),
            (
                "A small Mamba: selective state-space blocks instead of attention, so the cost grows linearly with the length of the text.",
                "Un Mamba pequeño: bloques de espacio de estados selectivos en lugar de atención, así el coste crece de forma lineal con la longitud del texto.",
            ),
            &["mamba", "ssm", "tied"],
            vec![emb(128), repeat(4, vec![mamba(&r)]), r.clone(), head(true)],
        ),
        T::new(
            "jamba-tiny",
            F::Ssm,
            lm,
            ("Jamba tiny", "Jamba mini"),
            (
                "A small Jamba-style hybrid: Mamba blocks with one attention block among them, and mixture-of-experts MLPs in every other block.",
                "Un híbrido pequeño al estilo Jamba: bloques Mamba con un bloque de atención entre ellos y MLP de mezcla de expertos en uno de cada dos bloques.",
            ),
            &["jamba", "ssm", "hybrid", "moe"],
            vec![
                emb(128),
                mamba(&r),
                res(vec![r.clone(), mlp(384, Swiglu, false)]),
                mamba(&r),
                res(vec![r.clone(), moe(4, 2, 256, 0)]),
                res(vec![r.clone(), attn(A { rope: None, ..llama })]),
                res(vec![r.clone(), mlp(384, Swiglu, false)]),
                mamba(&r),
                res(vec![r.clone(), moe(4, 2, 256, 0)]),
                r.clone(),
                head(false),
            ],
        ),
        // ── encoder ──
        T::new(
            "bert-tiny",
            F::Encoder,
            Task::Classifier,
            ("BERT tiny", "BERT mini"),
            (
                "A small BERT: bidirectional attention with learned positions and a norm after each block; its outputs are averaged and classified. Trains on labeled texts.",
                "Un BERT pequeño: atención bidireccional con posiciones aprendidas y una norma tras cada bloque; sus salidas se promedian y se clasifican. Se entrena con textos etiquetados.",
            ),
            &["bert", "bidirectional", "post-norm"],
            vec![
                emb(128),
                Layer::PositionalEmbedding { max_len: 256 },
                ln(),
                repeat(2, post_norm(attn(enc(2)), mlp(512, gelu, true))),
                Layer::MeanPool,
                linear(128),
                act(Tanh),
                linear(0),
            ],
        ),
        // ── vision (design only) ──
        T::new(
            "mlp-mnist",
            F::Vision,
            Task::ImageClassifier,
            ("MLP for MNIST", "MLP para MNIST"),
            (
                "Flattens a 28×28 digit and classifies it with two hidden layers.",
                "Aplana un dígito de 28×28 y lo clasifica con dos capas ocultas.",
            ),
            &["mlp", "mnist"],
            vec![
                Layer::Flatten,
                linear(256),
                act(Relu),
                linear(128),
                act(Relu),
                linear(10),
            ],
        )
        .input(image(1, 28, 28)),
        T::new(
            "lenet5",
            F::Vision,
            Task::ImageClassifier,
            ("LeNet-5", "LeNet-5"),
            (
                "The classic convolutional network for digits: two stages of convolution and pooling, then three dense layers.",
                "La red convolucional clásica para dígitos: dos etapas de convolución y submuestreo y luego tres capas densas.",
            ),
            &["cnn", "mnist"],
            vec![
                Layer::Conv2d {
                    out: 6,
                    kernel: 5,
                    stride: 1,
                    padding: Some(2),
                    bias: true,
                },
                act(Tanh),
                pool(PoolKind::Avg, 2, 2),
                Layer::Conv2d {
                    out: 16,
                    kernel: 5,
                    stride: 1,
                    padding: Some(0),
                    bias: true,
                },
                act(Tanh),
                pool(PoolKind::Avg, 2, 2),
                Layer::Flatten,
                linear(120),
                act(Tanh),
                linear(84),
                act(Tanh),
                linear(10),
            ],
        )
        .input(image(1, 28, 28)),
        T::new(
            "resnet18",
            F::Vision,
            Task::ImageClassifier,
            ("ResNet-18", "ResNet-18"),
            (
                "Residual convolution blocks in four stages for 224×224 images. Here the downsampling blocks have no 1×1 shortcut.",
                "Bloques convolucionales residuales en cuatro etapas para imágenes de 224×224. Aquí los bloques que reducen la resolución no tienen el atajo de 1×1.",
            ),
            &["cnn", "residual", "imagenet", "approximation"],
            {
                let block = |c| {
                    [
                        res(vec![
                            conv(c, 3, 1, false),
                            bn(),
                            act(Relu),
                            conv(c, 3, 1, false),
                            bn(),
                        ]),
                        act(Relu),
                    ]
                };
                let down = |c| {
                    [
                        conv(c, 3, 2, false),
                        bn(),
                        act(Relu),
                        conv(c, 3, 1, false),
                        bn(),
                        act(Relu),
                    ]
                };
                let mut l = vec![
                    Layer::Conv2d {
                        out: 64,
                        kernel: 7,
                        stride: 2,
                        padding: Some(3),
                        bias: false,
                    },
                    bn(),
                    act(Relu),
                    pool(PoolKind::Max, 2, 2),
                ];
                l.extend(block(64));
                l.extend(block(64));
                for c in [128, 256, 512] {
                    l.extend(down(c));
                    l.extend(block(c));
                }
                l.extend([Layer::GlobalPool, linear(1000)]);
                l
            },
        )
        .input(image(3, 224, 224)),
        T::new(
            "vgg11",
            F::Vision,
            Task::ImageClassifier,
            ("VGG-11", "VGG-11"),
            (
                "Eight 3×3 convolutions with max pooling between stages, then three large dense layers.",
                "Ocho convoluciones de 3×3 con max pooling entre etapas y luego tres capas densas grandes.",
            ),
            &["cnn", "imagenet"],
            {
                let mut l = Vec::new();
                for stage in [&[64][..], &[128], &[256, 256], &[512, 512], &[512, 512]] {
                    for &c in stage {
                        l.extend([conv(c, 3, 1, true), act(Relu)]);
                    }
                    l.push(pool(PoolKind::Max, 2, 2));
                }
                l.extend([
                    Layer::Flatten,
                    linear(4096),
                    act(Relu),
                    Layer::Dropout { p: 0.5 },
                    linear(4096),
                    act(Relu),
                    Layer::Dropout { p: 0.5 },
                    linear(1000),
                ]);
                l
            },
        )
        .input(image(3, 224, 224)),
        T::new(
            "mobilenet-like",
            F::Vision,
            Task::ImageClassifier,
            ("MobileNet-like CNN", "CNN tipo MobileNet"),
            (
                "A compact network for small devices: stride-2 convolutions between 1×1 expansions and projections. The editor has no depthwise convolution yet, so the 3×3 convolutions are full ones.",
                "Una red compacta para dispositivos pequeños: convoluciones de paso 2 entre expansiones y proyecciones de 1×1. El editor aún no tiene convolución por canal, así que las de 3×3 son completas.",
            ),
            &["cnn", "mobile", "approximation"],
            {
                let mut l = vec![conv(16, 3, 2, false), bn(), act(Relu)];
                for (expand, out) in [(32, 24), (64, 32), (128, 64), (192, 96)] {
                    l.extend([
                        conv(expand, 1, 1, false),
                        bn(),
                        act(Relu),
                        conv(expand, 3, 2, false),
                        bn(),
                        act(Relu),
                        conv(out, 1, 1, false),
                        bn(),
                    ]);
                }
                l.extend([Layer::GlobalPool, linear(10)]);
                l
            },
        )
        .input(image(3, 96, 96)),
        T::new(
            "vit-tiny",
            F::Vision,
            Task::ImageClassifier,
            ("ViT tiny", "ViT mini"),
            (
                "A Vision Transformer: the image is cut into 16×16 patches that go through twelve attention blocks.",
                "Un Vision Transformer: la imagen se corta en parches de 16×16 que pasan por doce bloques de atención.",
            ),
            &["vit", "attention", "patches"],
            vec![
                Layer::PatchEmbed { patch: 16, dim: 192 },
                Layer::PositionalEmbedding { max_len: 196 },
                repeat(12, pre_norm(&ln(), attn(enc(3)), mlp(768, gelu, true))),
                ln(),
                Layer::MeanPool,
                linear(1000),
            ],
        )
        .input(image(3, 224, 224)),
        // ── audio (design only) ──
        T::new(
            "wav2vec2-ctc-tiny",
            F::Audio,
            Task::SpeechToText,
            (
                "Speech recognizer (wav2vec 2.0-style, CTC)",
                "Reconocedor de voz (estilo wav2vec 2.0, CTC)",
            ),
            (
                "A convolutional front end shortens the spectrogram, a transformer encoder reads it and a CTC head writes characters.",
                "Una etapa convolucional acorta el espectrograma, un codificador transformer lo lee y una cabeza CTC escribe caracteres.",
            ),
            &["ctc", "conv", "attention"],
            vec![
                conv1d(256, 2),
                act(Gelu),
                conv1d(256, 2),
                act(Gelu),
                ln(),
                repeat(4, pre_norm(&ln(), attn(enc(4)), mlp(1024, gelu, true))),
                ln(),
                linear(32),
            ],
        )
        .input(InputSpec::Audio {
            mels: 80,
            frames: 1000,
        }),
        T::new(
            "audio-cnn",
            F::Audio,
            Task::SpeechToText,
            ("Keyword spotter (CNN)", "Detector de palabras clave (CNN)"),
            (
                "One-dimensional convolutions over a short spectrogram pick out one of 35 spoken words.",
                "Convoluciones de una dimensión sobre un espectrograma corto reconocen una de 35 palabras habladas.",
            ),
            &["cnn", "keywords"],
            vec![
                conv1d(64, 1),
                act(Relu),
                conv1d(128, 2),
                act(Relu),
                conv1d(128, 2),
                act(Relu),
                Layer::MeanPool,
                linear(35),
            ],
        )
        .input(InputSpec::Audio {
            mels: 40,
            frames: 100,
        }),
        // ── diffusion (design only) ──
        T::new(
            "ddpm-unet",
            F::Diffusion,
            Task::ImageDiffusion,
            ("DDPM U-Net", "U-Net de DDPM"),
            (
                "The denoising U-Net of DDPM for 32×32 images: three resolutions, two residual blocks at each, attention at 16×16.",
                "La U-Net de DDPM que quita el ruido de imágenes de 32×32: tres resoluciones, dos bloques residuales en cada una y atención a 16×16.",
            ),
            &["unet", "ddpm"],
            vec![Layer::UNet {
                channels: 64,
                levels: 3,
                blocks_per_level: 2,
                attention_levels: vec![1],
            }],
        )
        .input(image(3, 32, 32)),
        T::new(
            "dit-tiny",
            F::Diffusion,
            Task::ImageDiffusion,
            ("DiT tiny", "DiT mini"),
            (
                "A diffusion transformer on 32×32 latents cut into 2×2 patches. The timestep and class conditioning (adaLN) is left out.",
                "Un transformer de difusión sobre latentes de 32×32 cortados en parches de 2×2. Se deja fuera el condicionamiento por paso y por clase (adaLN).",
            ),
            &["dit", "attention", "patches", "approximation"],
            vec![
                Layer::PatchEmbed { patch: 2, dim: 192 },
                Layer::PositionalEmbedding { max_len: 256 },
                repeat(6, pre_norm(&ln(), attn(enc(3)), mlp(768, gelu, true))),
                ln(),
                linear(32),
            ],
        )
        .input(image(4, 32, 32)),
    ]
}

/// The `quick`, `balanced` and `quality` recipes of a language model whose
/// positions are bounded by `max_positions` (when they are).
pub fn lm_presets(
    tokenizer: TokenizerKind,
    max_positions: Option<u32>,
) -> BTreeMap<String, Recipe> {
    let base = defaults::presets(Task::CausalLm);
    let tok = TokenizerSpec {
        kind: tokenizer,
        vocab_size: 4096,
    };
    let seq = |s: u32| {
        Some(LmParams {
            seq_len: max_positions.map_or(s, |m| s.min(m)),
        })
    };
    let quick = Recipe {
        rounds: 12,
        inner_steps: 40,
        global_batch: 16,
        inner_lr: 0.003,
        warmup_rounds: 1,
        tokenizer: tok.clone(),
        lm: seq(QUICK_SEQ_LEN),
        ..base["quick"].clone()
    };
    let balanced = Recipe {
        inner_lr: 0.002,
        tokenizer: tok.clone(),
        lm: seq(256),
        ..base["balanced"].clone()
    };
    let quality = Recipe {
        global_batch: 128,
        inner_lr: 0.001,
        tokenizer: tok,
        lm: seq(512),
        ..base["quality"].clone()
    };
    BTreeMap::from([
        ("quick".to_string(), quick),
        ("balanced".to_string(), balanced),
        ("quality".to_string(), quality),
    ])
}

/// Every template, in catalog order, with its texts in `lang`.
pub fn all(lang: Lang) -> Vec<Template> {
    catalog()
        .into_iter()
        .map(|t| {
            let title = lang.t(t.title.0, t.title.1);
            let spec = ArchitectureSpec {
                schema: t.schema,
                name: title.clone(),
                task: t.task,
                input: t.input,
                layers: t.layers,
            };
            let trainable = crate::analyze::token_input(t.task);
            let a = analyze(
                &AnalyzeRequest {
                    spec: spec.clone(),
                    vocab_size: t.vocab,
                    num_labels: (t.task == Task::Classifier).then_some(2),
                    recipe: None,
                },
                Lang::En,
            );
            let presets = match t.task {
                Task::CausalLm => {
                    let mut p = lm_presets(
                        t.tokenizer,
                        crate::net::max_positions(&spec).map(|m| m as u32),
                    );
                    for r in p.values_mut() {
                        r.inner_lr *= t.lr_scale;
                    }
                    p
                }
                _ if trainable => defaults::presets(t.task),
                _ => BTreeMap::new(),
            };
            let dataset_kind = match t.task {
                Task::EmbeddingSgns | Task::CausalLm => Some(DatasetKind::Text),
                Task::EmbeddingContrastive => Some(DatasetKind::Pairs),
                Task::Classifier => Some(DatasetKind::Labeled),
                _ => None,
            };
            Template {
                id: t.id.to_string(),
                title,
                description: lang.t(t.description.0, t.description.1),
                family: t.family,
                tags: t.tags.iter().map(|s| s.to_string()).collect(),
                params: a.params,
                reference_vocab: t.vocab,
                trainable_with: if trainable && a.valid {
                    vec![EngineKind::Native, EngineKind::Pytorch]
                } else {
                    vec![]
                },
                spec,
                dataset_kind,
                presets,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::spec_errors;

    #[test]
    fn templates_are_valid_and_have_presets() {
        let t = all(Lang::En);
        let ids: Vec<&str> = t.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "word2vec",
                "sentence-encoder",
                "minilm-encoder",
                "bow-classifier",
                "transformer-classifier",
                "lstm-classifier",
                "gpt2-tiny",
                "llama-tiny",
                "qwen3-tiny",
                "mistral-tiny",
                "gemma-tiny",
                "phi-tiny",
                "olmo2-tiny",
                "smollm-small",
                "char-lm",
                "lstm-lm",
                "mixtral-tiny",
                "deepseek-moe-tiny",
                "qwen-moe-tiny",
                "mamba-tiny",
                "jamba-tiny",
                "bert-tiny",
                "mlp-mnist",
                "lenet5",
                "resnet18",
                "vgg11",
                "mobilenet-like",
                "vit-tiny",
                "wav2vec2-ctc-tiny",
                "audio-cnn",
                "ddpm-unet",
                "dit-tiny",
            ]
        );
        let es = all(Lang::Es);
        for (t, e) in t.iter().zip(&es) {
            let errors = spec_errors(&t.spec);
            assert!(errors.is_empty(), "{}: {errors:?}", t.id);
            assert!(t.params > 0, "{}", t.id);
            assert_eq!(t.params, e.params);
            assert_ne!(t.description, e.description, "{}", t.id);
            let trainable = t.dataset_kind.is_some();
            assert_eq!(!t.trainable_with.is_empty(), trainable, "{}", t.id);
            assert_eq!(t.presets.len(), if trainable { 3 } else { 0 }, "{}", t.id);
            for r in t.presets.values() {
                let errors = crate::analyze::recipe_errors(t.spec.task, r);
                assert!(errors.is_empty(), "{}: {errors:?}", t.id);
            }
        }
        let p = |id: &str| t.iter().find(|t| t.id == id).unwrap().params;
        assert!(
            (25_000_000..35_000_000).contains(&p("smollm-small")),
            "{}",
            p("smollm-small")
        );
        let quick = &t.iter().find(|t| t.id == "llama-tiny").unwrap().presets["quick"];
        assert_eq!(quick.lm.as_ref().unwrap().seq_len, QUICK_SEQ_LEN);
        assert_eq!(quick.tokenizer.kind, TokenizerKind::ByteBpe);
        assert_eq!(quick.tokenizer.vocab_size, 4096);
    }
}
