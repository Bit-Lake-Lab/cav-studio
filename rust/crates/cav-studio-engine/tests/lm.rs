//! Every template of the catalog against the engine, and language models
//! end to end: training, evaluation, generation and perplexity.

mod common;

use cav_studio_engine::data::{self, DatasetContent, synth};
use cav_studio_engine::model::{self, Weights};
use cav_studio_engine::outer::{self, OuterState};
use cav_studio_engine::proto::defaults;
use cav_studio_engine::proto::{
    ArchitectureSpec, DatasetKind, DatasetSource, InferOp, InferResponse, Layer, LmParams,
    MlpActivation, NormKind, Recipe, Rope, Shard, Task, TextSplit, TokenizerKind, TokenizerSpec,
};
use cav_studio_engine::train::{self, InnerJob, InnerState};
use cav_studio_engine::vocab::Vocab;
use cav_studio_engine::{Error, Lang, Tokenizer, eval, infer, schedule, templates};

/// Short stories with a fixed opening and a few endings: enough structure
/// to learn in seconds.
fn stories(n: usize) -> String {
    let who = ["fox", "duck", "bear", "cat", "owl", "frog"];
    let did = [
        "found a red ball",
        "lost a blue hat",
        "climbed a tall tree",
        "baked a sweet cake",
    ];
    let end = [
        "and everyone was happy.",
        "and then went home to sleep.",
        "and shared it with a friend.",
    ];
    (0..n)
        .map(|i| {
            format!(
                "once upon a time there was a little {}. one day the {} {} {}",
                who[i % who.len()],
                who[i % who.len()],
                did[(i / 6) % did.len()],
                end[(i / 24) % end.len()]
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn text_data(text: &str, seed: u64) -> DatasetContent {
    let src = DatasetSource::Text {
        text: text.to_string(),
        split: TextSplit::Paragraphs,
    };
    data::from_source(DatasetKind::Text, &src, 0.1, seed).unwrap()
}

fn job<'a>(
    spec: &'a ArchitectureSpec,
    recipe: &'a Recipe,
    tok: &'a Tokenizer,
    data: &'a DatasetContent,
    round: u32,
) -> InnerJob<'a> {
    InnerJob {
        spec,
        recipe,
        vocab: tok,
        data,
        shard: Shard { index: 0, count: 1 },
        steps: recipe.inner_steps,
        batch: recipe.global_batch,
        lr: schedule::inner_lr(recipe, round),
        seed: train::work_seed(recipe.seed, round, 0),
    }
}

/// `recipe.rounds` rounds of one member from `global`.
fn train_rounds(
    spec: &ArchitectureSpec,
    recipe: &Recipe,
    tok: &Tokenizer,
    data: &DatasetContent,
    mut global: Weights,
) -> Weights {
    let mut opt = OuterState::new();
    let mut state: Option<InnerState> = None;
    for round in 1..=recipe.rounds {
        let j = job(spec, recipe, tok, data, round);
        let out = train::run_inner(&j, &global, state.take(), &mut |_| true).unwrap();
        assert!(out.final_loss.is_finite());
        state = Some(out.state);
        global = outer::step(&global, &[(out.weights, 1.0)], &recipe.outer, &mut opt)
            .unwrap()
            .0;
    }
    global
}

fn generate(
    spec: &ArchitectureSpec,
    tok: &Tokenizer,
    data: &DatasetContent,
    w: &Weights,
    prompt: &str,
    max_tokens: u32,
) -> String {
    let op = InferOp::Generate {
        prompt: prompt.into(),
        max_tokens,
        temperature: 0.0,
        top_k: 0,
        seed: 0,
    };
    match infer::infer(spec, tok, data, w, &op, 1).unwrap() {
        InferResponse::Generate { text, .. } => text,
        other => panic!("{other:?}"),
    }
}

/// A llama-style decoder: RMSNorm, RoPE, grouped-query attention, SwiGLU,
/// tied head.
fn tiny_llama(dim: u32, blocks: u32) -> ArchitectureSpec {
    let norm = Layer::Norm {
        kind: NormKind::Rms,
        eps: 1e-5,
    };
    let block = vec![
        Layer::Residual {
            layers: vec![
                norm.clone(),
                Layer::Attention {
                    heads: 4,
                    kv_heads: 2,
                    head_dim: None,
                    causal: true,
                    rope: Some(Rope { theta: 10_000.0 }),
                    qk_norm: false,
                    bias: false,
                    window: None,
                    window_ahead: None,
                },
            ],
        },
        Layer::Residual {
            layers: vec![
                norm.clone(),
                Layer::Mlp {
                    hidden: dim * 3,
                    activation: MlpActivation::Swiglu,
                    bias: false,
                },
            ],
        },
    ];
    ArchitectureSpec {
        schema: 2,
        name: "tiny llama".into(),
        task: Task::CausalLm,
        input: None,
        layers: vec![
            Layer::Embedding {
                dim,
                scale_by_sqrt_dim: false,
            },
            Layer::Repeat {
                count: blocks,
                layers: block,
            },
            norm,
            Layer::LmHead {
                tie_embeddings: true,
            },
        ],
    }
}

fn lm_recipe(seq: u32, vocab: u32) -> Recipe {
    let mut r = templates::lm_presets(TokenizerKind::ByteBpe, None)["quick"].clone();
    r.tokenizer = TokenizerSpec {
        kind: TokenizerKind::ByteBpe,
        vocab_size: vocab,
    };
    r.lm = Some(LmParams { seq_len: seq });
    r
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow without optimizations: runs with `cargo test --release`"
)]
fn every_trainable_template_trains_and_the_others_say_why_not() {
    let corpus = stories(120);
    let mut trained = 0;
    for t in templates::all(Lang::En) {
        let spec = &t.spec;
        if t.trainable_with.is_empty() {
            assert!(t.presets.is_empty() && t.dataset_kind.is_none(), "{}", t.id);
            let data = synth::semantic_toy(DatasetKind::Text, 50, 1);
            let tok = Tokenizer::from_vocab(Vocab::build(
                &data,
                &defaults::recipe(Task::EmbeddingSgns).vocab,
            ));
            let err = model::init(spec, &tok, None, 1).unwrap_err();
            assert!(matches!(err, Error::Invalid(_)), "{}: {err}", t.id);
            continue;
        }
        let mut recipe = t.presets["quick"].clone();
        recipe.inner_steps = 2;
        recipe.global_batch = 4;
        let data = match spec.task {
            Task::CausalLm => {
                recipe.lm = Some(LmParams { seq_len: 16 });
                if recipe.tokenizer.kind == TokenizerKind::ByteBpe {
                    recipe.tokenizer.vocab_size = 300;
                }
                text_data(&corpus, 1)
            }
            Task::EmbeddingSgns => synth::semantic_toy(DatasetKind::Text, 120, 1),
            Task::EmbeddingContrastive => synth::semantic_toy(DatasetKind::Pairs, 120, 1),
            Task::Classifier => synth::semantic_toy(DatasetKind::Labeled, 120, 1),
            _ => synth::semantic_toy(DatasetKind::Text, 120, 1),
        };
        let tok = Tokenizer::build(&data, &recipe.tokenizer, &recipe.vocab, spec.task).unwrap();
        let w = model::init(spec, &tok, None, 1).unwrap_or_else(|e| panic!("{}: {e}", t.id));
        let j = job(spec, &recipe, &tok, &data, 1);
        let first = train::first_batch_loss(&j, &w).unwrap();
        assert!(first.is_finite() && first > 0.0, "{}: {first}", t.id);
        let out = train::run_inner(&j, &w, None, &mut |_| true)
            .unwrap_or_else(|e| panic!("{}: {e}", t.id));
        assert!(out.final_loss.is_finite(), "{}", t.id);
        assert!(out.weights.all_finite(), "{}", t.id);
        let ev = eval::evaluate(spec, &recipe, &tok, &data, &out.weights, 1).unwrap();
        assert!(ev.holdout_loss.is_finite(), "{}", t.id);
        if spec.task == Task::CausalLm {
            assert_eq!(out.tokens, Some(2 * 4 * 16), "{}", t.id);
            assert!(ev.perplexity.unwrap() > 1.0, "{}", t.id);
        }
        trained += 1;
    }
    assert!(trained >= 20, "{trained} templates trained");
}

#[test]
fn the_first_batch_loss_of_a_fresh_model_is_near_uniform() {
    let data = text_data(&stories(60), 2);
    let recipe = lm_recipe(16, 300);
    let tok = Tokenizer::build(&data, &recipe.tokenizer, &recipe.vocab, Task::CausalLm).unwrap();
    let spec = tiny_llama(32, 1);
    let w = model::init(&spec, &tok, None, 4).unwrap();
    let j = job(&spec, &recipe, &tok, &data, 1);
    let a = train::first_batch_loss(&j, &w).unwrap();
    assert_eq!(a, train::first_batch_loss(&j, &w).unwrap());
    let uniform = (tok.len() as f64).ln();
    assert!((a - uniform).abs() < 0.5, "{a} vs ln V = {uniform}");
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow without optimizations: runs with `cargo test --release`"
)]
fn a_tiny_llama_learns_a_repetitive_corpus() {
    let data = text_data(&stories(400), 3);
    let mut recipe = lm_recipe(32, 400);
    recipe.rounds = 8;
    recipe.inner_steps = 25;
    recipe.global_batch = 16;
    recipe.inner_lr = 0.01;
    let tok = Tokenizer::build(&data, &recipe.tokenizer, &recipe.vocab, Task::CausalLm).unwrap();
    let spec = tiny_llama(64, 2);
    let w0 = model::init(&spec, &tok, None, recipe.seed).unwrap();
    let before = eval::evaluate(&spec, &recipe, &tok, &data, &w0, 0).unwrap();
    let w = train_rounds(&spec, &recipe, &tok, &data, w0);
    let after = eval::evaluate(&spec, &recipe, &tok, &data, &w, recipe.rounds).unwrap();
    let (p0, p1) = (before.perplexity.unwrap(), after.perplexity.unwrap());
    eprintln!("held-out perplexity {p0:.1} → {p1:.2}");
    assert!(p0 > 100.0 && p1 < 3.0, "{p0} → {p1}");
    // The opening every story shares, greedily.
    let out = generate(&spec, &tok, &data, &w, "once upon a time", 8);
    assert!(
        out.starts_with(" there was a little"),
        "greedy continuation: {out:?}"
    );
    // Perplexity of a text: a story beats shuffled words.
    let ppl = |text: &str| match infer::infer(
        &spec,
        &tok,
        &data,
        &w,
        &InferOp::Perplexity { text: text.into() },
        1,
    )
    .unwrap()
    {
        InferResponse::Perplexity { value, tokens, .. } => {
            assert!(tokens > 0);
            value
        }
        other => panic!("{other:?}"),
    };
    let good = ppl("once upon a time there was a little owl. one day the owl baked a sweet cake");
    let bad = ppl("cake owl the sweet a once baked day little time a there upon was one");
    assert!(good * 5.0 < bad, "{good} vs {bad}");
}

#[test]
fn sampling_is_seeded_and_bounded() {
    let data = text_data(&stories(60), 5);
    let recipe = lm_recipe(16, 300);
    let tok = Tokenizer::build(&data, &recipe.tokenizer, &recipe.vocab, Task::CausalLm).unwrap();
    let spec = tiny_llama(32, 1);
    let w = model::init(&spec, &tok, None, 6).unwrap();
    let sample = |seed: u64, temperature: f64, top_k: u32| {
        let op = InferOp::Generate {
            prompt: "once upon".into(),
            max_tokens: 12,
            temperature,
            top_k,
            seed,
        };
        match infer::infer(&spec, &tok, &data, &w, &op, 0).unwrap() {
            InferResponse::Generate { text, tokens, .. } => {
                assert!(tokens <= 12);
                text
            }
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(sample(1, 1.0, 20), sample(1, 1.0, 20));
    assert_ne!(sample(1, 1.0, 0), sample(2, 1.0, 0));
    // Greedy ignores the seed; top 1 is greedy.
    assert_eq!(sample(1, 0.0, 0), sample(2, 0.0, 0));
    assert_eq!(sample(1, 0.0, 0), sample(3, 1.0, 1));
    // Language-model operations on other tasks, and the reverse, fail.
    let s = common::setup(Task::Classifier, 200);
    let cw = model::init(&s.spec, &s.vocab, None, 1).unwrap();
    let op = InferOp::Generate {
        prompt: "x".into(),
        max_tokens: 4,
        temperature: 0.0,
        top_k: 0,
        seed: 0,
    };
    let err = infer::infer(&s.spec, &s.vocab, &s.data, &cw, &op, 0).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err}");
    let op = InferOp::Perplexity { text: "x".into() };
    assert!(matches!(
        infer::infer(&s.spec, &s.vocab, &s.data, &cw, &op, 0),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn fine_tuning_on_pairs_learns_the_answers() {
    let capitals = [
        ("peru", "lima"),
        ("chile", "santiago"),
        ("cuba", "havana"),
        ("spain", "madrid"),
        ("france", "paris"),
        ("italy", "rome"),
        ("japan", "tokyo"),
        ("egypt", "cairo"),
    ];
    let jsonl: String = capitals
        .iter()
        .map(|(c, k)| {
            format!("{{\"a\": \"capital of {c}?\", \"b\": \"the capital of {c} is {k}.\"}}\n")
        })
        .collect();
    let src = DatasetSource::Jsonl { jsonl };
    let data = data::from_source(DatasetKind::Pairs, &src, 0.0, 0).unwrap();
    let mut recipe = lm_recipe(48, 300);
    recipe.rounds = 8;
    recipe.inner_steps = 25;
    recipe.global_batch = 8;
    recipe.inner_lr = 0.004;
    // Plain averaging: with one member the global model is the member's.
    // (The Nesterov outer step of the presets keeps moving the weights a
    // little after the loss reaches zero, enough to change a letter of a
    // memorized answer.)
    recipe.outer.lr = 1.0;
    recipe.outer.momentum = 0.0;
    let tok = Tokenizer::build(&data, &recipe.tokenizer, &recipe.vocab, Task::CausalLm).unwrap();
    let spec = tiny_llama(48, 2);
    let w0 = model::init(&spec, &tok, None, recipe.seed).unwrap();
    // The loss covers the answers only: a fresh model is near uniform on them.
    let first = train::first_batch_loss(&job(&spec, &recipe, &tok, &data, 1), &w0).unwrap();
    assert!((first - (tok.len() as f64).ln()).abs() < 0.5, "{first}");
    let w = train_rounds(&spec, &recipe, &tok, &data, w0);
    for (c, k) in capitals {
        let out = generate(&spec, &tok, &data, &w, &format!("capital of {c}?"), 16);
        assert_eq!(out, format!("the capital of {c} is {k}."), "{c}");
    }
}

#[test]
fn gradient_clipping_is_global_and_zero_turns_it_off() {
    let data = text_data(&stories(60), 7);
    let mut recipe = lm_recipe(16, 300);
    recipe.inner_steps = 3;
    recipe.global_batch = 4;
    let tok = Tokenizer::build(&data, &recipe.tokenizer, &recipe.vocab, Task::CausalLm).unwrap();
    let spec = tiny_llama(32, 1);
    let w = model::init(&spec, &tok, None, 8).unwrap();
    let run = |clip: f64| {
        let mut r = recipe.clone();
        r.grad_clip = clip;
        let out = train::run_inner(&job(&spec, &r, &tok, &data, 2), &w, None, &mut |_| true);
        out.unwrap().weights.to_safetensors()
    };
    let off = run(0.0);
    assert_eq!(off, run(1e9), "a bound above the norm changes nothing");
    assert_ne!(off, run(1e-3), "a tight bound rescales the gradients");
}
