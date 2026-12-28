//! Default recipes and presets.
//!
//! Sources for the values: DiLoCo's outer optimizer (Nesterov, lr 0.7,
//! momentum 0.9 — Douillard et al. 2023), word2vec's window 5 / 5 negatives /
//! t = 1e-4 (Mikolov et al. 2013), InfoNCE temperature 0.05 (SimCSE, Gao et
//! al. 2021). The presets are starting points measured on the `semantic_toy`
//! data; the app shows them as "quick", "balanced" and "quality".
//!
//! Language models step with Nesterov lr 1.0, momentum 0.5 instead: on four
//! CPU agents of unequal size, DiLoCo's 0.7 / 0.9 gave the worst held-out loss
//! in every comparison (char-lm on Tiny Shakespeare; llama-tiny on the sample
//! stories, 12 × 40 and 30 × 100 rounds). Of 0.7 / 0.9, 1.0 / 0.5 and a plain
//! mean (1.0 / 0), 1.0 / 0.5 was the best on Shakespeare and at most 1.1 %
//! above the best (the plain mean) on the stories; the plain mean was 0.9 %
//! behind it on Shakespeare.

use std::collections::BTreeMap;

use crate::{
    Balance, ContrastiveParams, EngineChoice, LmParams, OuterOptimizer, Precision, Recipe,
    Schedule, SgnsParams, Task, TokenizerKind, TokenizerSpec, VocabParams,
};

pub fn recipe(task: Task) -> Recipe {
    Recipe {
        seed: 42,
        rounds: 20,
        inner_steps: 50,
        global_batch: 256,
        inner_lr: match task {
            Task::EmbeddingSgns => 0.01,
            Task::CausalLm => 0.001,
            _ => 0.003,
        },
        weight_decay: 0.0,
        schedule: Schedule::Wsd {
            decay_fraction: 0.2,
        },
        warmup_rounds: 1,
        outer: OuterOptimizer {
            lr: 0.7,
            momentum: 0.9,
            nesterov: true,
        },
        sgns: (task == Task::EmbeddingSgns).then_some(SgnsParams {
            window: 5,
            negatives: 5,
            subsample_t: 1e-4,
        }),
        contrastive: (task == Task::EmbeddingContrastive)
            .then_some(ContrastiveParams { temperature: 0.05 }),
        vocab: VocabParams {
            min_count: 2,
            max_size: 20_000,
        },
        eval_every_rounds: 1,
        round_timeout_secs: 120,
        min_nodes: 1,
        balance: Balance::Equal,
        tokenizer: if task == Task::CausalLm {
            TokenizerSpec {
                kind: TokenizerKind::ByteBpe,
                vocab_size: 4096,
            }
        } else {
            TokenizerSpec::default()
        },
        engine: EngineChoice::Auto,
        precision: Precision::Fp32,
        grad_clip: 1.0,
        lm: (task == Task::CausalLm).then_some(LmParams { seq_len: 256 }),
        aggregation: crate::Aggregation::default(),
        selection: crate::Selection::default(),
    }
}

/// Language models train on fewer, longer examples (windows of `seq_len` tokens),
/// with a gentler outer step (see the module).
pub fn lm_recipe() -> Recipe {
    Recipe {
        rounds: 30,
        inner_steps: 100,
        global_batch: 32,
        warmup_rounds: 2,
        outer: LM_OUTER,
        ..recipe(Task::CausalLm)
    }
}

/// The outer step of language-model recipes.
pub const LM_OUTER: OuterOptimizer = OuterOptimizer {
    lr: 1.0,
    momentum: 0.5,
    nesterov: true,
};

pub fn presets(task: Task) -> BTreeMap<String, Recipe> {
    let base = if task == Task::CausalLm {
        lm_recipe()
    } else {
        recipe(task)
    };
    let quick = Recipe {
        rounds: 8,
        inner_steps: 25,
        ..base.clone()
    };
    let quality = Recipe {
        rounds: 40,
        inner_steps: 100,
        global_batch: 512,
        ..base.clone()
    };
    BTreeMap::from([
        ("quick".to_string(), quick),
        ("balanced".to_string(), base),
        ("quality".to_string(), quality),
    ])
}
