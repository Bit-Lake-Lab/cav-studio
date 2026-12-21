//! Default recipes and presets.
//!
//! Sources for the values: DiLoCo's outer optimizer (Nesterov, lr 0.7,
//! momentum 0.9 — Douillard et al. 2023, to be re-checked by measurement in
//! this product), word2vec's window 5 / 5 negatives / t = 1e-4 (Mikolov et
//! al. 2013), InfoNCE temperature 0.05 (SimCSE, Gao et al. 2021). The
//! presets are starting points measured on the `semantic_toy` data; the app
//! shows them as "quick", "balanced" and "quality".

use std::collections::BTreeMap;

use crate::{
    Balance, ContrastiveParams, OuterOptimizer, Recipe, Schedule, SgnsParams, Task, VocabParams,
};

pub fn recipe(task: Task) -> Recipe {
    Recipe {
        seed: 42,
        rounds: 20,
        inner_steps: 50,
        global_batch: 256,
        inner_lr: match task {
            Task::EmbeddingSgns => 0.01,
            Task::EmbeddingContrastive => 0.003,
            Task::Classifier => 0.003,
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
    }
}

pub fn presets(task: Task) -> BTreeMap<String, Recipe> {
    let base = recipe(task);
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
