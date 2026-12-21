//! In-process DiLoCo: what the control and its agents do, without HTTP.

#![allow(dead_code)]

use cav_studio_engine::data::{DatasetContent, synth};
use cav_studio_engine::model::{self, Weights};
use cav_studio_engine::outer::{self, OuterState};
use cav_studio_engine::proto::{
    ArchitectureSpec, DatasetKind, EvalReport, Recipe, Shard, Task, defaults,
};
use cav_studio_engine::train::{self, InnerJob, InnerState};
use cav_studio_engine::vocab::Vocab;
use cav_studio_engine::{Lang, Tokenizer, eval, schedule, templates};

pub struct Setup {
    pub spec: ArchitectureSpec,
    pub recipe: Recipe,
    pub data: DatasetContent,
    pub vocab: Tokenizer,
}

pub fn template(id: &str) -> ArchitectureSpec {
    templates::all(Lang::En)
        .into_iter()
        .find(|t| t.id == id)
        .expect("template")
        .spec
}

/// A template on `semantic_toy` data with a short recipe.
pub fn setup(task: Task, records: u32) -> Setup {
    let (id, kind) = match task {
        Task::EmbeddingSgns => ("word2vec", DatasetKind::Text),
        Task::EmbeddingContrastive => ("sentence-encoder", DatasetKind::Pairs),
        Task::Classifier => ("bow-classifier", DatasetKind::Labeled),
        other => panic!("{other:?} has no toy setup"),
    };
    let mut recipe = defaults::recipe(task);
    recipe.rounds = 5;
    recipe.inner_steps = 25;
    recipe.global_batch = if task == Task::EmbeddingSgns {
        1024
    } else {
        128
    };
    let data = synth::semantic_toy(kind, records, 7);
    let vocab = Tokenizer::from_vocab(Vocab::build(&data, &recipe.vocab));
    Setup {
        spec: template(id),
        recipe,
        data,
        vocab,
    }
}

pub struct History {
    pub evals: Vec<EvalReport>,
    pub train_losses: Vec<f64>,
    pub weights: Weights,
}

/// `recipe.rounds` rounds over `shards` members of equal batch, from the
/// template's initial weights. `evals[0]` is round 0 (before training).
pub fn simulate(s: &Setup, shards: u32) -> History {
    let r = &s.recipe;
    let mut global = model::init(&s.spec, &s.vocab, None, r.seed).unwrap();
    let mut opt = OuterState::new();
    let mut states: Vec<Option<InnerState>> = vec![None; shards as usize];
    let mut evals = vec![eval::evaluate(&s.spec, r, &s.vocab, &s.data, &global, 0).unwrap()];
    let mut train_losses = Vec::new();
    for round in 1..=r.rounds {
        let lr = schedule::inner_lr(r, round);
        let mut results = Vec::new();
        let mut loss = 0.0;
        for i in 0..shards {
            let job = InnerJob {
                spec: &s.spec,
                recipe: r,
                vocab: &s.vocab,
                data: &s.data,
                shard: Shard {
                    index: i,
                    count: shards,
                },
                steps: r.inner_steps,
                batch: r.global_batch / shards,
                lr,
                seed: train::work_seed(r.seed, round, i),
            };
            let out =
                train::run_inner(&job, &global, states[i as usize].take(), &mut |_| true).unwrap();
            loss += out.final_loss * out.examples as f64;
            states[i as usize] = Some(out.state);
            results.push((out.weights, out.examples as f64));
        }
        let examples: f64 = results.iter().map(|(_, e)| e).sum();
        train_losses.push(loss / examples);
        let (next, _) = outer::step(&global, &results, &r.outer, &mut opt).unwrap();
        global = next;
        evals.push(eval::evaluate(&s.spec, r, &s.vocab, &s.data, &global, round).unwrap());
    }
    History {
        evals,
        train_losses,
        weights: global,
    }
}
