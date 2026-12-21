//! Trains a template on `semantic_toy` data with in-process DiLoCo rounds
//! and prints each round's loss and score.
//!
//! ```text
//! cargo run --release -p cav-studio-engine --example train_toy -- [task] [shards] [rounds|preset] [records]
//! ```
//!
//! `task` is `sgns` (default), `contrastive` or `classifier`; `shards` is
//! the number of simulated members (default 1). The recipe is a short one
//! (10 rounds of 25 steps); a number overrides its rounds, and `quick`,
//! `balanced` or `quality` uses that preset of the template instead.
//! `records` is the size of the generated dataset (default 3000).

use std::time::Instant;

use cav_studio_engine::data::{self, synth};
use cav_studio_engine::model;
use cav_studio_engine::outer::{self, OuterState};
use cav_studio_engine::proto::{DatasetKind, Recipe, Shard, Task, defaults};
use cav_studio_engine::train::{self, InnerJob, InnerState};
use cav_studio_engine::vocab::Vocab;
use cav_studio_engine::{eval, schedule, templates};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let task = match args.first().map(String::as_str).unwrap_or("sgns") {
        "sgns" => Task::EmbeddingSgns,
        "contrastive" => Task::EmbeddingContrastive,
        "classifier" => Task::Classifier,
        other => return Err(format!("unknown task {other}").into()),
    };
    let shards: u32 = args
        .get(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(1)
        .max(1);
    let (template_id, kind) = match task {
        Task::EmbeddingSgns => ("word2vec", DatasetKind::Text),
        Task::EmbeddingContrastive => ("sentence-encoder", DatasetKind::Pairs),
        Task::Classifier => ("bow-classifier", DatasetKind::Labeled),
        other => panic!("{other:?} has no toy setup"),
    };
    let spec = templates::all(cav_studio_engine::Lang::En)
        .into_iter()
        .find(|t| t.id == template_id)
        .unwrap()
        .spec;
    let mut recipe: Recipe = defaults::recipe(task);
    recipe.rounds = 10;
    recipe.inner_steps = 25;
    if task == Task::EmbeddingSgns {
        recipe.global_batch = 1024;
    }
    match args.get(2) {
        Some(r) if r.parse::<u32>().is_ok() => recipe.rounds = r.parse()?,
        Some(preset) => {
            let t = templates::all(cav_studio_engine::Lang::En)
                .into_iter()
                .find(|t| t.id == template_id)
                .unwrap();
            recipe = t
                .presets
                .get(preset)
                .ok_or(format!("no preset {preset}"))?
                .clone();
        }
        None => {}
    }

    let records: u32 = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(3000);
    let data = synth::semantic_toy(kind, records, 7);
    let st = data::stats(&data);
    let vocab = cav_studio_engine::Tokenizer::from_vocab(Vocab::build(&data, &recipe.vocab));
    println!(
        "{template_id}: {} records ({} held out), {} tokens, vocabulary {}, {} shard(s), batch {} × {} steps × {} rounds",
        st.records,
        st.holdout_records,
        st.tokens,
        vocab.len(),
        shards,
        recipe.global_batch,
        recipe.inner_steps,
        recipe.rounds
    );

    let mut global = model::init(&spec, &vocab, None, recipe.seed)?;
    let mut opt = OuterState::new();
    let mut states: Vec<Option<InnerState>> = vec![None; shards as usize];
    let before = eval::evaluate(&spec, &recipe, &vocab, &data, &global, 0)?;
    println!(
        "round  0  held-out loss {:.4}  {}",
        before.holdout_loss,
        score(&before)
    );
    for round in 1..=recipe.rounds {
        let t0 = Instant::now();
        let lr = schedule::inner_lr(&recipe, round);
        let mut results = Vec::new();
        let mut train_loss = 0.0;
        for i in 0..shards {
            let job = InnerJob {
                spec: &spec,
                recipe: &recipe,
                vocab: &vocab,
                data: &data,
                shard: Shard {
                    index: i,
                    count: shards,
                },
                steps: recipe.inner_steps,
                batch: recipe.global_batch / shards,
                lr,
                seed: train::work_seed(recipe.seed, round, i),
            };
            let out = train::run_inner(&job, &global, states[i as usize].take(), &mut |_| true)?;
            train_loss += out.final_loss / f64::from(shards);
            states[i as usize] = Some(out.state);
            results.push((out.weights, out.examples as f64));
        }
        let (next, norm) = outer::step(&global, &results, &recipe.outer, &mut opt)?;
        global = next;
        let ev = eval::evaluate(&spec, &recipe, &vocab, &data, &global, round)?;
        println!(
            "round {round:2}  lr {lr:.4}  train loss {train_loss:.4}  held-out loss {:.4}  {}  |Δ| {norm:.3}  {:.2}s",
            ev.holdout_loss,
            score(&ev),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn score(ev: &cav_studio_engine::proto::EvalReport) -> String {
    match (ev.neighbor_accuracy, ev.accuracy) {
        (Some(n), _) => format!("neighbor accuracy {n:.3}"),
        (_, Some(a)) => format!("accuracy {a:.3}"),
        _ => String::new(),
    }
}
