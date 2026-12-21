//! Trains a small language model on a text file with in-process DiLoCo
//! rounds and prints, per round, the training loss, the held-out loss and
//! perplexity, the speed and a greedy sample.
//!
//! ```text
//! cargo run --release -p cav-studio-engine --example train_lm -- \
//!     [file] [template] [preset] [rounds] [prompt]
//! ```
//!
//! `file` defaults to `samples/llm/stories/en/stories.txt` (one story per
//! paragraph; a `.jsonl` of `{"a","b"}` pairs fine-tunes on prompt/answer
//! pairs instead), `template` to `llama-tiny`, `preset` to `quick`; a
//! `rounds` number overrides the preset's. 10 % of the records are held out.
//! The prompt defaults to the first words of the first held-out record.

use std::time::Instant;

use cav_studio_engine::data;
use cav_studio_engine::infer;
use cav_studio_engine::model;
use cav_studio_engine::outer::{self, OuterState};
use cav_studio_engine::proto::{
    DatasetKind, DatasetSource, InferOp, InferResponse, Shard, Task, TextSplit,
};
use cav_studio_engine::train::{self, InnerJob, InnerState};
use cav_studio_engine::{Lang, Tokenizer, eval, schedule, templates};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../samples/llm/stories/en/stories.txt"
    );
    let file = args.first().cloned().unwrap_or_else(|| root.to_string());
    let template_id = args.get(1).map(String::as_str).unwrap_or("llama-tiny");
    let preset = args.get(2).map(String::as_str).unwrap_or("quick");
    let template = templates::all(Lang::En)
        .into_iter()
        .find(|t| t.id == template_id)
        .ok_or_else(|| format!("no template {template_id}"))?;
    if template.spec.task != Task::CausalLm {
        return Err(format!("{template_id} is not a language model").into());
    }
    let mut recipe = template
        .presets
        .get(preset)
        .cloned()
        .ok_or_else(|| format!("no preset {preset}"))?;
    if let Some(r) = args.get(3) {
        recipe.rounds = r.parse()?;
    }

    let text = std::fs::read_to_string(&file)?;
    let (kind, source) = if file.ends_with(".jsonl") {
        (DatasetKind::Pairs, DatasetSource::Jsonl { jsonl: text })
    } else {
        (
            DatasetKind::Text,
            DatasetSource::Text {
                text,
                split: TextSplit::Paragraphs,
            },
        )
    };
    let data = data::from_source(kind, &source, 0.1, recipe.seed)?;
    let t0 = Instant::now();
    let tok = Tokenizer::build(&data, &recipe.tokenizer, &recipe.vocab, Task::CausalLm)?;
    let held = data
        .records
        .iter()
        .find(|r| r.holdout)
        .unwrap_or(&data.records[0]);
    let prompt = args.get(4).cloned().unwrap_or_else(|| {
        let t = data::text_of(&held.value);
        let field = held.value.get("a").and_then(|v| v.as_str());
        match field {
            Some(a) => a.to_string(),
            None => t.split_whitespace().take(6).collect::<Vec<_>>().join(" "),
        }
    });
    let seq = recipe.lm.as_ref().map_or(0, |l| l.seq_len);
    let spec = &template.spec;
    let mut global = model::init(spec, &tok, None, recipe.seed)?;
    println!(
        "{template_id} ({} parameters) on {file}: {} records ({} held out), {:?} tokenizer of {} ids built in {:.1} s",
        global.param_count(),
        data.records.len(),
        data.records.iter().filter(|r| r.holdout).count(),
        recipe.tokenizer.kind,
        tok.len(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "preset {preset}: {} rounds × {} steps × batch {} × {seq} tokens, inner lr {}",
        recipe.rounds, recipe.inner_steps, recipe.global_batch, recipe.inner_lr
    );
    let sample = |w: &model::Weights, round: u32| -> Result<String, Box<dyn std::error::Error>> {
        let op = InferOp::Generate {
            prompt: prompt.clone(),
            max_tokens: 48,
            temperature: 0.0,
            top_k: 0,
            seed: 0,
        };
        match infer::infer(spec, &tok, &data, w, &op, round)? {
            InferResponse::Generate { text, .. } => Ok(text),
            _ => unreachable!(),
        }
    };
    let ev = eval::evaluate(spec, &recipe, &tok, &data, &global, 0)?;
    println!(
        "round  0: held-out loss {:.3}, perplexity {:.1}",
        ev.holdout_loss,
        ev.perplexity.unwrap_or(f64::NAN)
    );
    let mut opt = OuterState::new();
    let mut state: Option<InnerState> = None;
    let start = Instant::now();
    let mut tokens = 0u64;
    for round in 1..=recipe.rounds {
        let lr = schedule::inner_lr(&recipe, round);
        let job = InnerJob {
            spec,
            recipe: &recipe,
            vocab: &tok,
            data: &data,
            shard: Shard { index: 0, count: 1 },
            steps: recipe.inner_steps,
            batch: recipe.global_batch,
            lr,
            seed: train::work_seed(recipe.seed, round, 0),
        };
        let t = Instant::now();
        let out = train::run_inner(&job, &global, state.take(), &mut |_| true)?;
        let secs = t.elapsed().as_secs_f64();
        let n = out.tokens.unwrap_or(0);
        tokens += n;
        state = Some(out.state);
        let (next, _) = outer::step(&global, &[(out.weights, 1.0)], &recipe.outer, &mut opt)?;
        global = next;
        let ev = eval::evaluate(spec, &recipe, &tok, &data, &global, round)?;
        println!(
            "round {round:2}: train loss {:.3}, held-out loss {:.3}, perplexity {:.1}, {:.0} tokens/s",
            out.final_loss,
            ev.holdout_loss,
            ev.perplexity.unwrap_or(f64::NAN),
            n as f64 / secs
        );
        if round == recipe.rounds || round % 4 == 0 {
            println!("          {prompt:?} → {:?}", sample(&global, round)?);
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{} rounds in {secs:.0} s ({:.0} training tokens/s overall, evaluation included)",
        recipe.rounds,
        tokens as f64 / secs
    );
    Ok(())
}
