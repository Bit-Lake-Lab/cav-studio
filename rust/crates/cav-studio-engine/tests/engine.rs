//! Determinism, resumption, aborts and refusals of the inner loop.

mod common;

use cav_studio_engine::model::{self, Weights};
use cav_studio_engine::proto::{Activation, Layer, Shard, StepPoint, Task};
use cav_studio_engine::train::{self, InnerJob, InnerOutcome, InnerState};
use cav_studio_engine::{Error, eval};
use common::{Setup, setup};

fn job(s: &Setup, steps: u32, seed: u64) -> InnerJob<'_> {
    InnerJob {
        spec: &s.spec,
        recipe: &s.recipe,
        vocab: &s.vocab,
        data: &s.data,
        shard: Shard { index: 0, count: 1 },
        steps,
        batch: 64,
        lr: s.recipe.inner_lr,
        seed,
    }
}

fn run(
    s: &Setup,
    w: &Weights,
    state: Option<InnerState>,
    steps: u32,
    seed: u64,
) -> (InnerOutcome, Vec<f64>) {
    let mut losses = Vec::new();
    let out = train::run_inner(&job(s, steps, seed), w, state, &mut |p: StepPoint| {
        losses.push(p.loss);
        true
    })
    .unwrap();
    (out, losses)
}

fn bits(w: &Weights) -> Vec<u32> {
    w.iter()
        .flat_map(|(_, _, d)| d.iter().map(|x| x.to_bits()))
        .collect()
}

/// A sentence encoder with every hidden layer kind, dropout included.
fn every_layer(s: &mut Setup) {
    s.spec.layers = vec![
        Layer::Embedding {
            dim: 32,
            scale_by_sqrt_dim: false,
        },
        Layer::MeanPool,
        Layer::Linear {
            out: 32,
            bias: false,
        },
        Layer::LayerNorm,
        Layer::Activation {
            function: Activation::Tanh,
        },
        Layer::Dropout { p: 0.1 },
        Layer::Linear {
            out: 32,
            bias: true,
        },
        Layer::Activation {
            function: Activation::Relu,
        },
        Layer::Linear {
            out: 16,
            bias: true,
        },
        Layer::L2Normalize,
    ];
}

#[test]
fn run_inner_is_deterministic() {
    let mut cases = vec![
        setup(Task::EmbeddingSgns, 400),
        setup(Task::EmbeddingContrastive, 400),
        setup(Task::Classifier, 400),
    ];
    let mut with_dropout = setup(Task::EmbeddingContrastive, 400);
    every_layer(&mut with_dropout);
    cases.push(with_dropout);
    for s in &cases {
        let w = model::init(&s.spec, &s.vocab, None, 1).unwrap();
        let (a, la) = run(s, &w, None, 6, 11);
        let (b, lb) = run(s, &w, None, 6, 11);
        assert_eq!(bits(&a.weights), bits(&b.weights), "{:?}", s.spec.task);
        assert_eq!(la, lb);
        assert_eq!(a.state.to_bytes(), b.state.to_bytes());
        assert_eq!(a.final_loss.to_bits(), b.final_loss.to_bits());
        assert_eq!((a.examples, a.steps), (6 * 64, 6));
        assert_eq!(la.len(), 6);
        // Another seed samples other batches.
        let (c, _) = run(s, &w, None, 6, 12);
        assert_ne!(bits(&a.weights), bits(&c.weights));
    }
}

#[test]
fn every_layer_kind_trains() {
    let mut s = setup(Task::EmbeddingContrastive, 1500);
    every_layer(&mut s);
    let w = model::init(&s.spec, &s.vocab, None, 3).unwrap();
    let before = eval::evaluate(&s.spec, &s.recipe, &s.vocab, &s.data, &w, 0).unwrap();
    let (out, losses) = run(&s, &w, None, 60, 5);
    let after = eval::evaluate(&s.spec, &s.recipe, &s.vocab, &s.data, &out.weights, 1).unwrap();
    println!(
        "every layer: held-out {:.3} → {:.3}, first step {:.3}, final {:.3}",
        before.holdout_loss, after.holdout_loss, losses[0], out.final_loss
    );
    assert!(after.holdout_loss < before.holdout_loss - 0.5);
}

#[test]
fn saved_state_resumes_bit_for_bit() {
    let s = setup(Task::Classifier, 400);
    let w = model::init(&s.spec, &s.vocab, None, 1).unwrap();
    let (r1, _) = run(&s, &w, None, 4, 1);
    let kept = r1.state.clone();
    let reloaded = InnerState::from_bytes(&r1.state.to_bytes()).unwrap();
    assert_eq!(reloaded.steps(), 4);
    let (a, _) = run(&s, &r1.weights, Some(kept), 4, 2);
    let (b, _) = run(&s, &r1.weights, Some(reloaded), 4, 2);
    assert_eq!(bits(&a.weights), bits(&b.weights));
    assert_eq!(a.state.steps(), 8);
    // A fresh state gives another result.
    let (c, _) = run(&s, &r1.weights, None, 4, 2);
    assert_ne!(bits(&a.weights), bits(&c.weights));
}

#[test]
fn abort_and_refusals() {
    let s = setup(Task::EmbeddingSgns, 200);
    let w = model::init(&s.spec, &s.vocab, None, 1).unwrap();
    let mut seen = 0;
    let err = train::run_inner(&job(&s, 10, 1), &w, None, &mut |_| {
        seen += 1;
        seen < 3
    })
    .err()
    .unwrap();
    assert!(matches!(err, Error::Aborted), "{err}");
    assert_eq!(seen, 3);

    // Weights of another architecture.
    let other = setup(Task::Classifier, 200);
    let cw = model::init(&other.spec, &other.vocab, None, 1).unwrap();
    assert!(train::run_inner(&job(&s, 2, 1), &cw, None, &mut |_| true).is_err());

    // A classifier with fewer outputs than the run's labels.
    let few = setup(Task::Classifier, 200);
    let fw = model::init(&few.spec, &few.vocab, Some(2), 1).unwrap();
    let err = train::run_inner(&job(&few, 2, 1), &fw, None, &mut |_| true)
        .err()
        .unwrap();
    assert!(err.to_string().contains("labels"), "{err}");

    // A classifier on text data.
    let mut wrong = setup(Task::Classifier, 200);
    wrong.data = s.data.clone();
    let ww = model::init(&wrong.spec, &wrong.vocab, None, 1).unwrap();
    let err = train::run_inner(&job(&wrong, 2, 1), &ww, None, &mut |_| true)
        .err()
        .unwrap();
    assert!(err.to_string().contains("labeled"), "{err}");

    // An empty shard.
    let mut j = job(&s, 2, 1);
    j.shard = Shard {
        index: 999,
        count: 1000,
    }; // 180 training records
    assert!(train::run_inner(&j, &w, None, &mut |_| true).is_err());
    j.shard = Shard { index: 2, count: 2 };
    assert!(train::run_inner(&j, &w, None, &mut |_| true).is_err());

    // A learning rate that makes the loss explode is reported, not hidden.
    let mut hot = setup(Task::Classifier, 200);
    hot.recipe.inner_lr = 1e30;
    let hw = model::init(&hot.spec, &hot.vocab, None, 1).unwrap();
    let mut j = job(&hot, 20, 1);
    j.lr = 1e30;
    match train::run_inner(&j, &hw, None, &mut |_| true) {
        Err(Error::Invalid(m)) => assert!(m.contains("diverged"), "{m}"),
        Err(e) => panic!("{e}"),
        Ok(o) => panic!("a loss of {} after lr 1e30", o.final_loss),
    }
}

#[test]
fn shards_split_the_training_records() {
    let s = setup(Task::Classifier, 400);
    let w = model::init(&s.spec, &s.vocab, None, 1).unwrap();
    let mut j0 = job(&s, 3, 1);
    j0.shard = Shard { index: 0, count: 2 };
    let mut j1 = job(&s, 3, 1);
    j1.shard = Shard { index: 1, count: 2 };
    let a = train::run_inner(&j0, &w, None, &mut |_| true).unwrap();
    let b = train::run_inner(&j1, &w, None, &mut |_| true).unwrap();
    assert_ne!(bits(&a.weights), bits(&b.weights));
}
