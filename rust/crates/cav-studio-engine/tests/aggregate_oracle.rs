//! `aggregate::join` against numbers a second implementation produced: the
//! PyTorch oracle of the Federation V2 laboratory (weights with a cap, the
//! mean in float64, drift, the coordinate-wise median and trimmed mean of
//! five members over three tensors). The fixture is checked in; the test
//! does not run Python.

use std::collections::BTreeMap;

use cav_studio_engine::aggregate::{Member, join};
use cav_studio_engine::model::Weights;
use cav_studio_engine::outer::{self, OuterState};
use cav_studio_engine::proto::{Aggregation, CombineRule, OuterOptimizer, Weighting};
use serde::Deserialize;

type Tensors = BTreeMap<String, Vec<f32>>;

#[derive(Deserialize)]
struct FixtureMember {
    id: String,
    examples: u64,
    weights: Tensors,
}

#[derive(Deserialize)]
struct Case {
    weights: Option<Vec<f64>>,
    mean: Option<Tensors>,
    drift: Option<Vec<f64>>,
    combined: Option<Tensors>,
}

#[derive(Deserialize)]
struct Fixture {
    shapes: BTreeMap<String, Vec<usize>>,
    global: Tensors,
    members: Vec<FixtureMember>,
    order: Vec<String>,
    cases: BTreeMap<String, Case>,
}

fn weights(f: &Fixture, t: &Tensors) -> Weights {
    let mut w = Weights::new();
    for (name, data) in t {
        w.insert(name, f.shapes[name].clone(), data.clone())
            .unwrap();
    }
    w
}

fn members(f: &Fixture) -> Vec<Member> {
    f.members
        .iter()
        .map(|m| Member {
            id: m.id.clone(),
            weights: weights(f, &m.weights),
            examples: m.examples,
        })
        .collect()
}

/// The published model with a plain outer step (lr 1, no momentum): the
/// combined result itself, up to the rounding of `θ − (θ − x)`.
fn publish(global: &Weights, results: &[(Weights, f64)]) -> Weights {
    let plain = OuterOptimizer {
        lr: 1.0,
        momentum: 0.0,
        nesterov: false,
    };
    outer::step(global, results, &plain, &mut OuterState::new())
        .unwrap()
        .0
}

fn close(got: &Weights, want: &Tensors, tol: f32) {
    for (name, w) in want {
        let (_, g) = got.get(name).unwrap();
        for (a, b) in g.iter().zip(w) {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "{name}: {a} against {b}"
            );
        }
    }
}

#[test]
fn join_agrees_with_the_oracle() {
    let f: Fixture = serde_json::from_str(include_str!("fixtures/aggregate_oracle.json")).unwrap();
    let global = weights(&f, &f.global);
    for (name, agg) in [
        ("examples", Aggregation::default()),
        (
            "examples_cap_0.4",
            Aggregation {
                max_weight: Some(0.4),
                ..Aggregation::default()
            },
        ),
        (
            "uniform",
            Aggregation {
                weighting: Weighting::Uniform,
                ..Aggregation::default()
            },
        ),
    ] {
        let case = &f.cases[name];
        let j = join(&global, members(&f), &agg).unwrap();
        let ids: Vec<&str> = j.verdicts.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, f.order, "{name}");
        for (v, (w, d)) in j.verdicts.iter().zip(
            case.weights
                .as_ref()
                .unwrap()
                .iter()
                .zip(case.drift.as_ref().unwrap()),
        ) {
            assert!((v.weight - w).abs() < 1e-12, "{name}: weight of {}", v.id);
            // The oracle measures drift against the mean in float64; here the
            // mean is the float32 one that would be published.
            assert!(
                (v.drift.unwrap() - d).abs() < 1e-6 * d.max(1.0),
                "{name}: drift of {}",
                v.id
            );
        }
        close(
            &publish(&global, &j.results),
            case.mean.as_ref().unwrap(),
            2e-6,
        );
    }
    for (name, rule) in [
        ("median", CombineRule::Median),
        ("trimmed_mean_1", CombineRule::TrimmedMean { trim: 1 }),
    ] {
        let agg = Aggregation {
            rule,
            ..Aggregation::default()
        };
        let j = join(&global, members(&f), &agg).unwrap();
        assert_eq!(j.results.len(), 1, "{name}");
        close(
            &j.results[0].0,
            f.cases[name].combined.as_ref().unwrap(),
            if name == "median" { 0.0 } else { 1e-6 },
        );
    }
}
