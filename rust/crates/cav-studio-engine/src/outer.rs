//! The outer step of DiLoCo, applied by the control when a round closes.
//!
//! `Δ = Σ wᵢ (θ − θᵢ)` with `wᵢ` normalized to sum 1, then
//! `m = μ·m + Δ` and `θ ← θ − lr · (Δ + μ·m)` with Nesterov, or
//! `θ ← θ − lr · m` without. Arithmetic is f64 per element, stored as f32;
//! the momentum is rounded to f32 before it is used, so a state saved and
//! loaded gives the same next step.

use std::collections::HashMap;

use cav_studio_proto::OuterOptimizer;

use crate::model::Weights;
use crate::tensors::{self, TensorMap};
use crate::{Result, invalid};

const STATE_KEY: &str = "cav-studio/outer";

/// Momentum per tensor and the number of outer steps taken.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OuterState {
    momentum: TensorMap,
    steps: u64,
}

impl OuterState {
    /// A fresh state (momentum 0).
    pub fn new() -> OuterState {
        OuterState::default()
    }

    /// Outer steps taken.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// safetensors of the momentum tensors (same names as the weights), the
    /// step count as the metadata entry `cav-studio/outer`.
    pub fn to_bytes(&self) -> Vec<u8> {
        // One metadata entry, so the bytes do not depend on hash order.
        let meta = HashMap::from([(STATE_KEY.to_string(), self.steps.to_string())]);
        tensors::to_safetensors(&self.momentum, Some(meta))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<OuterState> {
        let (momentum, meta) = tensors::from_safetensors(bytes)?;
        let steps = meta
            .get(STATE_KEY)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| invalid("not an outer optimizer state"))?;
        Ok(OuterState { momentum, steps })
    }
}

/// Returns the new global weights and the L2 norm of the averaged
/// pseudo-gradient Δ. `results` are each member's weights and its weight
/// (its examples); they must have the global's tensors and be finite.
pub fn step(
    global: &Weights,
    results: &[(Weights, f64)],
    opt: &OuterOptimizer,
    state: &mut OuterState,
) -> Result<(Weights, f64)> {
    if results.is_empty() {
        return Err(invalid("an outer step needs at least one result"));
    }
    if !(opt.lr.is_finite() && opt.lr >= 0.0) || !(0.0..1.0).contains(&opt.momentum) {
        return Err(invalid(
            "outer optimizer: lr must be ≥ 0 and momentum in [0, 1)",
        ));
    }
    let total: f64 = results.iter().map(|(_, w)| *w).sum();
    let bad = |w: f64| !w.is_finite() || w < 0.0;
    if results.iter().any(|(_, w)| bad(*w)) || total <= 0.0 || total.is_nan() {
        return Err(invalid("result weights must be ≥ 0 with a positive sum"));
    }
    for (i, (w, _)) in results.iter().enumerate() {
        if !w.same_shapes(global) {
            return Err(invalid(format!(
                "result {i} does not have the global tensors"
            )));
        }
        if !w.all_finite() {
            return Err(invalid(format!(
                "result {i} has values that are not finite"
            )));
        }
    }
    let weights: Vec<f64> = results.iter().map(|(_, w)| *w / total).collect();
    let mu = opt.momentum;
    let mut sq = 0.0f64;
    let mut next = TensorMap::new();
    let mut momentum = TensorMap::new();
    for (name, (shape, theta)) in global.map() {
        let members: Vec<&[f32]> = results
            .iter()
            .map(|(w, _)| w.get(name).expect("same shapes").1)
            .collect();
        let prev = match state.momentum.get(name) {
            Some((s, m)) if s == shape => Some(m.as_slice()),
            Some(_) => {
                return Err(invalid(format!(
                    "outer momentum of {name} has another shape"
                )));
            }
            None => None,
        };
        let mut out = Vec::with_capacity(theta.len());
        let mut mom = Vec::with_capacity(theta.len());
        for (j, &t) in theta.iter().enumerate() {
            let t = f64::from(t);
            let mut delta = 0.0f64;
            for (k, m) in members.iter().enumerate() {
                delta += weights[k] * (t - f64::from(m[j]));
            }
            sq += delta * delta;
            let m_prev = prev.map_or(0.0, |p| f64::from(p[j]));
            let m_new = (mu * m_prev + delta) as f32;
            let update = if opt.nesterov {
                delta + mu * f64::from(m_new)
            } else {
                f64::from(m_new)
            };
            out.push((t - opt.lr * update) as f32);
            mom.push(m_new);
        }
        next.insert(name.clone(), (shape.clone(), out));
        momentum.insert(name.clone(), (shape.clone(), mom));
    }
    state.momentum = momentum;
    state.steps += 1;
    Ok((Weights::from_map(next), sq.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(x: &[f32]) -> Weights {
        let mut w = Weights::new();
        w.insert("p", vec![x.len()], x.to_vec()).unwrap();
        w
    }

    fn vals(w: &Weights) -> Vec<f32> {
        w.get("p").unwrap().1.to_vec()
    }

    #[test]
    fn nesterov_matches_hand_computation() {
        // θ = [1, 2]; members [0, 2] (weight 1) and [1, 0] (weight 3).
        // w = [0.25, 0.75]; Δ = 0.25·[1, 0] + 0.75·[0, 2] = [0.25, 1.5].
        let opt = OuterOptimizer {
            lr: 0.5,
            momentum: 0.9,
            nesterov: true,
        };
        let mut s = OuterState::new();
        let results = [(w(&[0.0, 2.0]), 1.0), (w(&[1.0, 0.0]), 3.0)];
        let (g1, norm) = step(&w(&[1.0, 2.0]), &results, &opt, &mut s).unwrap();
        // m = Δ; update = Δ + 0.9·Δ = 1.9·Δ; θ = θ − 0.5·1.9·Δ.
        assert!((norm - (0.25f64.powi(2) + 1.5f64.powi(2)).sqrt()).abs() < 1e-12);
        let hand = |t: f64, d: f64| (t - 0.5 * (d + 0.9 * d)) as f32;
        assert_eq!(vals(&g1), [hand(1.0, 0.25), hand(2.0, 1.5)]);
        assert!((vals(&g1)[0] - 0.7625).abs() < 1e-7 && (vals(&g1)[1] - 0.575).abs() < 1e-7);
        // Second step from g1 with members equal to [0, 0]: Δ₂ = g1.
        let d2: Vec<f64> = vals(&g1).iter().map(|&x| f64::from(x)).collect();
        let (g2, _) = step(&g1, &[(w(&[0.0, 0.0]), 1.0)], &opt, &mut s).unwrap();
        let m1 = [0.25f64, 1.5];
        let expect: Vec<f32> = (0..2)
            .map(|j| {
                let m2 = (0.9 * m1[j] + d2[j]) as f32;
                (d2[j] - 0.5 * (d2[j] + 0.9 * f64::from(m2))) as f32
            })
            .collect();
        assert_eq!(vals(&g2), expect);
        assert_eq!(s.steps(), 2);
        // The saved state gives the same next step.
        let mut s2 = OuterState::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(s2, s);
        assert_eq!(s2.to_bytes(), s.to_bytes());
        assert!(OuterState::from_bytes(&g2.to_safetensors()).is_err());
        let a = step(&g2, &[(w(&[0.5, 0.5]), 1.0)], &opt, &mut s).unwrap();
        let b = step(&g2, &[(w(&[0.5, 0.5]), 1.0)], &opt, &mut s2).unwrap();
        assert_eq!(a.0, b.0);
    }

    #[test]
    fn plain_momentum_and_plain_training() {
        let opt = OuterOptimizer {
            lr: 0.5,
            momentum: 0.5,
            nesterov: false,
        };
        let mut s = OuterState::new();
        let (g1, _) = step(&w(&[1.0]), &[(w(&[0.0]), 1.0)], &opt, &mut s).unwrap();
        assert_eq!(vals(&g1), [0.5]); // m = 1; θ = 1 − 0.5·1
        let (g2, _) = step(&g1, &[(w(&[0.0]), 1.0)], &opt, &mut s).unwrap();
        assert_eq!(vals(&g2), [0.0]); // m = 0.5·1 + 0.5 = 1; θ = 0.5 − 0.5
        // lr 1, momentum 0, one member: the member's weights exactly.
        let plain = OuterOptimizer {
            lr: 1.0,
            momentum: 0.0,
            nesterov: true,
        };
        let member = w(&[0.123_456_7, -3.25e-7]);
        let (g, _) = step(
            &w(&[1.5, 2.0]),
            &[(member.clone(), 7.0)],
            &plain,
            &mut OuterState::new(),
        )
        .unwrap();
        assert_eq!(g, member);
    }

    #[test]
    fn bad_results_are_refused() {
        let opt = OuterOptimizer {
            lr: 0.7,
            momentum: 0.9,
            nesterov: true,
        };
        let mut s = OuterState::new();
        assert!(step(&w(&[1.0]), &[], &opt, &mut s).is_err());
        assert!(step(&w(&[1.0]), &[(w(&[f32::NAN]), 1.0)], &opt, &mut s).is_err());
        assert!(step(&w(&[1.0]), &[(w(&[1.0, 2.0]), 1.0)], &opt, &mut s).is_err());
        assert!(step(&w(&[1.0]), &[(w(&[1.0]), 0.0)], &opt, &mut s).is_err());
        assert_eq!(s.steps(), 0);
    }
}
