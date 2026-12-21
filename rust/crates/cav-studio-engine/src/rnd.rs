//! Deterministic random numbers.
//!
//! Only the ChaCha8 stream itself is relied on (its output is fixed by the
//! algorithm), never `rand`'s distribution code, so dataset versions and
//! samplers keep their bits across dependency upgrades.

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};

pub(crate) type Rng = ChaCha8Rng;

/// A generator for one purpose (`stream`) of one seed. Different streams of
/// the same seed are independent.
pub(crate) fn rng(seed: u64, stream: &str) -> Rng {
    let mut h = blake3::Hasher::new();
    h.update(b"cav-studio/rng/");
    h.update(stream.as_bytes());
    h.update(b"/");
    h.update(&seed.to_le_bytes());
    ChaCha8Rng::from_seed(*h.finalize().as_bytes())
}

/// A seed derived from a parent seed and a few integers.
pub(crate) fn derive(seed: u64, stream: &str, parts: &[u64]) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(b"cav-studio/seed/");
    h.update(stream.as_bytes());
    h.update(b"/");
    h.update(&seed.to_le_bytes());
    for p in parts {
        h.update(&p.to_le_bytes());
    }
    let b = h.finalize();
    u64::from_le_bytes(b.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// Uniform in `[0, 1)` with 53 bits.
pub(crate) fn unit(r: &mut Rng) -> f64 {
    (r.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Uniform in `0..n` (`n > 0`), by multiply-shift.
pub(crate) fn below(r: &mut Rng, n: usize) -> usize {
    debug_assert!(n > 0);
    ((r.next_u64() as u128 * n as u128) >> 64) as usize
}

/// Standard normal by Box–Muller.
pub(crate) fn normal(r: &mut Rng) -> f64 {
    let u1 = 1.0 - unit(r); // (0, 1]
    let u2 = unit(r);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Fisher–Yates.
pub(crate) fn shuffle<T>(r: &mut Rng, xs: &mut [T]) {
    for i in (1..xs.len()).rev() {
        let j = below(r, i + 1);
        xs.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_stable_and_independent() {
        let a: Vec<u64> = (0..4).map(|_| rng(7, "a").next_u64()).collect();
        assert!(a.windows(2).all(|w| w[0] == w[1]));
        assert_ne!(rng(7, "a").next_u64(), rng(7, "b").next_u64());
        assert_ne!(rng(7, "a").next_u64(), rng(8, "a").next_u64());
    }

    #[test]
    fn below_and_unit_stay_in_range() {
        let mut r = rng(1, "t");
        for n in 1..50 {
            assert!(below(&mut r, n) < n);
            let u = unit(&mut r);
            assert!((0.0..1.0).contains(&u));
        }
    }
}
