//! Calibration: how fast this machine runs the engine.

use std::time::{Duration, Instant};

use candle_core::{DType, Tensor};

use crate::net::device;

/// Sustained f32 matrix-multiply throughput, in GFLOP/s, measured with
/// 256 × 256 products for about `budget` (at least one product). Returns 0
/// if the backend fails.
pub fn cpu_gflops(budget: Duration) -> f64 {
    const N: usize = 256;
    let run = || -> candle_core::Result<f64> {
        let dev = device();
        let a = Tensor::ones((N, N), DType::F32, &dev)?.affine(0.5, 0.0)?;
        let b = Tensor::ones((N, N), DType::F32, &dev)?.affine(0.25, 0.0)?;
        // Warm-up (thread pool, allocations).
        a.matmul(&b)?;
        let start = Instant::now();
        let mut iters = 0u64;
        loop {
            let c = a.matmul(&b)?;
            std::hint::black_box(c);
            iters += 1;
            if start.elapsed() >= budget {
                break;
            }
        }
        let secs = start.elapsed().as_secs_f64().max(1e-9);
        Ok(2.0 * (N * N * N) as f64 * iters as f64 / secs / 1e9)
    };
    run().unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn measures_something() {
        let g = super::cpu_gflops(std::time::Duration::from_millis(50));
        assert!(g > 0.1, "{g}");
    }
}
