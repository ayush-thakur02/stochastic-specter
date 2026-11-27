// SPDX-License-Identifier: MIT
//! Sampling throughput benchmark.

use std::hint::black_box;
use std::time::Instant;

use stochastic_specter::rng::Rng;
use stochastic_specter::sampling::{Sampler, SamplingConfig, Strategy};

fn measure<F>(name: &str, vocab: usize, samples: usize, repetitions: usize, mut operation: F)
where
    F: FnMut(),
{
    for _ in 0..1 {
        operation();
    }
    let mut timings = Vec::with_capacity(repetitions);
    for _ in 0..repetitions {
        let start = Instant::now();
        operation();
        timings.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = timings[timings.len() / 2];
    let p95 = timings[(timings.len() * 95 / 100).min(timings.len() - 1)];
    println!("{name},{vocab},{samples},{median:.6},{p95:.6}");
}

fn logits(vocab: usize, rng: &mut Rng) -> Vec<f64> {
    (0..vocab)
        .map(|index| rng.normal() + 3.0 * (vocab - index) as f64 / vocab as f64)
        .collect()
}

fn main() {
    println!("benchmark,vocab,samples,median_ms,p95_ms");
    let sample_count = 20_000usize;
    for &vocab in &[64usize, 512, 4096] {
        let mut rng = Rng::seeded(42);
        let logits = logits(vocab, &mut rng);
        for (name, strategy) in [
            ("greedy", Strategy::Greedy),
            ("temperature", Strategy::Temperature),
            ("top_p", Strategy::TopP),
            ("top_k", Strategy::TopK),
        ] {
            let config = SamplingConfig {
                strategy,
                top_k: 40,
                top_p: 0.9,
                ..SamplingConfig::default()
            };
            measure(name, vocab, sample_count, 3, || {
                let mut sampler = Sampler::new(config.clone()).unwrap();
                let mut local_rng = Rng::seeded(9);
                let mut history = Vec::with_capacity(128);
                for _ in 0..sample_count {
                    let token = sampler.sample(&logits, &history, &mut local_rng).unwrap();
                    black_box(token);
                    history.push(token);
                    if history.len() > 128 {
                        history.remove(0);
                    }
                }
            });
        }
    }
}
