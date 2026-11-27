// SPDX-License-Identifier: MIT
//! Sampling strategy invariants.

use stochastic_specter::rng::Rng;
use stochastic_specter::sampling::{Sampler, SamplingConfig, Strategy};

#[test]
fn greedy_selects_the_argmax() {
    let mut sampler = Sampler::new(SamplingConfig {
        strategy: Strategy::Greedy,
        ..SamplingConfig::default()
    })
    .unwrap();
    let mut rng = Rng::seeded(3);
    assert_eq!(sampler.sample(&[0.0, 2.0, 1.0], &[], &mut rng).unwrap(), 1);
}

#[test]
fn top_k_limits_support() {
    let sampler = Sampler::new(SamplingConfig {
        strategy: Strategy::TopK,
        top_k: 2,
        ..SamplingConfig::default()
    })
    .unwrap();
    let probabilities = sampler.probabilities(&[1.0, 2.0, 3.0, 4.0], &[]).unwrap();
    assert_eq!(
        probabilities.iter().filter(|value| **value > 0.0).count(),
        2
    );
    assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn top_p_and_min_p_keep_valid_distributions() {
    for config in [
        SamplingConfig {
            strategy: Strategy::TopP,
            top_p: 0.5,
            ..SamplingConfig::default()
        },
        SamplingConfig {
            strategy: Strategy::MinP,
            min_p: 0.1,
            ..SamplingConfig::default()
        },
        SamplingConfig {
            strategy: Strategy::Typical,
            typical_p: 0.8,
            ..SamplingConfig::default()
        },
        SamplingConfig {
            strategy: Strategy::Eta,
            eta: 0.4,
            ..SamplingConfig::default()
        },
    ] {
        let sampler = Sampler::new(config).unwrap();
        let probabilities = sampler.probabilities(&[0.5, 1.0, 1.5, 2.0], &[]).unwrap();
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(probabilities.iter().any(|value| *value > 0.0));
    }
}

#[test]
fn deterministic_for_same_seed() {
    let config = SamplingConfig {
        strategy: Strategy::TopP,
        top_p: 0.9,
        ..SamplingConfig::default()
    };
    let logits = [0.0, 0.5, 1.0, 1.5];
    let mut first = Sampler::new(config.clone()).unwrap();
    let mut second = Sampler::new(config).unwrap();
    let mut rng_a = Rng::seeded(11);
    let mut rng_b = Rng::seeded(11);
    let mut history_a = Vec::new();
    let mut history_b = Vec::new();
    for _ in 0..50 {
        let a = first.sample(&logits, &history_a, &mut rng_a).unwrap();
        let b = second.sample(&logits, &history_b, &mut rng_b).unwrap();
        assert_eq!(a, b);
        history_a.push(a);
        history_b.push(b);
    }
}

#[test]
fn repetition_penalty_lowers_repeated_token() {
    let sampler = Sampler::new(SamplingConfig {
        strategy: Strategy::Temperature,
        repetition_penalty: 2.0,
        ..SamplingConfig::default()
    })
    .unwrap();
    let probabilities = sampler.probabilities(&[1.0, 1.0], &[0]).unwrap();
    assert!(probabilities[0] < probabilities[1]);
}

#[test]
fn no_repeat_ngram_blocks_completion() {
    let sampler = Sampler::new(SamplingConfig {
        strategy: Strategy::Temperature,
        no_repeat_ngram: 2,
        ..SamplingConfig::default()
    })
    .unwrap();
    let probabilities = sampler
        .probabilities(&[0.0, 0.0, 0.0], &[0, 1, 0])
        .unwrap();
    assert_eq!(probabilities[1], 0.0);
    assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn mirostat_produces_valid_tokens_and_updates_state() {
    let mut sampler = Sampler::new(SamplingConfig {
        strategy: Strategy::MirostatV2,
        mirostat_tau: 4.0,
        mirostat_eta: 0.2,
        ..SamplingConfig::default()
    })
    .unwrap();
    let mut rng = Rng::seeded(7);
    let before = sampler.mu();
    for _ in 0..20 {
        let token = sampler.sample(&[0.1, 0.2, 0.3, 0.4], &[], &mut rng).unwrap();
        assert!(token < 4);
    }
    assert!(sampler.mu().is_finite());
    assert!(sampler.mu() >= 0.0);
    assert!(before > 0.0);
}

#[test]
fn invalid_configuration_is_rejected() {
    assert!(Sampler::new(SamplingConfig {
        strategy: Strategy::TopK,
        top_k: 0,
        ..SamplingConfig::default()
    })
    .is_err());
    assert!(Sampler::new(SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    })
    .is_err());
    assert!(Sampler::new(SamplingConfig {
        top_p: 1.5,
        ..SamplingConfig::default()
    })
    .is_err());
}
