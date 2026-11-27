// SPDX-License-Identifier: MIT
//! Decoding strategies with explicit probability transformations.

use std::collections::HashMap;

use crate::distributions::{entropy, normalize, softmax};
use crate::rng::Rng;
use crate::{Error, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Strategy {
    Greedy,
    Temperature,
    TopK,
    TopP,
    MinP,
    Typical,
    Eta,
    MirostatV1,
    MirostatV2,
}

#[derive(Clone, Debug)]
pub struct SamplingConfig {
    pub strategy: Strategy,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub min_p: f64,
    pub typical_p: f64,
    pub eta: f64,
    pub mirostat_tau: f64,
    pub mirostat_eta: f64,
    pub repetition_penalty: f64,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub no_repeat_ngram: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            strategy: Strategy::TopP,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.9,
            min_p: 0.0,
            typical_p: 1.0,
            eta: 1.0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            no_repeat_ngram: 0,
        }
    }
}

/// Stateful sampler. The only state is the Mirostat surprise target `mu`.
#[derive(Clone, Debug)]
pub struct Sampler {
    config: SamplingConfig,
    mu: f64,
}

impl Sampler {
    pub fn new(config: SamplingConfig) -> Result<Self> {
        validate_config(&config)?;
        let mu = 2.0 * config.mirostat_tau;
        Ok(Self { config, mu })
    }

    pub fn config(&self) -> &SamplingConfig {
        &self.config
    }

    pub fn mu(&self) -> f64 {
        self.mu
    }

    /// Final normalized probabilities after penalties and truncation. For
    /// greedy decoding this returns the softmax of the penalized logits.
    pub fn probabilities(&self, logits: &[f64], history: &[usize]) -> Result<Vec<f64>> {
        self.filtered(logits, history)
    }

    /// Samples one token and updates Mirostat state when applicable.
    pub fn sample(
        &mut self,
        logits: &[f64],
        history: &[usize],
        rng: &mut Rng,
    ) -> Result<usize> {
        if self.config.strategy == Strategy::Greedy {
            let adjusted = apply_penalties(&self.config, logits, history)?;
            let mut best = 0usize;
            let mut best_value = f64::NEG_INFINITY;
            for (index, value) in adjusted.iter().enumerate() {
                if *value > best_value {
                    best_value = *value;
                    best = index;
                }
            }
            if !best_value.is_finite() {
                return Err(Error::input("no token has finite score"));
            }
            return Ok(best);
        }
        let probabilities = self.filtered(logits, history)?;
        let token = rng.sample(&probabilities);
        if matches!(
            self.config.strategy,
            Strategy::MirostatV1 | Strategy::MirostatV2
        ) {
            let probability = probabilities[token].max(f64::MIN_POSITIVE);
            let surprise = -probability.ln();
            self.mu = (self.mu
                - self.config.mirostat_eta * (surprise - self.config.mirostat_tau))
                .max(0.0);
        }
        Ok(token)
    }

    fn filtered(&self, logits: &[f64], history: &[usize]) -> Result<Vec<f64>> {
        let adjusted = apply_penalties(&self.config, logits, history)?;
        let scaled: Vec<f64> = adjusted
            .iter()
            .map(|value| value / self.config.temperature)
            .collect();
        match self.config.strategy {
            Strategy::Greedy => softmax(&adjusted),
            Strategy::Temperature => softmax(&scaled),
            Strategy::TopK => {
                let probabilities = softmax(&scaled)?;
                top_k(probabilities, self.config.top_k)
            }
            Strategy::TopP => {
                let probabilities = softmax(&scaled)?;
                top_p(probabilities, self.config.top_p)
            }
            Strategy::MinP => {
                let probabilities = softmax(&scaled)?;
                min_p(probabilities, self.config.min_p)
            }
            Strategy::Typical => {
                let probabilities = softmax(&scaled)?;
                typical(probabilities, self.config.typical_p)
            }
            Strategy::Eta => {
                let probabilities = softmax(&scaled)?;
                eta(probabilities, self.config.eta)
            }
            Strategy::MirostatV1 => {
                let probabilities = softmax(&scaled)?;
                let k = (self.mu.exp().round() as usize).max(1);
                top_k(probabilities, k)
            }
            Strategy::MirostatV2 => {
                let probabilities = softmax(&scaled)?;
                mirostat_v2(probabilities, self.mu)
            }
        }
    }
}

fn validate_config(config: &SamplingConfig) -> Result<()> {
    if !config.temperature.is_finite() || config.temperature <= 0.0 {
        return Err(Error::input("temperature must be positive and finite"));
    }
    if !config.top_p.is_finite() || config.top_p <= 0.0 || config.top_p > 1.0 {
        return Err(Error::input("top_p must be in (0, 1]"));
    }
    if !config.min_p.is_finite() || config.min_p < 0.0 || config.min_p > 1.0 {
        return Err(Error::input("min_p must be in [0, 1]"));
    }
    if !config.typical_p.is_finite() || config.typical_p <= 0.0 || config.typical_p > 1.0 {
        return Err(Error::input("typical_p must be in (0, 1]"));
    }
    if !config.eta.is_finite() || config.eta <= 0.0 || config.eta > 1.0 {
        return Err(Error::input("eta must be in (0, 1]"));
    }
    if !config.mirostat_tau.is_finite() || config.mirostat_tau <= 0.0 {
        return Err(Error::input("mirostat_tau must be positive and finite"));
    }
    if !config.mirostat_eta.is_finite() || config.mirostat_eta <= 0.0 {
        return Err(Error::input("mirostat_eta must be positive and finite"));
    }
    if !config.repetition_penalty.is_finite() || config.repetition_penalty <= 0.0 {
        return Err(Error::input("repetition_penalty must be positive and finite"));
    }
    if !config.frequency_penalty.is_finite() || config.frequency_penalty < 0.0 {
        return Err(Error::input("frequency_penalty must be finite and non-negative"));
    }
    if !config.presence_penalty.is_finite() || config.presence_penalty < 0.0 {
        return Err(Error::input("presence_penalty must be finite and non-negative"));
    }
    if config.strategy == Strategy::TopK && config.top_k == 0 {
        return Err(Error::input("top_k strategy requires top_k > 0"));
    }
    Ok(())
}

fn apply_penalties(
    config: &SamplingConfig,
    logits: &[f64],
    history: &[usize],
) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(Error::input("logits must not be empty"));
    }
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(Error::input("logits must be finite"));
    }
    let mut adjusted = logits.to_vec();
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &token in history {
        if token < logits.len() {
            *counts.entry(token).or_insert(0) += 1;
        }
    }
    for (&token, &count) in &counts {
        if config.repetition_penalty != 1.0 {
            if adjusted[token] > 0.0 {
                adjusted[token] /= config.repetition_penalty;
            } else {
                adjusted[token] *= config.repetition_penalty;
            }
        }
        adjusted[token] -= config.frequency_penalty * count as f64;
        adjusted[token] -= config.presence_penalty;
    }
    if config.no_repeat_ngram > 0 {
        mask_repeated_ngram(&mut adjusted, history, config.no_repeat_ngram);
    }
    Ok(adjusted)
}

fn mask_repeated_ngram(logits: &mut [f64], history: &[usize], ngram: usize) {
    if ngram == 0 {
        return;
    }
    if ngram == 1 {
        for &token in history {
            if token < logits.len() {
                logits[token] = f64::NEG_INFINITY;
            }
        }
        return;
    }
    let prefix_length = ngram - 1;
    if history.len() < prefix_length {
        return;
    }
    let prefix = &history[history.len() - prefix_length..];
    let mut blocked = Vec::new();
    for start in 0..=history.len() - prefix_length {
        if &history[start..start + prefix_length] == prefix {
            let next = start + prefix_length;
            if next < history.len() {
                blocked.push(history[next]);
            }
        }
    }
    for token in blocked {
        if token < logits.len() {
            logits[token] = f64::NEG_INFINITY;
        }
    }
}

fn renormalize(probabilities: Vec<f64>) -> Result<Vec<f64>> {
    if probabilities.iter().any(|value| !value.is_finite() || *value < 0.0) {
        return Err(Error::input("truncated probabilities are invalid"));
    }
    normalize(&probabilities)
}

fn top_k(mut probabilities: Vec<f64>, k: usize) -> Result<Vec<f64>> {
    if k == 0 || k >= probabilities.len() {
        return renormalize(probabilities);
    }
    let mut indices: Vec<usize> = (0..probabilities.len()).collect();
    indices.sort_by(|&left, &right| {
        probabilities[right]
            .partial_cmp(&probabilities[left])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(left.cmp(&right))
    });
    for &index in indices.iter().skip(k) {
        probabilities[index] = 0.0;
    }
    renormalize(probabilities)
}

fn top_p(mut probabilities: Vec<f64>, p: f64) -> Result<Vec<f64>> {
    if p >= 1.0 {
        return renormalize(probabilities);
    }
    let mut indices: Vec<usize> = (0..probabilities.len()).collect();
    indices.sort_by(|&left, &right| {
        probabilities[right]
            .partial_cmp(&probabilities[left])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(left.cmp(&right))
    });
    let mut cumulative = 0.0;
    let mut keep = vec![false; probabilities.len()];
    for &index in &indices {
        keep[index] = true;
        cumulative += probabilities[index];
        if cumulative >= p {
            break;
        }
    }
    for (index, keep_value) in keep.iter().enumerate() {
        if !keep_value {
            probabilities[index] = 0.0;
        }
    }
    renormalize(probabilities)
}

fn min_p(mut probabilities: Vec<f64>, min_probability: f64) -> Result<Vec<f64>> {
    if min_probability <= 0.0 {
        return renormalize(probabilities);
    }
    let maximum = probabilities.iter().copied().fold(0.0f64, f64::max);
    let threshold = min_probability * maximum;
    for probability in &mut probabilities {
        if *probability < threshold {
            *probability = 0.0;
        }
    }
    renormalize(probabilities)
}

fn typical(mut probabilities: Vec<f64>, mass: f64) -> Result<Vec<f64>> {
    let h = entropy(&normalize(&probabilities)?)?;
    let mut indices: Vec<usize> = (0..probabilities.len()).collect();
    indices.sort_by(|&left, &right| {
        let left_score = surprise_score(probabilities[left], h);
        let right_score = surprise_score(probabilities[right], h);
        left_score
            .partial_cmp(&right_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(left.cmp(&right))
    });
    let mut cumulative = 0.0;
    let mut keep = vec![false; probabilities.len()];
    for &index in &indices {
        keep[index] = true;
        cumulative += probabilities[index];
        if cumulative >= mass {
            break;
        }
    }
    for (index, keep_value) in keep.iter().enumerate() {
        if !keep_value {
            probabilities[index] = 0.0;
        }
    }
    renormalize(probabilities)
}

fn surprise_score(probability: f64, entropy_value: f64) -> f64 {
    if probability <= 0.0 {
        f64::INFINITY
    } else {
        (-probability.ln() - entropy_value).abs()
    }
}

fn eta(mut probabilities: Vec<f64>, eta_value: f64) -> Result<Vec<f64>> {
    for probability in &mut probabilities {
        if *probability > eta_value {
            *probability = eta_value;
        }
    }
    renormalize(probabilities)
}

fn mirostat_v2(mut probabilities: Vec<f64>, mu: f64) -> Result<Vec<f64>> {
    let faces = probabilities.len();
    let mut best = 0usize;
    for index in 1..faces {
        if probabilities[index] > probabilities[best] {
            best = index;
        }
    }
    for (index, probability) in probabilities.iter_mut().enumerate() {
        if *probability <= 0.0 {
            *probability = 0.0;
            continue;
        }
        if -probability.ln() > mu {
            *probability = 0.0;
        }
    }
    let total: f64 = probabilities.iter().sum();
    if total <= 0.0 {
        probabilities[best] = 1.0;
    }
    renormalize(probabilities)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn greedy_picks_the_maximum() {
        let mut sampler = Sampler::new(SamplingConfig {
            strategy: Strategy::Greedy,
            ..SamplingConfig::default()
        })
        .unwrap();
        let mut rng = Rng::seeded(1);
        assert_eq!(sampler.sample(&[0.1, 3.0, -2.0], &[], &mut rng).unwrap(), 1);
    }

    #[test]
    fn top_k_support_is_bounded() {
        let sampler = Sampler::new(SamplingConfig {
            strategy: Strategy::TopK,
            top_k: 2,
            ..SamplingConfig::default()
        })
        .unwrap();
        let probabilities = sampler.probabilities(&[1.0, 2.0, 3.0, 4.0], &[]).unwrap();
        let support = probabilities.iter().filter(|value| **value > 0.0).count();
        assert_eq!(support, 2);
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn top_p_keeps_at_least_one() {
        let sampler = Sampler::new(SamplingConfig {
            strategy: Strategy::TopP,
            top_p: 0.01,
            ..SamplingConfig::default()
        })
        .unwrap();
        let probabilities = sampler.probabilities(&[1.0, 2.0, 3.0], &[]).unwrap();
        assert!(probabilities.iter().any(|value| *value > 0.0));
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn deterministic_for_the_same_seed() {
        let config = SamplingConfig {
            strategy: Strategy::TopP,
            top_p: 0.9,
            ..SamplingConfig::default()
        };
        let logits = [0.1, 0.2, 0.3, 0.4, 0.5];
        let mut first = Sampler::new(config.clone()).unwrap();
        let mut second = Sampler::new(config).unwrap();
        let mut rng_a = Rng::seeded(9);
        let mut rng_b = Rng::seeded(9);
        let mut history_a = Vec::new();
        let mut history_b = Vec::new();
        for _ in 0..20 {
            let a = first.sample(&logits, &history_a, &mut rng_a).unwrap();
            let b = second.sample(&logits, &history_b, &mut rng_b).unwrap();
            assert_eq!(a, b);
            history_a.push(a);
            history_b.push(b);
        }
    }

    #[test]
    fn no_repeat_ngram_blocks_tokens() {
        let sampler = Sampler::new(SamplingConfig {
            strategy: Strategy::Temperature,
            no_repeat_ngram: 2,
            ..SamplingConfig::default()
        })
        .unwrap();
        let history = [0usize, 1, 0];
        let probabilities = sampler.probabilities(&[0.0, 0.0, 0.0], &history).unwrap();
        assert_eq!(probabilities[1], 0.0);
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
    }
}
