// SPDX-License-Identifier: MIT
//! Probability helpers: softmax, entropy, KL divergence, and normalization.

use crate::{Error, Result};

/// Row softmax with max subtraction. `-inf` entries are allowed and become
/// zero probability; `+inf` and `NaN` are rejected.
pub fn softmax(logits: &[f64]) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(Error::input("logits must not be empty"));
    }
    if logits
        .iter()
        .any(|value| value.is_nan() || *value == f64::INFINITY)
    {
        return Err(Error::input("logits contain NaN or positive infinity"));
    }
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !maximum.is_finite() {
        return Err(Error::input("all logits are negative infinity"));
    }
    let mut probabilities: Vec<f64> = logits
        .iter()
        .map(|value| (value - maximum).exp())
        .collect();
    let sum: f64 = probabilities.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::input("softmax normalization failed"));
    }
    for probability in &mut probabilities {
        *probability /= sum;
    }
    Ok(probabilities)
}

/// Log-softmax with max subtraction.
pub fn log_softmax(logits: &[f64]) -> Result<Vec<f64>> {
    let probabilities = softmax(logits)?;
    Ok(probabilities
        .iter()
        .map(|probability| probability.ln())
        .collect())
}

/// Validates a probability vector.
pub fn validate_probabilities(probabilities: &[f64]) -> Result<()> {
    if probabilities.is_empty() {
        return Err(Error::input("probability vector must not be empty"));
    }
    let mut sum = 0.0;
    for probability in probabilities {
        if !probability.is_finite() || *probability < 0.0 {
            return Err(Error::input(
                "probabilities must be finite and non-negative",
            ));
        }
        sum += probability;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(Error::input(format!(
            "probabilities sum to {sum}, expected 1"
        )));
    }
    Ok(())
}

/// Renormalizes non-negative weights.
pub fn normalize(weights: &[f64]) -> Result<Vec<f64>> {
    if weights.is_empty() {
        return Err(Error::input("weights must not be empty"));
    }
    let mut sum = 0.0;
    for weight in weights {
        if !weight.is_finite() || *weight < 0.0 {
            return Err(Error::input("weights must be finite and non-negative"));
        }
        sum += weight;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Err(Error::input("weights have zero total mass"));
    }
    Ok(weights.iter().map(|weight| weight / sum).collect())
}

/// Shannon entropy in nats. Zero probabilities contribute zero.
pub fn entropy(probabilities: &[f64]) -> Result<f64> {
    validate_probabilities(probabilities)?;
    Ok(probabilities
        .iter()
        .filter(|probability| **probability > 0.0)
        .map(|probability| -probability * probability.ln())
        .sum())
}

/// Kullback-Leibler divergence `D_KL(p || q)` in nats.
pub fn kl_divergence(p: &[f64], q: &[f64]) -> Result<f64> {
    if p.len() != q.len() {
        return Err(Error::shape("KL vectors have different lengths"));
    }
    validate_probabilities(p)?;
    validate_probabilities(q)?;
    let mut divergence = 0.0;
    for (left, right) in p.iter().zip(q.iter()) {
        if *left > 0.0 {
            if *right <= 0.0 {
                return Err(Error::input("q assigns zero mass where p is positive"));
            }
            divergence += left * (left / right).ln();
        }
    }
    Ok(divergence)
}

/// Entropy of integer counts, normalized internally.
pub fn entropy_from_counts(counts: &[usize]) -> Result<f64> {
    if counts.is_empty() {
        return Err(Error::input("counts must not be empty"));
    }
    let total: usize = counts.iter().sum();
    if total == 0 {
        return Err(Error::input("counts have zero total"));
    }
    let probabilities: Vec<f64> = counts
        .iter()
        .map(|count| *count as f64 / total as f64)
        .collect();
    entropy(&probabilities)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let probabilities = softmax(&[1.0, 2.0, 3.0, -1.0]).unwrap();
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn uniform_entropy_is_log_vocab() {
        let probabilities = vec![0.25; 4];
        assert!((entropy(&probabilities).unwrap() - 4.0f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn kl_to_self_is_zero() {
        let probabilities = softmax(&[0.5, -1.0, 2.0]).unwrap();
        assert!(kl_divergence(&probabilities, &probabilities).unwrap() < 1e-12);
    }

    #[test]
    fn invalid_probabilities_are_rejected() {
        assert!(validate_probabilities(&[0.5, 0.4]).is_err());
        assert!(softmax(&[]).is_err());
        assert!(softmax(&[f64::NAN]).is_err());
        assert!(normalize(&[0.0, 0.0]).is_err());
    }
}
