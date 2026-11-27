// SPDX-License-Identifier: MIT
//! Statistical summaries used to compare decoding strategies.

use std::collections::HashSet;

use crate::distributions::{entropy, entropy_from_counts, kl_divergence};
use crate::{Error, Result};

pub use crate::distributions::entropy_from_counts as counts_entropy;

/// Pearson chi-square statistic against a uniform distribution.
/// Returns `(statistic, degrees_of_freedom)`.
pub fn chi_square_uniform(counts: &[usize]) -> Result<(f64, usize)> {
    if counts.len() < 2 {
        return Err(Error::input("chi-square needs at least two categories"));
    }
    let total: usize = counts.iter().sum();
    if total == 0 {
        return Err(Error::input("counts have zero total"));
    }
    let expected = total as f64 / counts.len() as f64;
    let statistic = counts
        .iter()
        .map(|count| {
            let difference = *count as f64 - expected;
            difference * difference / expected
        })
        .sum();
    Ok((statistic, counts.len() - 1))
}

/// Ratio of unique n-grams to total n-grams. Returns zero when the sequence is
/// shorter than `n`.
pub fn distinct_n(tokens: &[usize], n: usize) -> Result<f64> {
    if n == 0 {
        return Err(Error::input("n must be positive"));
    }
    if tokens.len() < n {
        return Ok(0.0);
    }
    let total = tokens.len() - n + 1;
    let mut unique = HashSet::new();
    for window in tokens.windows(n) {
        unique.insert(window.to_vec());
    }
    Ok(unique.len() as f64 / total as f64)
}

/// Entropy of a probability vector.
pub fn distribution_entropy(probabilities: &[f64]) -> Result<f64> {
    entropy(probabilities)
}

/// KL divergence wrapper.
pub fn distribution_kl(p: &[f64], q: &[f64]) -> Result<f64> {
    kl_divergence(p, q)
}

/// Mean and population standard deviation.
pub fn mean_std(values: &[f64]) -> Result<(f64, f64)> {
    if values.is_empty() {
        return Err(Error::input("values must not be empty"));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::input("values must be finite"));
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| {
            let difference = value - mean;
            difference * difference
        })
        .sum::<f64>()
        / values.len() as f64;
    Ok((mean, variance.sqrt()))
}

/// Convenience wrapper for entropy of counts.
pub fn entropy_of_counts(counts: &[usize]) -> Result<f64> {
    entropy_from_counts(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_counts_have_zero_chi_square() {
        let (statistic, dof) = chi_square_uniform(&[10, 10, 10, 10]).unwrap();
        assert_eq!(statistic, 0.0);
        assert_eq!(dof, 3);
    }

    #[test]
    fn distinct_ngrams_counts_uniques() {
        let tokens = [1, 2, 1, 2, 1];
        assert!((distinct_n(&tokens, 2).unwrap() - 0.5).abs() < 1e-12);
        assert!((distinct_n(&tokens, 3).unwrap() - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn mean_std_known_values() {
        let (mean, std) = mean_std(&[1.0, 2.0, 3.0]).unwrap();
        assert!((mean - 2.0).abs() < 1e-12);
        assert!((std - (2.0f64 / 3.0).sqrt()).abs() < 1e-12);
    }
}
