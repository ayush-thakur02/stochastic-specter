// SPDX-License-Identifier: MIT
//! Statistical utility tests.

use stochastic_specter::distributions::{entropy, kl_divergence, softmax};
use stochastic_specter::stats::{chi_square_uniform, distinct_n, entropy_of_counts, mean_std};

#[test]
fn uniform_counts_match_log_vocab() {
    let entropy = entropy_of_counts(&[25, 25, 25, 25]).unwrap();
    assert!((entropy - 4.0f64.ln()).abs() < 1e-12);
}

#[test]
fn equal_counts_have_zero_chi_square() {
    let (statistic, dof) = chi_square_uniform(&[10, 10, 10]).unwrap();
    assert_eq!(statistic, 0.0);
    assert_eq!(dof, 2);
}

#[test]
fn distinct_ngrams() {
    let tokens = [1, 2, 1, 2, 1];
    assert!((distinct_n(&tokens, 1).unwrap() - 0.4).abs() < 1e-12);
    assert!((distinct_n(&tokens, 2).unwrap() - 0.5).abs() < 1e-12);
    assert!((distinct_n(&tokens, 3).unwrap() - 2.0 / 3.0).abs() < 1e-12);
}

#[test]
fn softmax_entropy_and_kl() {
    let p = softmax(&[0.0, 1.0, 2.0]).unwrap();
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(entropy(&p).unwrap() > 0.0);
    assert!(kl_divergence(&p, &p).unwrap() < 1e-12);
}

#[test]
fn mean_and_std_are_population_statistics() {
    let (mean, std) = mean_std(&[2.0, 4.0, 6.0]).unwrap();
    assert!((mean - 4.0).abs() < 1e-12);
    assert!((std - (8.0f64 / 3.0).sqrt()).abs() < 1e-12);
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(chi_square_uniform(&[5]).is_err());
    assert!(distinct_n(&[1, 2], 0).is_err());
    assert!(mean_std(&[]).is_err());
    assert!(entropy_of_counts(&[0, 0]).is_err());
}
