// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]
//! Reference implementations and statistical checks for LLM decoding
//! strategies.
//!
//! All strategies operate on a plain `f64` logits vector. The crate includes a
//! deterministic RNG, truncation and penalty rules, Mirostat-style adaptive
//! sampling, and entropy / KL / chi-square utilities.

pub mod distributions;
pub mod rng;
pub mod sampling;
pub mod stats;

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Shape(String),
    InvalidInput(String),
    Io(String),
    Parse(String),
}

impl Error {
    pub fn shape(message: impl Into<String>) -> Self {
        Self::Shape(message.into())
    }

    pub fn input(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }

    pub fn parse(message: impl Into<String>) -> Self {
        Self::Parse(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(message) => write!(f, "shape error: {message}"),
            Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Error::Io(message) => write!(f, "io error: {message}"),
            Error::Parse(message) => write!(f, "parse error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
