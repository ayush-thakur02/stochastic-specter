// SPDX-License-Identifier: MIT
//! Deterministic PCG32 generator for sampling experiments.

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    increment: u64,
}

const MULTIPLIER: u64 = 6_364_136_223_846_793_005;
const DEFAULT_INCREMENT: u64 = 1_442_695_040_888_963_407;

impl Rng {
    pub fn seeded(seed: u64) -> Self {
        let mut rng = Self {
            state: 0,
            increment: (seed << 1) | 1,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(DEFAULT_INCREMENT);
        rng.next_u32();
        rng
    }

    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(MULTIPLIER).wrapping_add(self.increment);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rotation = (old >> 59) as u32;
        xorshifted.rotate_right(rotation)
    }

    pub fn next_f64(&mut self) -> f64 {
        (f64::from(self.next_u32()) + 0.5) / (f64::from(u32::MAX) + 1.0)
    }

    /// Samples an index from a normalized probability vector.
    pub fn sample(&mut self, probabilities: &[f64]) -> usize {
        if probabilities.is_empty() {
            return 0;
        }
        let threshold = self.next_f64();
        let mut cumulative = 0.0;
        for (index, probability) in probabilities.iter().enumerate() {
            cumulative += probability;
            if threshold <= cumulative {
                return index;
            }
        }
        probabilities.len() - 1
    }

    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproducible() {
        let mut a = Rng::seeded(8);
        let mut b = Rng::seeded(8);
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
    }

    #[test]
    fn samples_stay_in_range() {
        let mut rng = Rng::seeded(1);
        let probabilities = [0.2, 0.3, 0.5];
        for _ in 0..1000 {
            assert!(rng.sample(&probabilities) < 3);
        }
    }
}
