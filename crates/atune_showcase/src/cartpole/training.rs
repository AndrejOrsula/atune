//! Augmented Random Search training state and objective for `CartPole`.

use super::{
    DIRECTIONS, Hyper, INITIAL_WEIGHTS, ITERATIONS, MAX_STEPS, START_SPREAD, State, TRAIN_SEED,
    WEIGHTS, environment,
};
use crate::training;
use crate::training::STEPS;
use core::array;
use core::str::Split;

/// Training draws per epoch: per iteration and direction, one sign per weight
/// and one start-state component per state variable.
pub(super) const DRAWS_PER_EPOCH: u64 =
    ((WEIGHTS + size_of::<State>() / size_of::<f64>()) * DIRECTIONS) as u64 * ITERATIONS as u64;

/// The most epochs a checkpoint may claim, so the counters never overflow. A
/// fork trains nine epochs past its parent's, so only a fork chain of about
/// 477 million trials could reach it.
pub(super) const MAX_EPOCH: u64 = 1 << 32;

/// A training run's state: what a checkpoint holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Learner {
    /// The policy's weights.
    pub weights: [f64; WEIGHTS],
    /// Completed epochs.
    pub epoch: u64,
    /// How many training draws have been taken from [`TRAIN_SEED`]: the
    /// generator's position.
    pub draws: u64,
    /// The sum of the completed epochs' shortfalls ([`environment::evaluate`]).
    pub shortfall: f64,
}

impl Default for Learner {
    fn default() -> Self {
        Self::new()
    }
}

impl Learner {
    /// A fresh run at [`INITIAL_WEIGHTS`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            weights: INITIAL_WEIGHTS,
            epoch: 0,
            draws: 0,
            shortfall: 0.0,
        }
    }

    /// The value to report: the mean shortfall over the completed epochs, or
    /// the current policy's shortfall before the first.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "epoch counts are a few dozen")]
    pub fn value(&self) -> f64 {
        if self.epoch == 0 {
            environment::evaluate(&self.weights)
        } else {
            self.shortfall / self.epoch as f64
        }
    }

    /// The next training draw, in `[−1, 1)`.
    fn draw(&mut self) -> f64 {
        let value = training::unit_noise(TRAIN_SEED, self.draws);
        self.draws += 1;
        value
    }

    /// One ARS iteration at `hyper`.
    #[expect(clippy::cast_precision_loss, reason = "direction counts are a handful")]
    pub fn iterate(&mut self, hyper: Hyper) {
        let mut deltas = [[0.0; WEIGHTS]; DIRECTIONS];
        let mut returns = [[0.0; 2]; DIRECTIONS];
        for (delta, pair) in deltas.iter_mut().zip(&mut returns) {
            for component in delta.iter_mut() {
                *component = if self.draw() < 0.0 { -1.0 } else { 1.0 };
            }
            let start: State = array::from_fn(|_| START_SPREAD * self.draw());
            let plus = array::from_fn(|w| self.weights[w] + hyper.noise * delta[w]);
            let minus = array::from_fn(|w| self.weights[w] - hyper.noise * delta[w]);
            *pair = [
                f64::from(environment::episode(&plus, start)),
                f64::from(environment::episode(&minus, start)),
            ];
        }
        let count = (2 * DIRECTIONS) as f64;
        let mean = returns.iter().flatten().sum::<f64>() / count;
        let variance = returns
            .iter()
            .flatten()
            .map(|r| (r - mean) * (r - mean))
            .sum::<f64>()
            / count;
        let sigma = variance.sqrt();
        if sigma <= 0.0 {
            return;
        }
        let scale = hyper.step_size / (DIRECTIONS as f64 * sigma);
        for w in 0..WEIGHTS {
            let sum: f64 = deltas
                .iter()
                .zip(&returns)
                .map(|(delta, [plus, minus])| (plus - minus) * delta[w])
                .sum();
            self.weights[w] += scale * sum;
        }
    }

    /// One epoch: [`ITERATIONS`] ARS iterations at `hyper`, then the
    /// evaluation. Returns the run's value so far ([`Self::value`]).
    pub fn train_epoch(&mut self, hyper: Hyper) -> f64 {
        for _ in 0..ITERATIONS {
            self.iterate(hyper);
        }
        self.epoch += 1;
        self.shortfall += environment::evaluate(&self.weights);
        self.value()
    }

    /// The checkpoint text: `ars2`, the epoch, the draw position, the
    /// shortfall sum's bits and each weight's bits, in hexadecimal and
    /// separated by `:`, so a restored run continues bit for bit.
    #[must_use]
    pub fn checkpoint(&self) -> String {
        use core::fmt::Write as _;

        let mut text = format!(
            "ars2:{:x}:{:x}:{:x}",
            self.epoch,
            self.draws,
            self.shortfall.to_bits()
        );
        for weight in self.weights {
            let _ = write!(text, ":{:x}", weight.to_bits());
        }
        text
    }

    /// Parses [`Self::checkpoint`]; `None` for any other text, a non-finite
    /// weight, a shortfall sum outside `[0, 500 × epoch]` (each epoch's
    /// shortfall is in `[0, 500]`), an epoch beyond 2³², or a draw position
    /// that is not the epoch's.
    #[must_use]
    pub fn from_checkpoint(text: &str) -> Option<Self> {
        let mut parts = checkpoint_fields(text)?;
        let epoch = checkpoint_number(&mut parts)?;
        let draws = checkpoint_number(&mut parts)?;
        if !checkpoint_position_is_valid(epoch, draws) {
            return None;
        }
        let shortfall = f64::from_bits(checkpoint_number(&mut parts)?);
        if !checkpoint_shortfall_is_valid(epoch, shortfall) {
            return None;
        }
        let weights = checkpoint_weights(&mut parts)?;
        if !checkpoint_has_no_trailing_fields(&mut parts) {
            return None;
        }
        Some(Self {
            weights,
            epoch,
            draws,
            shortfall,
        })
    }
}

fn checkpoint_fields(text: &str) -> Option<Split<'_, char>> {
    let mut parts = text.split(':');
    if parts.next()? != "ars2" {
        return None;
    }
    Some(parts)
}

fn checkpoint_has_no_trailing_fields(parts: &mut Split<'_, char>) -> bool {
    parts.next().is_none()
}

fn checkpoint_position_is_valid(epoch: u64, draws: u64) -> bool {
    epoch <= MAX_EPOCH && draws == epoch * DRAWS_PER_EPOCH
}

fn checkpoint_shortfall_is_valid(epoch: u64, shortfall: f64) -> bool {
    #[expect(
        clippy::cast_precision_loss,
        reason = "the epoch is at most 2³², exact in f64"
    )]
    let most = f64::from(MAX_STEPS) * epoch as f64;
    (0.0..=most).contains(&shortfall)
}

fn checkpoint_number(parts: &mut Split<'_, char>) -> Option<u64> {
    u64::from_str_radix(parts.next()?, 16).ok()
}

fn checkpoint_weights(parts: &mut Split<'_, char>) -> Option<[f64; WEIGHTS]> {
    let mut weights = [0.0; WEIGHTS];
    for weight in &mut weights {
        *weight = f64::from_bits(checkpoint_number(parts)?);
        if !weight.is_finite() {
            return None;
        }
    }
    Some(weights)
}

/// The objective at `(x, y) = (log10 α, log10 ν)`: a fresh run's mean
/// shortfall over its [`STEPS`] epochs. The heatmap shows it; an unscheduled
/// trial reports it.
#[must_use]
pub fn objective(x: f64, y: f64) -> f64 {
    let (_learner, value) = train(x, y);
    value
}

/// A fresh run's [`STEPS`] epochs at `(log10 α, log10 ν)`: the final learner
/// and its value.
#[must_use]
pub fn train(x: f64, y: f64) -> (Learner, f64) {
    let hyper = Hyper::new(x, y);
    let mut learner = Learner::new();
    for _ in 0..STEPS {
        let _ = learner.train_epoch(hyper);
    }
    let value = learner.value();
    (learner, value)
}

#[cfg(test)]
mod tests {
    use super::Learner;

    #[test]
    fn checkpoint_accepts_the_maximum_epoch() {
        let checkpoint = "ars2:100000000:4800000000:0:0:0:0:0:0";
        let learner = Learner::from_checkpoint(checkpoint).expect("maximum epoch is valid");

        assert_eq!(learner.epoch, 0x1_0000_0000);
        assert_eq!(learner.draws, 0x48_0000_0000);
        assert_eq!(learner.shortfall.to_bits(), 0.0_f64.to_bits());
        assert!(
            learner
                .weights
                .iter()
                .all(|weight| weight.to_bits() == 0.0_f64.to_bits())
        );
    }

    #[test]
    fn checkpoint_rejects_the_epoch_after_the_maximum() {
        let checkpoint = "ars2:100000001:4800000048:0:0:0:0:0:0";
        assert!(Learner::from_checkpoint(checkpoint).is_none());
    }
}
