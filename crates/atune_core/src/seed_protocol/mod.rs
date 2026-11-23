//! The multi-seed protocol: trials as fans of replicates (RL headline #1).
//!
//! The ICML-2023 finding — reinforcement-learning configurations *overfit their
//! tuning seeds*, sometimes catastrophically — is a type here, not a footnote
//! ([use a multi-seed evaluation
//! protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)).
//! A [`SeedProtocol`] turns one trial into a
//! **fan of replicates**: the same configuration evaluated under *k* seeds. The
//! per-seed values are stored as sub-results and never lost; the sampler sees
//! their [`Aggregate`] as the trial's objective.
//!
//! ```
//! use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
//!
//! // Three paired (common-random-numbers) tune seeds, aggregated with the
//! // interquartile mean, and five disjoint test seeds for the final stage.
//! let protocol = SeedProtocol::new()
//!     .with_tune_seeds(3)
//!     .with_test_seeds(5)
//!     .with_pairing(Pairing::Paired)
//!     .with_aggregate(Aggregate::Iqm);
//!
//! assert!(protocol.fans());
//! assert_eq!(protocol.effective_tune_seeds(), 3);
//! // The default is single-seed: no fan, nothing changes for a non-RL study.
//! assert!(!SeedProtocol::new().fans());
//! ```
//!
//! # The three moving parts
//!
//! - **The fan width** ([`SeedProtocol::tune_seeds`]) — `k` replicates per
//!   trial. The default is `1` (OFF): a single-seed study behaves exactly as it
//!   did before this protocol existed. `k >= 2` turns on the fan.
//! - **The pairing** ([`Pairing`]) — [`Paired`](Pairing::Paired) is common
//!   random numbers: replicate *j* draws the *same* seed in every trial, so two
//!   configurations are compared under identical randomness (variance
//!   reduction, offered by nobody mainstream). [`Independent`](Pairing::Independent)
//!   folds the trial number in too, so every replicate of every trial is a
//!   fresh draw.
//! - **The aggregate** ([`Aggregate`]) — how the *k* per-seed values collapse
//!   into the one number the sampler ranks: [`Mean`](Aggregate::Mean),
//!   [`Median`](Aggregate::Median), [`Iqm`](Aggregate::Iqm) (the `rliable`
//!   lesson: robust to outlier seeds) or [`MeanMinusStd`](Aggregate::MeanMinusStd)
//!   (risk-averse).
//!
//! # The seed formulas (the load-bearing determinism detail)
//!
//! Every replicate seed is a pure function of the study seed and the pairing,
//! built from the frozen [`crate::seed::seed_for`] mixing function so it inherits the
//! [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/):
//!
//! | Pairing | Tune seed of replicate *j* | Test seed of replicate *j* |
//! |---|---|---|
//! | [`Paired`](Pairing::Paired) | <code>seed_for(study_seed, [PAIRED_TRIAL_SLOT], Replicate(j))</code> | <code>seed_for(study_seed, PAIRED_TRIAL_SLOT, Replicate([TEST_REPLICATE_OFFSET] + j))</code> |
//! | [`Independent`](Pairing::Independent) | `seed_for(study_seed, trial_number, Replicate(j))` | `seed_for(study_seed, trial_number, Replicate(TEST_REPLICATE_OFFSET + j))` |
//!
//! The paired row does **not** contain the trial number — that is the whole
//! point: replicate *j* of trial *i* and of trial *i + 1* draw the *identical*
//! seed, which is common random numbers. The tune and test streams never
//! collide because the test replicate index is shifted by
//! [`TEST_REPLICATE_OFFSET`].

mod aggregate;
mod protocol;
mod replicate_fan;

#[cfg(test)]
mod tests;

pub use aggregate::Aggregate;
pub use protocol::{
    MAX_FAN_WIDTH, PAIRED_TRIAL_SLOT, Pairing, SeedProtocol, TEST_REPLICATE_OFFSET,
};
pub use replicate_fan::{
    FAN_BLOB_KIND, FAN_BLOB_VERSION, ReplicateFan, ReplicateResult, aggregate_columns, fan_scope,
    overfit_gap,
};
pub(crate) use replicate_fan::{FAN_STATE, is_finite_row};
