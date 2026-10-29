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
mod json_safe;
mod protocol;
mod replicate_fan;

#[cfg(test)]
mod tests;

pub use aggregate::Aggregate;
pub use protocol::{Pairing, SeedProtocol};
pub use replicate_fan::{ReplicateFan, ReplicateResult, aggregate_columns, overfit_gap};

/// The fixed trial-number slot paired ([`Pairing::Paired`]) seeds are derived
/// from, in place of the real trial number.
///
/// Using a constant here is exactly what makes a paired replicate seed a pure
/// function of `(study_seed, replicate_index)` — independent of which trial is
/// being evaluated — and therefore identical across every trial. Its value is
/// part of the stability commitment: changing it resamples every paired study.
pub const PAIRED_TRIAL_SLOT: u64 = 0;

/// The offset added to a test replicate's index so the test seed stream is
/// disjoint from the tune stream.
///
/// Tune replicate *j* uses <code>[Stream::Replicate](crate::seed::Stream::Replicate)\(j)</code>; test replicate *j* uses
/// `Stream::Replicate(TEST_REPLICATE_OFFSET + j)`. As long as the tune fan
/// width stays below `2^31` (it always does — it is a handful of seeds) the two
/// streams can never overlap, so a configuration is never tested on a seed it
/// was tuned on. Part of the stability commitment.
pub const TEST_REPLICATE_OFFSET: u32 = 1 << 31;

/// The largest fan width, tune or test, a study configuration may declare.
///
/// Two limits meet here and the tighter one wins. The *correctness* limit is
/// [`TEST_REPLICATE_OFFSET`]: at or above it the tune stream would reach into
/// the test stream's replicate indices and a configuration could be tested on a
/// seed it was tuned on, while `test_seed`'s saturating add would collapse
/// every high replicate onto one stream. The *practical* limit is far lower —
/// every replicate in a fan is a whole evaluation of the objective, held in
/// memory together — so the enforced cap sits where a fan is still a fan rather
/// than an accident, and a study that wants more is asking for something the
/// aggregate was never meant to average.
pub const MAX_FAN_WIDTH: u32 = 4096;

/// The `kind` tag of the per-trial replicate-fan state blob.
///
/// The fan is persisted as a typed [`StateBlob`](crate::storage::StateBlob) on
/// an independently keyed [`Scope::Named`](crate::storage::Scope::Named) slot.
/// Historical v1 data in [`Scope::Trial`](crate::storage::Scope::Trial) remains
/// readable, but new fan and retry writes cannot collide.
pub const FAN_BLOB_KIND: &str = "atune.fan";

/// The schema version of the [`FAN_BLOB_KIND`] payload ([`ReplicateFan`]).
pub const FAN_BLOB_VERSION: u32 = 1;

pub(crate) const FAN_STATE: crate::storage::trial_state::TrialStateSpec =
    crate::storage::trial_state::TrialStateSpec::new(FAN_BLOB_KIND, FAN_BLOB_VERSION, true);

/// The independently keyed state scope for a trial's replicate fan.
///
/// Readers retain compatibility with the historical
/// [`Scope::Trial`](crate::storage::Scope::Trial) slot,
/// but all new fan writes use this key so retry lineage cannot overwrite the
/// fan (or vice versa).
#[must_use]
pub fn fan_scope(study: crate::id::StudyId, trial: crate::id::TrialId) -> crate::storage::Scope {
    FAN_STATE.scope(study, trial)
}
