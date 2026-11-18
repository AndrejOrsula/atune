//! [`Antithetic`]: an out-of-tree sampler, uniform random search with its
//! draws mirrored in pairs.
//!
//! The crate documentation explains why it reads its predecessor's recorded
//! value back, and what that costs.

use atune_core::error::Result;
use atune_core::sampler::Sampler;
use atune_core::seed;
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::StudyView;
use atune_core::trial::TrialMeta;

/// 2^53, the number of representable `f64` fractions in `[0, 1)`.
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

/// Uniform sampling with antithetic pairs: trial `2k + 1` mirrors trial `2k`.
///
/// History-dependent — see the crate documentation for why it cannot be
/// stateless — and persists nothing. Construct it with [`Antithetic::new`].
///
/// A unit struct, and that is the point: everything it needs is either handed to
/// it per trial or already recorded in the study. A sampler holding interior
/// mutability would owe the determinism contract an explanation, and would have to
/// persist that state through [`Sampler::state`] to survive a resume.
#[derive(Debug, Clone, Copy, Default)]
pub struct Antithetic;

impl Antithetic {
    /// Creates the sampler. It holds no state, so every value is the same as
    /// [`Antithetic::default`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

/// Draws one parameter: the whole sampler, in one function.
///
/// An even trial draws uniformly from its own seed. An odd trial mirrors what its
/// predecessor *recorded*, and falls back to its own draw when there is nothing to
/// mirror — a predecessor that failed or was pruned, or is still running under
/// another worker: only a completed trial's value is mirrored. The fallback is a uniform draw rather
/// than an error on purpose: an unpaired trial is a worse sample, not a broken
/// study.
///
/// # Errors
///
/// Whatever [`Distribution::from_unit`] or [`Distribution::to_unit`] reports for a
/// malformed distribution, propagated verbatim — a sampler has no better answer
/// than the distribution's own.
fn draw(
    study: &StudyView,
    trial: &TrialMeta,
    name: &str,
    dist: &Distribution,
) -> Result<ParamValue> {
    let number = trial.number.get();
    if number % 2 == 1
        && let Some(unit) = recorded_unit(study, number - 1, name, dist)?
    {
        // `1.0 - unit` of a `unit` in `[0, 1)` can be exactly 1.0, which
        // `from_unit` does not accept, so it is clamped to 1's neighbour: one
        // representable step out of 2^53, as against one trial in 2^53 failing for
        // arithmetic reasons.
        return dist.from_unit((1.0 - unit).clamp(0.0, ONE_BELOW));
    }
    dist.from_unit(fraction(seed::seed_for_name(trial.sampler_seed, name)))
}

/// The unit coordinate a completed trial recorded for one parameter.
///
/// `Ok(None)` when that trial has not completed or recorded no such parameter,
/// which is the case an odd trial must handle rather than assume away.
///
/// # Errors
///
/// Whatever [`Distribution::to_unit`] reports for a value outside its support.
fn recorded_unit(
    study: &StudyView,
    number: u64,
    name: &str,
    dist: &Distribution,
) -> Result<Option<f64>> {
    for trial in study.completed() {
        if trial.number.get() != number {
            continue;
        }
        if let Some(value) = trial.params.get(name) {
            return Ok(Some(dist.to_unit(value)?));
        }
    }
    Ok(None)
}

/// The largest `f64` strictly below 1.0.
///
/// `from_unit` takes `[0, 1)`, and mirroring `u = 0.0` produces exactly `1.0`,
/// which is outside it. Clamping to the neighbour of 1 keeps the mirror inside the
/// contract and costs one representable step out of 2^53 — as against rejecting
/// the draw, which would make one trial in 2^53 fail for arithmetic reasons.
const ONE_BELOW: f64 = 1.0 - f64::EPSILON / 2.0;

/// A seed's top 53 bits as a fraction in `[0, 1)`.
///
/// 53 bits is what an `f64` holds exactly, so the division cannot round.
fn fraction(seed: u64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "`seed >> 11` is 53 bits, which an f64 holds exactly — that is the point of the \
                  shift"
    )]
    let bits = (seed >> 11) as f64;
    bits / TWO_POW_53
}

impl Sampler for Antithetic {
    /// The study's declared space, or an empty one.
    ///
    /// An empty schema is legal and means "sample everything independently", which
    /// this sampler answers identically through
    /// [`sample_independent`](Sampler::sample_independent).
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
    }

    /// Draws every parameter of the joint space.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut params = Assignment::new();
        for spec in space {
            params.insert(
                spec.name(),
                draw(study, trial, spec.name(), spec.distribution())?,
            );
        }
        Ok(params)
    }

    /// Draws one parameter the relative space did not cover.
    ///
    /// Identical to what [`sample_relative`](Sampler::sample_relative) would have
    /// produced for it: a parameter that migrates between the declared space and
    /// the define-by-run fallback must keep its value.
    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        draw(study, trial, name, dist)
    }

    /// Nothing to reseed.
    ///
    /// The hook exists for a sampler with auxiliary randomness of its own. Every
    /// seed this one uses comes from [`TrialMeta`], which the framework has
    /// already made worker-independent, so the correct implementation is empty —
    /// not a hidden `self.rng = …` that would make a draw depend on which worker
    /// called it.
    fn reseed(&self, _seed: u64) {}
}
