#![forbid(unsafe_code)]
//! An out-of-tree sampler and scheduler, written the way a plugin author would
//! write them.
//!
//! # Why this crate exists
//!
//! A release criterion asks that "the guide's example plugin crate compiles
//! against the frozen traits". Nothing in the repository provisioned such a
//! crate: `examples/rust/custom_sampler.rs` is a workspace *example binary*,
//! compiled as part of `atune` with the facade and all its features in scope,
//! which is not the situation a plugin author is in. An earlier audit tested
//! the criterion by writing a crate outside the repository — it compiled, its
//! property test passed, and then it was gone, leaving nothing that keeps the
//! criterion met. This crate is that check, made standing: the workspace gate
//! compiles it on every run.
//!
//! It is deliberately *not* a copy of `custom_sampler.rs`. A second copy of the
//! same sampler would prove only that the same code still compiles; a different
//! one — antithetic pairs rather than stratification — exercises a different part
//! of the seam and reads as an independent implementation, which is what the
//! criterion is really about.
//!
//! # What it proves, and what it does not
//!
//! `cargo test -p atune_plugin_example` proves the strong statement: the seams are
//! implementable with `atune_core` as the **only** dependency and its default
//! features **off**, because `-p` is what keeps cargo from unifying `system` back
//! in from the other workspace members. A workspace-wide `cargo test` compiles
//! this crate too, but with `system` unified on, so it proves the weaker "the
//! traits are usable from outside" — still worth having, and it is the run that
//! happens on every push.
//!
//! The dispatch-only release-staging workflow adds a stronger package-boundary
//! check. It copies this crate unchanged into a disposable workspace, places the
//! extracted `atune_core` crate archive at this manifest's relative path, proves
//! that no `atune_core` feature was enabled, then builds and runs these tests.
//! That is proof about the staged archive bytes, not a claim that a registry
//! publication exists; only a clean consumer resolving the published version can
//! close that final gap.
//!
//! # The sampler
//!
//! [`Antithetic`] is uniform random search with its draws mirrored in pairs. Trial
//! `2k` draws a unit coordinate `u` for each parameter; trial `2k + 1` uses
//! `1 - u`. Under a serial run, each completed pair covers both sides of the
//! unit interval. If the predecessor has not completed with its parameter
//! recorded, the odd trial falls back to its own uniform draw. This is a classic variance-reduction
//! trick that fits the seam because the framework hands a sampler the trial
//! number and a seed derived from it.
//!
//! One property comes out of the trait's own contract rather than from this
//! implementation being careful: **per-name derivation**, so a value survives
//! an edit to the search space. The seed for a parameter is
//! <code>[seed_for_name](seed::seed_for_name)\(trial seed, name)</code>, never the next number out
//! of one per-trial stream, which is what makes `x` keep its value when `y` is
//! added beside it.
//!
//! # What writing it found out, and what it costs
//!
//! An antithetic sampler needs trial `2k + 1` to know what trial `2k` drew, and the
//! seam gives it no way to *derive* that: [`TrialMeta::sampler_seed`] is already
//! per-trial-number, so the two halves of a pair are handed unrelated seeds, and
//! [`StudyView`] exposes directions, the space and trial iterators but **no study
//! seed**. [`Sampler::reseed`], the natural place to receive one, is never called
//! outside tests. The only working route is the one below: read the predecessor's
//! *recorded* value back out of the view and mirror that.
//!
//! That is a real cost, stated here because a plugin author pays it too. It moves
//! this sampler off the **stateless** row of the seam's own table — it is
//! history-dependent, like `Tpe`, so it promises single-worker determinism plus
//! replay rather than order-independence, and a two-worker run may pair trials
//! differently from a one-worker run. `parallelism(1)` is therefore part of the
//! contract of the test below, not an accident of it. Nothing is *persisted*
//! either way: [`Sampler::state`] stays `None`, because everything it needs is
//! already in the study's own history.
//!
//! # The scheduler
//!
//! [`Ceiling`] prunes a trial whose first objective is worse than a fixed bound
//! from a given step on. It sits in the opposite corner of the seam from the
//! sampler: a decision reads only the report in front of it, so it is
//! stateless and order-independent, persists nothing, and accepts a multi-seed
//! fan's aligned aggregate as just another report. Its tests run real studies in
//! both directions and check every trial's fate against the rule.
//!
//! The crate stops at these two seams. A storage backend proves itself against
//! the conformance suite, which `atune_core` exports only behind its
//! `conformance` feature, and the release-staging check above refuses any
//! `atune_core` feature in this manifest.

use atune_core::error::Result;
use atune_core::sampler::Sampler;
use atune_core::seed;
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::StudyView;
use atune_core::trial::TrialMeta;

mod ceiling;

pub use ceiling::Ceiling;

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
    /// Creates the sampler.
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

#[cfg(test)]
mod tests {
    use super::Antithetic;
    use atune_core::error::{Error, Result};
    use atune_core::sampler::Sampler;
    use atune_core::space::{Distribution, ParamSpec, Scale, SpaceSchema};
    use atune_core::study::{Budget, Study, StudyConfig};
    use std::sync::Arc;

    /// The bounds of both parameters.
    const LOW: f64 = -5.0;
    /// The upper bound of both parameters.
    const HIGH: f64 = 5.0;
    /// An even number of trials, so every pair is complete.
    const TRIALS: u64 = 16;
    /// The seed that makes the run reproducible.
    const SEED: u64 = 42;

    /// Reports a broken invariant as an error the assertions can print.
    fn broken(detail: impl Into<String>) -> Error {
        Error::Conflict(detail.into())
    }

    /// The two-parameter space both studies below search.
    fn space() -> Result<SpaceSchema> {
        SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_float(LOW, HIGH)?)?,
            ParamSpec::try_new("y", Distribution::try_new_with_float(LOW, HIGH)?)?,
        ])
    }

    /// Runs a short study under the sampler and returns `x` per trial number.
    ///
    /// This is the registration a plugin author is looking for: a study takes an
    /// `Arc<dyn Sampler>`, and an out-of-tree type goes exactly where `Random`
    /// would. Everything else here is the assertion machinery.
    fn run(sampler: Arc<dyn Sampler>) -> Result<Vec<(u64, f64)>> {
        let space = space()?;
        let study = Study::builder()
            .sampler(sampler)
            .budget(Budget::new_with_trials(TRIALS))
            .create(
                StudyConfig::new("atune_plugin_example")
                    .with_seed(SEED)
                    .with_space(space.clone()),
            )?;

        // A quadratic bowl: dull on purpose, because the sampler is the subject.
        study.optimize(|ctx| {
            let x = ctx.suggest_f64("x", LOW..=HIGH, Scale::Linear)?;
            let y = ctx.suggest_f64("y", LOW..=HIGH, Scale::Linear)?;
            Ok((x * x + y * y).into())
        })?;

        let view = study.view()?;
        let distribution = space
            .distribution("x")
            .ok_or_else(|| broken("the space has no `x`"))?;
        let mut units: Vec<(u64, f64)> = Vec::new();
        for trial in view.completed() {
            let value = trial
                .params
                .get("x")
                .ok_or_else(|| broken("a completed trial has no `x`"))?;
            units.push((trial.number.get(), distribution.to_unit(value)?));
        }
        units.sort_by_key(|(number, _)| *number);
        Ok(units)
    }

    #[test]
    fn a_study_runs_under_an_out_of_tree_sampler() -> Result<()> {
        let units = run(Arc::new(Antithetic::new()))?;
        assert_eq!(
            units.len(),
            usize::try_from(TRIALS).unwrap(),
            "every trial completed"
        );
        for (_, unit) in &units {
            assert!(
                (0.0..1.0).contains(unit),
                "a drawn value must lie in its support: {unit}"
            );
        }
        Ok(())
    }

    #[test]
    fn each_pair_of_trials_is_mirrored() -> Result<()> {
        let units = run(Arc::new(Antithetic::new()))?;
        for pair in units.chunks(2) {
            let [(even, first), (odd, second)] = pair else {
                panic!("an even trial count yields whole pairs, got {pair:?}");
            };
            assert_eq!(even % 2, 0, "the first of a pair is the even trial");
            assert_eq!(odd, &(even + 1), "a pair is consecutive");
            // Not an exact equality: `1.0 - u` is exact, but the value makes a
            // round trip through `from_unit`/`to_unit` and the parameter's own
            // representation, which is not promised to be bit-exact.
            let sum = first + second;
            assert!(
                (sum - 1.0).abs() < 1e-9,
                "trials {even}/{odd} must mirror: {first} + {second} = {sum}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_sampler_is_deterministic_across_studies() -> Result<()> {
        // The promise the trait asks of a history-dependent sampler run on one
        // worker, checked rather than claimed: same seed, same space, same
        // draws — in a second study built from scratch.
        let once = run(Arc::new(Antithetic::new()))?;
        let twice = run(Arc::new(Antithetic::new()))?;
        assert_eq!(
            once, twice,
            "a single-worker history-dependent sampler repeats exactly"
        );
        Ok(())
    }

    #[test]
    fn nothing_is_persisted() -> Result<()> {
        // A sampler with nothing of its own to persist that returned a blob here
        // would be asking the framework to restore it, and `restore_state` would then have to undo
        // whatever the trial number already decided.
        assert!(Antithetic::new().state()?.is_none());
        Ok(())
    }
}
