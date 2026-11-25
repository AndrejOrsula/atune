//! Implements [`Sampler`] and runs a study with it, including a check of its
//! determinism guarantee.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example custom_sampler
//! ```
//!
//! # The sampler
//!
//! [`Stratified`] splits each parameter into `k` equal strata. Trial *n* uses
//! stratum *n* mod *k*, with a seeded jitter inside it, so each stratum is
//! visited evenly rather than left to chance.
//!
//! # This example is Rust-only, on purpose
//!
//! There is no Python twin: Python cannot implement this Rust trait, so
//! `examples/parity.toml` marks the file `unpaired`. `cargo dev run-examples`
//! still executes it, and its assertions check the behavior directly.
//!
//! # Three things the trait asks of an implementation
//!
//! 1. **Derive each draw by name.** The framework's [`sampler_seed`] depends on
//!    study seed and trial number. Mixing it with the parameter name via
//!    [`seed::seed_for_name`] makes each value independent of worker, iteration
//!    order, and other parameters, as in [`atune::Random`].
//! 2. **Avoid a shared per-trial stream.** Adding or reordering a parameter must
//!    not change existing values and invalidate the study's history.
//! 3. **Draw in `[0, 1)`.** [`Distribution::from_unit`] handles scaling, steps,
//!    rounding, and categories, so the sampler works for every parameter type.
//!
//! [`sampler_seed`]: atune::trial::TrialMeta::sampler_seed
//! [`seed::seed_for_name`]: atune::atune_core::seed::seed_for_name

use std::collections::BTreeMap;
use std::sync::Arc;

use atune::atune_core::seed;
use atune::space::{Assignment, Distribution, ParamSpec, SpaceSchema};
use atune::study::StudyView;
use atune::trial::TrialMeta;
use atune::{Budget, Error, ParamValue, Result, Sampler, Scale, Study, StudyConfig};

const STUDY: &str = "custom_sampler";

const TRIALS: u64 = 64;

/// How many strata each parameter's support is split into.
///
/// A divisor of [`TRIALS`], so every stratum is visited the same number of times
/// and the assertion at the end of `main` is exact rather than approximate.
const STRATA: u32 = 8;

const SEED: u64 = 42;

/// The bounds of both parameters, and of the bowl this study minimises.
const LOW: f64 = -5.0;
/// The upper bound of both parameters.
const HIGH: f64 = 5.0;

/// 2^53, the number of representable `f64` fractions in `[0, 1)`.
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

// --8<-- [start:sampler]
/// Stratified uniform sampling: trial *n* draws from stratum *n* mod `strata`.
///
/// Stateless: each trial's assignment depends only on `(study seed, trial
/// number, space)`, so worker count cannot change the configuration set. No
/// state is persisted or restored ([`state`](Sampler::state) is `None`).
#[derive(Debug, Clone, Copy)]
struct Stratified {
    /// How many equal parts each parameter's support is split into.
    strata: u32,
}

impl Stratified {
    /// Creates the sampler.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `strata` is zero: "no strata" is not a
    /// degenerate stratification, it is a division by zero, and a constructor
    /// that accepted it would fail later inside a worker thread.
    fn try_new(strata: u32) -> Result<Self> {
        if strata == 0 {
            return Err(Error::InvalidSpace(
                "a stratified sampler needs at least one stratum".to_owned(),
            ));
        }
        Ok(Self { strata })
    }

    /// Draws one parameter, using the trial number for its stratum and its name
    /// for the seeded jitter.
    ///
    /// # Errors
    ///
    /// Whatever [`Distribution::from_unit`] reports for a malformed
    /// distribution, propagated verbatim.
    fn draw(self, trial: &TrialMeta, name: &str, dist: &Distribution) -> Result<ParamValue> {
        let stratum = trial.number.get() % u64::from(self.strata);
        let jitter = fraction(seed::seed_for_name(trial.sampler_seed, name));
        #[allow(
            clippy::cast_precision_loss,
            reason = "`stratum` is smaller than `strata`, a u32, so the conversion is exact"
        )]
        let unit = (stratum as f64 + jitter) / f64::from(self.strata);
        dist.from_unit(unit)
    }
}

/// A seed's top 53 bits as a fraction in `[0, 1)`.
///
/// 53 bits is what an `f64` holds exactly, so the division by 2^53 is the only
/// arithmetic here and it cannot round.
fn fraction(seed: u64) -> f64 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "`seed >> 11` is 53 bits, which an f64 holds exactly — that is the point of the shift"
    )]
    let bits = (seed >> 11) as f64;
    bits / TWO_POW_53
}

impl Sampler for Stratified {
    /// The study's declared space, or an empty one.
    ///
    /// An empty schema is legal; define-by-run parameters then use
    /// [`sample_independent`](Sampler::sample_independent).
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
    }

    /// Draws every parameter of the joint space.
    ///
    /// Samples the declared space together; samplers can use this seam to model
    /// correlations between parameters.
    fn sample_relative(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut params = Assignment::new();
        for spec in space {
            params.insert(
                spec.name(),
                self.draw(trial, spec.name(), spec.distribution())?,
            );
        }
        Ok(params)
    }

    /// Draws one parameter the relative space did not cover.
    ///
    /// Uses the same derivation as [`sample_relative`](Sampler::sample_relative),
    /// so moving a parameter between those paths preserves its value.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.draw(trial, name, dist)
    }

    /// Nothing to reseed.
    ///
    /// All randomness comes from the worker-independent seed in [`TrialMeta`],
    /// so this stateless sampler has nothing to reseed.
    fn reseed(&self, _seed: u64) {}
}
// --8<-- [end:sampler]

// --8<-- [start:objective]
/// A 2-D quadratic bowl, minimised at the origin.
///
/// Keeps the example focused on sampling.
fn bowl(x: f64, y: f64) -> f64 {
    x * x + y * y
}
// --8<-- [end:objective]

fn main() -> Result<()> {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(LOW, HIGH)?)?,
        ParamSpec::try_new("y", Distribution::try_new_with_float(LOW, HIGH)?)?,
    ])?;

    // --8<-- [start:register]
    // Register a custom sampler where a built-in sampler would go.
    let study = Study::builder()
        .sampler(Arc::new(Stratified::try_new(STRATA)?))
        .budget(Budget::new_with_trials(TRIALS))
        .create(
            StudyConfig::new(STUDY)
                .with_seed(SEED)
                .with_space(space.clone()),
        )?;

    study.optimize(|ctx| {
        let x = ctx.suggest_f64("x", LOW..=HIGH, Scale::Linear)?;
        let y = ctx.suggest_f64("y", LOW..=HIGH, Scale::Linear)?;
        Ok(bowl(x, y).into())
    })?;
    // --8<-- [end:register]

    // --8<-- [start:check]
    // Check each stored `x` by mapping it back to unit space; every trial must
    // fall in its assigned stratum, and all strata must have equal counts.
    let view = study.view()?;
    let distribution = space
        .distribution("x")
        .ok_or_else(|| Error::NotFound("the space has no `x`".to_owned()))?;
    let mut visits: BTreeMap<u64, u64> = BTreeMap::new();
    for trial in view.completed() {
        let value = trial
            .params
            .get("x")
            .ok_or_else(|| Error::NotFound("a trial has no `x`".to_owned()))?;
        let unit = distribution.to_unit(value)?;
        let stratum = trial.number.get() % u64::from(STRATA);
        let (low, high) = stratum_bounds(stratum);
        if unit < low || unit >= high {
            return Err(Error::Conflict(format!(
                "trial {} drew `x` at unit {unit:?}, outside stratum {stratum} [{low:?}, {high:?})",
                trial.number.get()
            )));
        }
        *visits.entry(stratum).or_default() += 1;
    }

    let expected = TRIALS / u64::from(STRATA);
    let counts: Vec<u64> = visits.values().copied().collect();
    println!("{TRIALS} trials, {STRATA} strata, seed {SEED}");
    println!("visits per stratum of `x`: {counts:?} (expected {expected} each)");
    for stratum in 0..u64::from(STRATA) {
        let count = visits.get(&stratum).copied().unwrap_or_default();
        if count != expected {
            return Err(Error::Conflict(format!(
                "stratum {stratum} was visited {count} times, not {expected}"
            )));
        }
    }
    // --8<-- [end:check]

    let best = study
        .best_trial()?
        .ok_or_else(|| Error::NotFound("no trial completed".to_owned()))?;
    let value = best
        .single_objective_value()
        .ok_or_else(|| Error::NotFound("the best trial has no objective value".to_owned()))?;
    println!("best trial #{}: f = {value:.6}", best.number.get());
    for (name, param) in &best.params {
        println!("  {name} = {param}");
    }
    Ok(())
}

/// The half-open unit bounds `[low, high)` of one stratum.
fn stratum_bounds(stratum: u64) -> (f64, f64) {
    #[allow(
        clippy::cast_precision_loss,
        reason = "`stratum` is below `STRATA`, a u32, so the conversion is exact"
    )]
    let index = stratum as f64;
    let width = 1.0 / f64::from(STRATA);
    (index * width, (index + 1.0) * width)
}
