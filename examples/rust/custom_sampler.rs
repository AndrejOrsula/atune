//! Implements the [`Sampler`] trait and runs a study under it.
//!
//! A sampler is the seam that chooses a trial's parameters, and it is a *public*
//! trait: everything the built-in samplers get, an out-of-tree sampler gets too.
//! This example implements one end to end — the trait, the determinism it has to
//! promise, and the one line that registers it — and then checks the property it
//! was written for.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example custom_sampler
//! ```
//!
//! # The sampler
//!
//! [`Stratified`] is uniform random search with the variance taken out of it. It
//! splits each parameter's support into `k` equal strata and sends trial number
//! *n* into stratum *n* mod *k*, jittered inside it. Sixteen uniform draws can
//! easily leave a third of a range unvisited; sixteen draws in eight strata
//! cannot leave any stratum unvisited, because the stratum is chosen by the trial
//! number rather than drawn.
//!
//! # This example is Rust-only, on purpose
//!
//! There is no `examples/python/custom_sampler.py`. `atune.samplers` hands out
//! opaque handles to samplers implemented in Rust; a Python object cannot
//! implement the [`Sampler`] trait, so there is nothing to pair against and
//! `examples/parity.toml` lists this file as `unpaired` with that reason. It is
//! still *run* by `cargo dev run-examples`, and the assertions below are the
//! reason that matters: an example nobody executes is a claim, not a test.
//!
//! # Three things the trait asks of an implementation
//!
//! 1. **Determinism is derived, not stored.** The framework hands each trial a
//!    [`sampler_seed`] that is already a pure function of `(study seed, trial
//!    number)`. Mixing it with the parameter *name* through
//!    [`seed::seed_for_name`] —
//!    the same derivation [`atune::Random`] uses — is what makes a value depend on
//!    `(study seed, trial number, parameter name)` and nothing else: not on the
//!    worker that ran the trial, not on the order the space is iterated in, and
//!    not on which *other* parameters exist.
//! 2. **Nothing is drawn sequentially.** A sampler that pulled its values from
//!    one per-trial stream would change every parameter's value when the search
//!    space gains, loses or reorders a parameter, silently invalidating a study's
//!    history. Per-name derivation is what buys stability under a space edit.
//! 3. **Sample the unit interval, not the parameter.** All the awkwardness — log
//!    scaling, step snapping, integer rounding, categorical labels — lives in
//!    [`Distribution::from_unit`], so a sampler produces a `f64` in `[0, 1)` and
//!    lets the distribution do the rest. That is also why this sampler works
//!    unchanged for an `int`, a `bool` or a categorical parameter.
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

/// The study's name.
const STUDY: &str = "custom_sampler";

/// How many configurations to evaluate.
const TRIALS: u64 = 64;

/// How many strata each parameter's support is split into.
///
/// A divisor of [`TRIALS`], so every stratum is visited the same number of times
/// and the assertion at the end of `main` is exact rather than approximate.
const STRATA: u32 = 8;

/// The seed that makes this run reproducible.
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
/// **Stateless**, which is the strongest determinism promise the framework
/// offers: the assignment for trial number *n* is a pure function of
/// `(study seed, n, space)`, so a 16-worker study evaluates exactly the
/// configuration set a single-worker one does. Nothing is persisted
/// ([`state`](Sampler::state) stays `None`) and there is nothing to restore.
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

    /// Draws one parameter — the whole sampler in one function.
    ///
    /// `trial.number` picks the stratum and `seed::seed_for_name(trial.sampler_seed,
    /// name)` jitters inside it, so two parameters of one trial land in the same
    /// stratum index but at different points of it, and the same parameter of two
    /// consecutive trials lands in different strata.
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
    /// An empty schema is legal and means "sample everything independently": a
    /// define-by-run study that declares no space sends every parameter through
    /// [`sample_independent`](Sampler::sample_independent) instead, and this
    /// sampler answers both the same way.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
    }

    /// Draws every parameter of the joint space.
    ///
    /// The whole space arrives at once so that a sampler *can* model correlations
    /// between parameters. This one does not — it is stratified, not joint — but
    /// the seam is where a sampler that does would put it.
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
    /// Identical to what [`sample_relative`](Sampler::sample_relative) would
    /// have produced for it — deliberately: a parameter that migrates between the
    /// declared space and the define-by-run fallback must keep its value.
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
    /// This hook exists for a sampler with auxiliary randomness of its own, so
    /// that two workers do not draw the same numbers. A stateless sampler takes
    /// every seed it uses from [`TrialMeta`], which the framework has already
    /// made worker-independent, so the correct implementation is empty — not a
    /// hidden `self.rng = …` that would make the draw depend on which worker
    /// called it.
    fn reseed(&self, _seed: u64) {}
}
// --8<-- [end:sampler]

// --8<-- [start:objective]
/// A 2-D quadratic bowl, minimised at the origin.
///
/// Deliberately dull: this example is about the sampler, and a multimodal
/// objective would make the printed best trial a statement about the objective
/// instead.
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
    // Registering a sampler is one line: the study takes an `Arc<dyn Sampler>`,
    // and an out-of-tree type goes exactly where atune's built-in samplers go.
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
    // The property the sampler exists for, checked rather than claimed: trial `n`
    // drew its `x` from stratum `n mod STRATA`, and every stratum was visited the
    // same number of times. `to_unit` is `from_unit`'s inverse, so this reads the
    // stratum back out of the *stored* parameter rather than out of the sampler.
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
