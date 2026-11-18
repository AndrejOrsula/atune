//! Uniform random sampling, keyed per parameter name.
// Design provenance:
// the determinism contract — `docs/concepts/determinism.md`;
// the single transform layer — `docs/concepts/search-spaces.md`.

use crate::error::Result;
use crate::seed;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::trial::TrialMeta;
use crate::view::StudyView;
use rand_chacha::ChaCha8Rng;
#[cfg(test)]
use std::collections::BTreeMap;

/// Samples every parameter independently and uniformly over its support.
///
/// The baseline sampler, and the one every other sampler is compared against.
/// It is **stateless**: it holds no fields, persists nothing, and learns
/// nothing from history.
///
/// # Determinism
///
/// Each value is a pure function of `(trial.sampler_seed, parameter name,
/// distribution)` — the [determinism
/// contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/).
/// Concretely, one draw is
///
/// ```text
/// rng   = ChaCha8Rng::seed_from_u64(seed_for_name(trial.sampler_seed, name))
/// value = distribution.from_unit(<one uniform coordinate from rng>)
/// ```
///
/// and `trial.sampler_seed` is itself `seed_for(study_seed, trial_number,
/// Stream::Sampler)`. Three properties follow, and all three are asserted by
/// this module's tests:
///
/// 1. **The assignment of trial number `n` depends only on
///    `(study seed, n, space)`** — not on wall clock, thread interleaving,
///    completion order or worker count. A 16-thread study evaluates exactly
///    the configuration set a single-threaded one does.
/// 2. **A parameter's value is stable under space edits.** Because nothing is
///    drawn sequentially, adding, removing or reordering a parameter leaves
///    every other parameter of every trial untouched.
/// 3. **[`sample_relative`](crate::sampler::Sampler::sample_relative) and
///    [`sample_independent`](crate::sampler::Sampler::sample_independent) agree.** They run the
///    identical per-name derivation, so a parameter that migrates between the
///    relative space and the independent fallback keeps its value.
///
/// # Uniformity
///
/// Sampling happens in unit space and goes through
/// [`Distribution::from_unit`], so log scaling, step snapping and categorical
/// mapping have exactly one implementation.
/// What "uniform" means depends on how `from_unit` reads the coordinate, so
/// there are two draws, chosen by whether that map is **affine** in `u`:
///
/// | Distribution | Draw | Uniform over |
/// |---|---|---|
/// | `Cat`, `Bool` | cell index `k`, coordinate `(k + 0.5) / n` | the choices |
/// | `Int { log: false, .. }` | cell index | the integers of the grid |
/// | `Float { step: Some(_), log: false }` | cell index | the grid points |
/// | `Int { log: true, .. }` | raw coordinate in `[0, 1)` | `ln(value)`, **not** the integers |
/// | `Float { step: None, .. }` (linear or log) | raw coordinate in `[0, 1)` | the value / `ln(value)` |
///
/// The cell-index draw is the better choice wherever it is *correct*: a raw
/// coordinate would give the two endpoints half the weight of every interior
/// point, because `from_unit` rounds to the nearest cell. It is only correct
/// when the coordinate maps affinely onto the grid, which is exactly the
/// non-logarithmic case. A logarithmic `Int` reports a
/// [`cardinality`](Distribution::cardinality) — it counts the *linear* step
/// grid — but `from_unit` maps the coordinate *exponentially*, so cell centres
/// do not land on value cells: the draw would be neither uniform in the
/// integers nor uniform in the log, and the top of the range would be
/// unreachable. It therefore takes the raw coordinate, which is what a
/// log-scaled distribution means and what reaches both declared bounds.
///
/// Consequently a log-scaled draw is **not** uniform over its integers: small
/// values are deliberately favoured, which is the entire point of asking for a
/// log scale. Both declared bounds are reachable in every case.
///
/// Either way the result satisfies [`Distribution::contains`], which the tests
/// sweep over every distribution kind.
///
/// ```
/// use atune_core::id::{TrialId, TrialNumber};
/// use atune_core::sampler::{Random, Sampler};
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
/// use atune_core::study::StudyView;
/// use atune_core::trial::TrialMeta;
///
/// let space = SpaceSchema::try_new([
///     ParamSpec::try_new("lr", Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap()).unwrap(),
///     ParamSpec::try_new("layers", Distribution::try_new_with_int(1, 8).unwrap()).unwrap(),
/// ])
/// .unwrap();
///
/// let sampler = Random::new();
/// let view = StudyView::new(atune_core::id::StudyId::new(0), vec![], Some(space.clone()));
/// let trial = TrialMeta::new_with_study_seed(TrialId::new(1), TrialNumber::new(7), 42);
///
/// let params = sampler.sample_relative(&view, &trial, &space).unwrap();
/// let lr = params.get("lr").unwrap();
///
/// // The independent fallback reproduces the joint draw exactly.
/// let alone = sampler
///     .sample_independent(&view, &trial, "lr", space.distribution("lr").unwrap())
///     .unwrap();
/// assert_eq!(&alone, lr);
/// ```
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Random;

impl Random {
    /// Creates the sampler. It holds no state, so every value draws the same
    /// samples for the same trial seeds as [`Random::default`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Draws one parameter from `base` — the whole sampler in one function.
    ///
    /// `base` is the trial's
    /// [`sampler_seed`](crate::trial::TrialMeta::sampler_seed). Exposed because
    /// it *is* the contract: any sampler that wants "the uniform draw this
    /// parameter would have got" (a fallback, a restart, a comparison) must
    /// produce the same bits, and the only way to guarantee that is to call
    /// this.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if the
    /// distribution is malformed — propagated verbatim from
    /// [`Distribution::from_unit`].
    pub fn draw(&self, base: u64, name: &str, dist: &Distribution) -> Result<ParamValue> {
        let mut rng = seed::rng_from_seed(seed::seed_for_name(base, name));
        dist.from_unit(unit_coordinate(dist, &mut rng))
    }
}

/// Draws the unit coordinate for one value of `dist`.
///
/// See the *Uniformity* section of [`Random`] for the full table and the
/// reasoning; the rule is that the cell-index draw is taken only when
/// [`Distribution::from_unit`] is **affine** in the coordinate, because
/// inverting a cell index through a non-affine map does not produce that cell.
fn unit_coordinate(dist: &Distribution, rng: &mut ChaCha8Rng) -> f64 {
    use rand::RngExt;

    // A logarithmic numeric support has a `cardinality` (it counts the linear
    // step grid) but an exponential `from_unit`, so a cell centre is not the
    // coordinate of that cell: the draw would miss values and never reach
    // `high`. Uniformity is defined in log space there, which is precisely the
    // raw coordinate. (`Float { log: true, step: Some(_) }` is rejected at
    // construction, so this arm only really fires for `Int { log: true }`.)
    if matches!(
        dist,
        Distribution::Float { log: true, .. } | Distribution::Int { log: true, .. }
    ) {
        return rng.random::<f64>();
    }
    match dist.cardinality() {
        // `random_range` requires a non-empty range; `cardinality` never
        // reports `Some(0)`, but the guard keeps that an invariant rather than
        // an assumption (no implicit panics on a library path).
        Some(count) if count > 0 => cell_centre(rng.random_range(0..count), count),
        // Continuous — or a malformed distribution, whose `from_unit` will
        // report the real problem in a moment.
        _ => rng.random::<f64>(),
    }
}

/// Maps a stratified unit coordinate `u` in `[0, 1]` onto `dist` so that the
/// support's points get equal shares of the unit interval.
///
/// This is [`unit_coordinate`]'s rule for a coordinate that is not drawn here,
/// such as a low-discrepancy point: an affine discrete support takes the
/// centre of the cell `floor(u * count)`, so its endpoints are not halved by
/// `from_unit`'s rounding, and every other support keeps `u`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "u is clamped to [0, 1] and the cell index to count - 1 before the conversion"
)]
pub(crate) fn cell_coordinate(dist: &Distribution, u: f64) -> f64 {
    if matches!(
        dist,
        Distribution::Float { log: true, .. } | Distribution::Int { log: true, .. }
    ) {
        return u;
    }
    match dist.cardinality() {
        Some(count) if count > 0 && u.is_finite() => {
            let cell = ((u.clamp(0.0, 1.0) * count as f64).floor() as u64).min(count - 1);
            cell_centre(cell, count)
        }
        _ => u,
    }
}

/// The centre of cell `index` of `count` equal cells: `(index + 0.5) / count`.
///
/// Mirrors the private helper of the transform layer, which is what
/// [`Distribution::to_unit`] maps a categorical to.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts beyond 2^53 lose resolution by design; the result is still a valid coordinate"
)]
fn cell_centre(index: u64, count: u64) -> f64 {
    (index as f64 + 0.5) / count as f64
}

/// The intersection of the parameter sets of the visible trials.
///
/// See [`Sampler::infer_relative_space`](crate::sampler::Sampler::infer_relative_space)
/// as implemented for [`Random`] for the semantics.
#[cfg(test)]
fn intersection_space(study: &StudyView) -> Result<SpaceSchema> {
    let mut visible = study.visible();
    let Some(first) = visible.next() else {
        return Ok(SpaceSchema::new());
    };

    let mut common: BTreeMap<&str, &Distribution> = first
        .distributions
        .iter()
        .map(|(name, dist)| (name.as_str(), dist))
        .collect();

    for trial in visible {
        if common.is_empty() {
            break;
        }
        common.retain(|name, dist| {
            trial
                .distributions
                .get(*name)
                .is_some_and(|other| dist.is_compatible_with(other))
        });
    }

    let mut schema = SpaceSchema::new();
    for (name, dist) in common {
        schema.declare(name, dist.clone())?;
    }
    Ok(schema)
}

impl super::Sampler for Random {
    /// The study's declared space when it has one; otherwise the intersection
    /// of the visible trials' parameter sets.
    ///
    /// # Define-by-run semantics
    ///
    /// This is Optuna's `IntersectionSearchSpace`, made explicit:
    ///
    /// - only [`visible`](StudyView::visible) trials count (`Complete` and
    ///   `Pruned`) — a crashed trial must not teach the sampler anything, not
    ///   even which parameters exist;
    /// - a name survives only if **every** visible trial recorded it **and**
    ///   every recording is
    ///   [compatible](Distribution::is_compatible_with) with the first one.
    ///   Numeric bounds may therefore drift between trials; a changed
    ///   categorical choice set, log flag or kind drops the parameter from the
    ///   joint space, and it is then sampled through
    ///   [`sample_independent`](crate::sampler::Sampler::sample_independent) instead;
    /// - the surviving distribution is the **first** visible trial's;
    /// - with no visible trials the result is the empty schema, which means
    ///   "sample everything independently".
    ///
    /// The result is ordered by name: an inferred space has no declaration
    /// order to preserve, and a name order is the only order that does not
    /// depend on which trial happened to complete first.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a
    /// recorded parameter name is empty, which no writer of this crate
    /// produces.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        study.space().map_or_else(
            || study.intersection_space(),
            |declared| Ok(declared.clone()),
        )
    }

    /// Draws every parameter of `space`, each independently of the others.
    ///
    /// The returned assignment binds exactly the names `space` declares.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a declared
    /// distribution is malformed.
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
                self.draw(trial.sampler_seed, spec.name(), spec.distribution())?,
            );
        }
        Ok(params)
    }

    /// Draws exactly one parameter.
    ///
    /// Returns bit-for-bit what [`sample_relative`](crate::sampler::Sampler::sample_relative)
    /// would have bound to `name`, because both call
    /// [`Random::draw`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `dist` is
    /// malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.draw(trial.sampler_seed, name, dist)
    }

    /// A no-op — and deliberately so.
    ///
    /// [`Sampler::reseed`](super::Sampler::reseed) exists for samplers that
    /// carry auxiliary randomness which two parallel workers must not draw in
    /// lockstep. `Random` has none: every value it produces is a pure function
    /// of `(trial.sampler_seed, name, distribution)`, and `sampler_seed` is
    /// derived by the framework from the study seed and the trial number.
    ///
    /// What this call therefore **does not** affect:
    ///
    /// - any value sampled for any trial, before or after the call;
    /// - the reproducibility of a study — which is the point. If reseeding
    ///   moved the draws, a worker calling it would silently break the determinism contract
    ///   and two workers would disagree about what trial `n` is.
    ///
    /// To change what a study samples, change the **study seed**
    /// ([`StudyConfig::with_seed`](crate::study::StudyConfig::with_seed)); it
    /// is configuration, not runtime state.
    fn reseed(&self, _seed: u64) {}
}

#[cfg(test)]
mod tests {
    use super::Random;
    use crate::error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::sampler::Sampler;
    use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
    use crate::study::Direction;
    use crate::trial::{FrozenTrial, TrialMeta, TrialState};
    use crate::view::StudyView;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    #[cfg(feature = "system")]
    use std::thread;

    const STUDY: StudyId = StudyId::new(1);

    /// One distribution of every kind, including the awkward ones: a stepped
    /// float whose span is not a whole multiple of the step, a degenerate
    /// range, a one-choice categorical, and extreme integer bounds.
    fn every_kind() -> Vec<(&'static str, Distribution)> {
        vec![
            ("cont", Distribution::try_new_with_float(-2.5, 6.0).unwrap()),
            (
                "log",
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
            ),
            (
                "step_exact",
                Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap(),
            ),
            (
                "step_ragged",
                Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap(),
            ),
            (
                "step_ragged2",
                Distribution::try_new_with_stepped_float(-3.25, 4.0, 0.7).unwrap(),
            ),
            (
                "step_tol",
                Distribution::try_new_with_stepped_float(0.0, 0.7, 0.1).unwrap(),
            ),
            // A grid finer than `f64` can index. Every value it draws must
            // still satisfy `contains` — this one used to fail 2000 of 2000
            // sampled values, which made every trial of such a study
            // unwritable through `MemStorage::write_params`.
            (
                "step_unindexable",
                Distribution::try_new_with_stepped_float(0.0, 1.0, 1e-320).unwrap(),
            ),
            (
                "degenerate",
                Distribution::try_new_with_float(2.5, 2.5).unwrap(),
            ),
            ("ints", Distribution::try_new_with_int(-7, 7).unwrap()),
            (
                "int_log",
                Distribution::try_new_with_log_int(1, 1024).unwrap(),
            ),
            (
                "int_step",
                Distribution::try_new_with_stepped_int(0, 10, 3).unwrap(),
            ),
            (
                "int_wide",
                Distribution::try_new_with_int(i64::MIN, i64::MAX).unwrap(),
            ),
            ("one_int", Distribution::try_new_with_int(4, 4).unwrap()),
            (
                "cat",
                Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap(),
            ),
            (
                "one_cat",
                Distribution::try_new_with_categorical_labels(["only"]).unwrap(),
            ),
            ("flag", Distribution::new_with_boolean()),
        ]
    }

    fn full_space() -> SpaceSchema {
        SpaceSchema::try_new(
            every_kind()
                .into_iter()
                .map(|(name, dist)| ParamSpec::try_new(name, dist).unwrap()),
        )
        .unwrap()
    }

    fn view(space: Option<SpaceSchema>) -> StudyView {
        StudyView::new(STUDY, vec![Direction::Minimize], space)
    }

    fn meta(study_seed: u64, number: u64) -> TrialMeta {
        TrialMeta::new_with_study_seed(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            study_seed,
        )
    }

    /// The map the headline determinism test compares: trial number to the
    /// assignment that trial gets.
    fn draw_map(seed: u64, numbers: &[u64], space: &SpaceSchema) -> BTreeMap<u64, Assignment> {
        let sampler = Random::new();
        let view = view(Some(space.clone()));
        numbers
            .iter()
            .map(|&n| {
                (
                    n,
                    sampler
                        .sample_relative(&view, &meta(seed, n), space)
                        .unwrap(),
                )
            })
            .collect()
    }

    // ------------------------------------------------------- support & shape

    /// Every value the sampler can ever return is in its declared support —
    /// swept over every kind and a large range of trials.
    #[test]
    fn every_sampled_value_is_in_support() {
        let space = full_space();
        let sampler = Random::new();
        let view = view(Some(space.clone()));

        for number in 0..512_u64 {
            let params = sampler
                .sample_relative(&view, &meta(9, number), &space)
                .unwrap();
            assert_eq!(params.len(), space.len(), "must bind exactly the space");
            for spec in &space {
                let value = params.get(spec.name()).expect("bound");
                assert!(
                    spec.distribution().contains(value),
                    "trial {number}: {} got {value:?}, outside {:?}",
                    spec.name(),
                    spec.distribution()
                );
            }
            space.validate_assignment(&params).unwrap();
        }
    }

    /// The relative and independent paths must never disagree: a parameter that
    /// moves between the joint space and the fallback keeps its value.
    #[test]
    fn relative_and_independent_agree() {
        let space = full_space();
        let sampler = Random::new();
        let view = view(Some(space.clone()));

        for number in 0..64_u64 {
            let trial = meta(3, number);
            let joint = sampler.sample_relative(&view, &trial, &space).unwrap();
            for spec in &space {
                let alone = sampler
                    .sample_independent(&view, &trial, spec.name(), spec.distribution())
                    .unwrap();
                assert_eq!(
                    Some(&alone),
                    joint.get(spec.name()),
                    "{} disagreed on trial {number}",
                    spec.name()
                );
            }
        }
    }

    /// The design point of the per-name keying: editing the space must not
    /// disturb the parameters that survived the edit.
    #[test]
    fn values_survive_adding_removing_and_reordering_parameters() {
        let sampler = Random::new();
        let trial = meta(11, 5);

        let base = SpaceSchema::try_new([
            ParamSpec::try_new(
                "lr",
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new(
                "batch",
                Distribution::try_new_with_log_int(16, 512).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
        ])
        .unwrap();

        // The same three parameters, reordered, with a fourth added and with
        // one of the originals removed.
        let edited = SpaceSchema::try_new([
            ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
            ParamSpec::try_new(
                "gamma",
                Distribution::try_new_with_float(0.9, 0.999).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new(
                "lr",
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
            )
            .unwrap(),
        ])
        .unwrap();

        let before = sampler.sample_relative(&view(None), &trial, &base).unwrap();
        let after = sampler
            .sample_relative(&view(None), &trial, &edited)
            .unwrap();

        for name in ["lr", "amp"] {
            assert_eq!(
                before.get(name),
                after.get(name),
                "{name} changed when the space was edited"
            );
        }
        assert!(after.get("batch").is_none());
        assert!(after.get("gamma").is_some());
    }

    /// A sanity check on the uniformity claim: over many trials every grid
    /// point of a finite support is hit, and the endpoints are not starved.
    #[test]
    fn finite_supports_are_covered_without_endpoint_starvation() {
        let sampler = Random::new();
        let dist = Distribution::try_new_with_int(0, 4).unwrap();
        let mut counts = [0_u32; 5];
        for number in 0..5_000_u64 {
            let value = sampler
                .draw(meta(1, number).sampler_seed, "x", &dist)
                .unwrap();
            let index = usize::try_from(value.as_i64().unwrap()).unwrap();
            counts[index] += 1;
        }
        // Expectation is 1000 each; a raw-coordinate draw would give the two
        // endpoints ~500. The bound is loose enough never to flake (the RNG is
        // fully deterministic, so this is a fixed computation anyway).
        for (index, count) in counts.iter().enumerate() {
            assert!(
                (700..1_300).contains(count),
                "value {index} drawn {count} times, expected ~1000"
            );
        }
    }

    /// The distinct values `dist` produces over `trials` trial numbers, in
    /// ascending order, asserting on the way that every draw is in support.
    ///
    /// (`ParamValue` is deliberately not `Ord` — `F64` follows IEEE
    /// `PartialEq` — so the deduplication goes through
    /// [`ParamValue::total_cmp`].)
    fn swept_values(dist: &Distribution, trials: u64) -> Vec<ParamValue> {
        let sampler = Random::new();
        let mut values: Vec<ParamValue> = (0..trials)
            .map(|number| {
                let value = sampler
                    .draw(meta(1, number).sampler_seed, "x", dist)
                    .expect("a well-formed distribution samples");
                assert!(
                    dist.contains(&value),
                    "{dist:?}: trial {number} produced {value:?}, outside the support"
                );
                value
            })
            .collect();
        values.sort_by(ParamValue::total_cmp);
        values.dedup_by(|a, b| a.total_cmp(b).is_eq());
        values
    }

    /// A **logarithmic** integer must be able to reach both of its declared
    /// bounds, and to produce (essentially) every integer in between.
    ///
    /// Regression test. `unit_coordinate` used to draw a uniform grid *cell
    /// index* for every distribution reporting a `cardinality`, and to invert
    /// it as a cell centre `(k + 0.5) / n`. That inversion is only valid where
    /// `from_unit` is affine in the coordinate; a log-scaled `Int` counts its
    /// cells linearly but maps the coordinate exponentially, so the centres
    /// landed between value cells. Measured against this exact sampler before
    /// the fix: `int_log(1, 3)` never produced `3` (P(1) = 0.331,
    /// P(2) = 0.669), `int_log(2, 8)` never produced `8`, and
    /// `int_log(16, 512)` produced 310 of its 497 integers and topped out at
    /// `510`.
    #[test]
    fn a_logarithmic_int_reaches_every_value_including_high() {
        // 20 000 trials, because the top of a log-uniform range is genuinely
        // rare: `512` in `int_log(16, 512)` has probability ≈ 1/(512·ln 32) ≈
        // 5.6e-4, so a few thousand draws would leave it unobserved for
        // *sampling* reasons and the test would stop distinguishing "rare"
        // from "unreachable".
        const TRIALS: u64 = 20_000;

        for (low, high) in [(1_i64, 3), (2, 8), (16, 512)] {
            let dist = Distribution::try_new_with_log_int(low, high).expect("valid log int");
            // `swept_values` also asserts `contains` on every single draw.
            let seen = swept_values(&dist, TRIALS);
            let ints: Vec<i64> = seen.iter().filter_map(ParamValue::as_i64).collect();

            assert!(
                ints.contains(&low),
                "int_log({low}, {high}): `low` is unreachable"
            );
            assert!(
                ints.contains(&high),
                "int_log({low}, {high}): `high` is unreachable — the whole point of this test \
                 (observed max {:?})",
                ints.last()
            );

            // Coverage. The observed value is 100% for all three cases (the
            // RNG is pinned, so this is a constant, not a probabilistic
            // claim); the assertion is stated at 95% so that it pins
            // *coverage of the support* rather than one RNG's exact tail, and
            // reachability of the two bounds is asserted exactly above.
            let support = usize::try_from(high - low + 1).expect("small support");
            assert!(
                ints.len() * 100 >= support * 95,
                "int_log({low}, {high}): only {} of {support} integers were ever produced",
                ints.len()
            );
        }
    }

    /// The other branch of the same decision: the *linear* finite supports
    /// draw a cell index, and must likewise reach every value.
    #[test]
    fn linear_finite_supports_reach_every_value() {
        let ints = Distribution::try_new_with_int(-3, 4).unwrap();
        assert_eq!(
            swept_values(&ints, 2_000).len(),
            8,
            "a linear int must produce all eight of its values"
        );
        assert!(swept_values(&ints, 2_000).contains(&ParamValue::I64(-3)));
        assert!(swept_values(&ints, 2_000).contains(&ParamValue::I64(4)));

        let stepped = Distribution::try_new_with_stepped_int(0, 9, 3).unwrap();
        assert_eq!(swept_values(&stepped, 2_000).len(), 4);
        assert!(swept_values(&stepped, 2_000).contains(&ParamValue::I64(9)));

        let cat =
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap();
        assert_eq!(
            swept_values(&cat, 2_000),
            vec![ParamValue::Cat(0), ParamValue::Cat(1), ParamValue::Cat(2)],
            "every choice, including the last, must be reachable"
        );

        let flag = Distribution::new_with_boolean();
        assert_eq!(
            swept_values(&flag, 2_000),
            vec![ParamValue::Bool(false), ParamValue::Bool(true)]
        );
    }

    #[test]
    fn a_malformed_distribution_is_reported_not_sampled() {
        let bad = Distribution::Float {
            low: 1.0,
            high: 0.0,
            log: false,
            step: None,
        };
        assert!(matches!(
            Random::new().draw(0, "x", &bad),
            Err(error::Error::InvalidSpace(_))
        ));
    }

    // ------------------------------------------------ THE HEADLINE DETERMINISM

    /// The determinism contract guarantees that the parameters of trial
    /// number `n` are a pure function of `(study seed, n, space)`.
    ///
    /// Proven by building the same map twice while varying everything that is
    /// *not* an input: the order the trials are drawn in, and (behind the
    /// `system` feature) the thread that draws them.
    #[test]
    fn trial_parameters_are_a_pure_function_of_seed_number_and_space() {
        let space = full_space();
        let ascending: Vec<u64> = (0..64).collect();
        let shuffled: Vec<u64> = {
            // A fixed, arbitrary permutation — no RNG, so the test itself is a
            // constant.
            let mut order: Vec<u64> = (0..64).collect();
            order.rotate_left(23);
            order.reverse();
            order.swap(0, 31);
            order
        };
        assert_ne!(ascending, shuffled, "the orders must actually differ");

        let first = draw_map(1234, &ascending, &space);
        let second = draw_map(1234, &shuffled, &space);
        assert_eq!(first, second, "draw order changed the assignments");
        assert_eq!(first.len(), 64);

        // A different study seed must move the whole map.
        let other = draw_map(1235, &ascending, &space);
        assert_ne!(first, other, "the study seed must matter");
        assert_eq!(other.len(), 64);
    }

    /// The same property under real parallelism, which is what the
    /// quickstart relies on.
    #[cfg(feature = "system")]
    #[test]
    fn parallel_workers_reach_the_same_assignments() {
        let space = full_space();
        let expected = draw_map(77, &(0..64).collect::<Vec<_>>(), &space);

        let sampler = Random::new();
        let view = view(Some(space.clone()));
        let collected: BTreeMap<u64, Assignment> = thread::scope(|scope| {
            #[expect(
                clippy::needless_collect,
                reason = "the collect starts every worker thread before the first join; iterating lazily would run them one at a time"
            )]
            let handles: Vec<_> = (0..8_u64)
                .map(|worker| {
                    let space = &space;
                    let view = &view;
                    let sampler = &sampler;
                    scope.spawn(move || {
                        // Each worker takes a strided, interleaved subset, so
                        // no worker sees a contiguous run of trial numbers.
                        (0..64_u64)
                            .filter(|n| n % 8 == worker)
                            .map(|n| {
                                (
                                    n,
                                    sampler.sample_relative(view, &meta(77, n), space).unwrap(),
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().unwrap())
                .collect()
        });

        assert_eq!(collected, expected, "threading changed the assignments");
    }

    // ------------------------------------------------------ relative space

    #[test]
    fn a_declared_space_is_returned_verbatim() {
        let space = full_space();
        let inferred = Random::new()
            .infer_relative_space(&view(Some(space.clone())))
            .unwrap();
        assert_eq!(inferred, space);
        assert_eq!(
            inferred.names().collect::<Vec<_>>(),
            space.names().collect::<Vec<_>>(),
            "declaration order is preserved"
        );
    }

    fn trial_with(number: u64, state: TrialState, params: &[(&str, Distribution)]) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = state;
        for (name, dist) in params {
            trial.distributions.insert((*name).to_owned(), dist.clone());
            trial.params.insert(*name, dist.from_unit(0.5).unwrap());
        }
        trial
    }

    #[test]
    fn cached_intersection_matches_full_scan_with_out_of_order_visibility() {
        let mut study = view(None);
        // Reverse, shuffled, then repeated updates exercise all rotations,
        // lower-numbered completions, bound drift, missing names and visibility
        // removal. StudyView's manual upsert also permits replacing terminals.
        for round in 0..4_u64 {
            for index in 0..127_u64 {
                let number = match round {
                    0 => 126 - index,
                    _ => (index * 53) % 127,
                };
                let state = match (number + round) % 5 {
                    0 => TrialState::Running,
                    1 => TrialState::Failed,
                    2 => TrialState::Paused,
                    3 => TrialState::Pruned,
                    _ => TrialState::Complete,
                };
                let mut params = vec![("z", Distribution::try_new_with_int(0, 10).unwrap())];
                if (number + round) % 3 != 0 {
                    params.push((
                        "a",
                        Distribution::try_new_with_float(
                            0.0,
                            f64::from(u32::try_from(number + 1).unwrap()),
                        )
                        .unwrap(),
                    ));
                }
                params.push((
                    "kind",
                    if (number + round) % 7 == 0 {
                        Distribution::new_with_boolean()
                    } else {
                        Distribution::try_new_with_int(0, 10).unwrap()
                    },
                ));
                study.upsert(trial_with(number, state, &params));
                assert_eq!(
                    Random.infer_relative_space(&study).unwrap(),
                    super::intersection_space(&study).unwrap(),
                    "round {round}, trial {number}"
                );
            }
        }
        // The result must use the earliest visible trial's bounds even when
        // that trial becomes visible last.
        let mut study = view(None);
        let later = Distribution::try_new_with_float(0.0, 20.0).unwrap();
        let earlier = Distribution::try_new_with_float(-5.0, 5.0).unwrap();
        study.upsert(trial_with(9, TrialState::Complete, &[("x", later)]));
        study.upsert(trial_with(
            0,
            TrialState::Running,
            &[("x", earlier.clone())],
        ));
        study.upsert(trial_with(0, TrialState::Pruned, &[("x", earlier.clone())]));
        assert_eq!(
            Random
                .infer_relative_space(&study)
                .unwrap()
                .distribution("x"),
            Some(&earlier)
        );
        assert_eq!(
            Random.infer_relative_space(&study).unwrap(),
            super::intersection_space(&study).unwrap()
        );
        let mut empty = trial_with(2, TrialState::Complete, &[]);
        empty
            .distributions
            .insert(String::new(), Distribution::new_with_boolean());
        study.upsert(empty);
        assert!(Random.infer_relative_space(&study).unwrap().is_empty());
        // Validation is deferred until a name survives, like the full scan.
        let mut invalid = view(None);
        let mut record = trial_with(0, TrialState::Complete, &[]);
        record
            .distributions
            .insert(String::new(), Distribution::new_with_boolean());
        invalid.upsert(record);
        let _ = Random.infer_relative_space(&invalid).unwrap_err();
        invalid.upsert(trial_with(1, TrialState::Complete, &[]));
        assert!(Random.infer_relative_space(&invalid).unwrap().is_empty());
    }

    #[test]
    fn an_inferred_space_is_the_intersection_of_the_visible_trials() {
        let float = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        let ints = Distribution::try_new_with_int(0, 10).unwrap();

        let mut study = view(None);
        assert!(
            Random::new()
                .infer_relative_space(&study)
                .unwrap()
                .is_empty(),
            "no history means no joint space"
        );

        study.upsert(trial_with(
            0,
            TrialState::Complete,
            &[
                ("a", float.clone()),
                ("b", ints.clone()),
                ("c", float.clone()),
            ],
        ));
        study.upsert(trial_with(
            1,
            TrialState::Pruned,
            &[("a", float.clone()), ("b", ints)],
        ));

        let inferred = Random::new().infer_relative_space(&study).unwrap();
        assert_eq!(
            inferred.names().collect::<Vec<_>>(),
            ["a", "b"],
            "`c` is missing from trial 1, and inferred spaces are name-ordered"
        );
        assert_eq!(inferred.distribution("a"), Some(&float));

        // A failed trial must not shrink the space — it is invisible.
        study.upsert(trial_with(2, TrialState::Failed, &[("a", float.clone())]));
        // Nor must a running one, which has not decided anything yet.
        study.upsert(trial_with(3, TrialState::Running, &[]));
        assert_eq!(
            Random::new()
                .infer_relative_space(&study)
                .unwrap()
                .names()
                .collect::<Vec<_>>(),
            ["a", "b"]
        );

        // A parameter recorded with an incompatible distribution drops out;
        // one whose bounds merely drifted survives.
        study.upsert(trial_with(
            4,
            TrialState::Complete,
            &[
                ("a", Distribution::try_new_with_float(-5.0, 5.0).unwrap()),
                ("b", Distribution::try_new_with_log_int(1, 10).unwrap()),
            ],
        ));
        let inferred = Random::new().infer_relative_space(&study).unwrap();
        assert_eq!(
            inferred.names().collect::<Vec<_>>(),
            ["a"],
            "`b` changed its log flag"
        );
        assert_eq!(
            inferred.distribution("a"),
            Some(&float),
            "the first visible trial's distribution wins"
        );
    }

    /// Inference must not depend on the order trials were folded into the
    /// view: the view iterates by trial number, and so must the result.
    #[test]
    fn inference_is_independent_of_insertion_order() {
        let float = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        let params: Vec<(&str, Distribution)> =
            vec![("z", float.clone()), ("a", float.clone()), ("m", float)];

        let mut forward = view(None);
        for number in 0..4 {
            forward.upsert(trial_with(number, TrialState::Complete, &params));
        }
        let mut backward = view(None);
        for number in (0..4).rev() {
            backward.upsert(trial_with(number, TrialState::Complete, &params));
        }

        let a = Random::new().infer_relative_space(&forward).unwrap();
        let b = Random::new().infer_relative_space(&backward).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.names().collect::<Vec<_>>(), ["a", "m", "z"]);
    }

    // ------------------------------------------------------------- reseeding

    /// `reseed` is documented as inert for a stateless sampler; prove it is.
    #[test]
    fn reseed_does_not_move_a_single_value() {
        let space = full_space();
        let sampler = Random::new();
        let view = view(Some(space.clone()));
        let trial = meta(5, 2);

        let before = sampler.sample_relative(&view, &trial, &space).unwrap();
        sampler.reseed(0);
        sampler.reseed(u64::MAX);
        sampler.reseed(12345);
        let after = sampler.sample_relative(&view, &trial, &space).unwrap();
        assert_eq!(before, after);
        assert!(sampler.state().unwrap().is_none(), "and it stays stateless");
    }

    #[test]
    fn the_sampler_is_usable_behind_a_trait_object() {
        let sampler: Arc<dyn Sampler> = Arc::new(Random::new());
        let dist = Distribution::new_with_boolean();
        let value = sampler
            .sample_independent(&view(None), &meta(0, 0), "flag", &dist)
            .unwrap();
        assert!(matches!(value, ParamValue::Bool(_)));
    }
}
