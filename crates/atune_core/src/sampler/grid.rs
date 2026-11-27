//! Exhaustive enumeration of a finite search space.

use crate::error::{Error, Result};
use crate::sampler::random::Random;
use crate::space::{Assignment, Distribution, MAX_GRID_POINTS, ParamValue, SpaceSchema};
use crate::trial::TrialMeta;
use crate::view::StudyView;

/// One parameter's axis of the grid.
#[derive(Debug, Clone)]
struct Axis {
    /// The parameter's name.
    name: String,
    /// Every value of the parameter, ascending. Never empty, and never longer
    /// than [`MAX_GRID_POINTS`].
    values: Vec<ParamValue>,
}

impl Axis {
    /// The axis length as a radix.
    fn radix(&self) -> u64 {
        // `values` comes from `Distribution::grid_values`, whose length is
        // bounded by `MAX_GRID_POINTS` (2^20), so this conversion is exact on
        // every target `atune` supports. Saturating keeps it total anyway.
        u64::try_from(self.values.len()).unwrap_or(u64::MAX)
    }
}

/// Walks every point of a finite space, once each, in a fixed order.
///
/// The sampler for "try all of these": a small, exhaustively enumerable space
/// where a random search would waste evaluations re-drawing points it has
/// already seen. It is **stateless** — no visited set, no cursor, nothing
/// persisted — because the grid point is computed *from the trial number*.
///
/// # Which point a trial gets
///
/// Trial number `n` gets grid point `n`, decomposed in **mixed radix over the
/// parameters in schema declaration order**, with the **last-declared
/// parameter varying fastest** (the usual positional-numeral convention, where
/// the first parameter is the most significant digit):
///
/// ```text
/// index(p_i) = (n / (card(p_{i+1}) * … * card(p_{m-1}))) % card(p_i)
/// ```
///
/// So a space `[a: 3 values, b: 2 values]` is walked
/// `(a0,b0), (a0,b1), (a1,b0), (a1,b1), (a2,b0), (a2,b1)`.
///
/// Nothing about this depends on stored state, wall clock, worker count or the
/// order trials complete in, so the grid is covered exactly once even when 16
/// workers run concurrently — and a resumed study picks up precisely where the
/// trial numbering left off.
///
/// # Exhaustion is the stop condition
///
/// Once `n` reaches the number of grid points, every sampling call returns
/// [`Error::SpaceExhausted`]. **The study loop treats that as a normal stop,
/// not as a failure** — it is how a grid search ends. A loop that maps it onto
/// a failed trial is wrong.
///
/// # Construction is fallible
///
/// [`Grid::try_new`] refuses, rather than allocating, when the space cannot be
/// enumerated:
///
/// | Space | Result |
/// |---|---|
/// | contains a continuous parameter (`cardinality() == None`) | [`Error::InvalidSpace`] |
/// | product of cardinalities exceeds [`MAX_GRID_POINTS`] | [`Error::InvalidSpace`] |
/// | empty schema | the single empty point |
///
/// The ceiling is [`MAX_GRID_POINTS`] — the same `2^20` that bounds
/// [`Distribution::grid_values`], reused rather than reinvented, so "a
/// distribution can be enumerated" and "a space can be enumerated" mean the
/// same thing at the same size.
///
/// ```
/// use atune_core::sampler::Grid;
/// use atune_core::space::{Distribution, ParamSpec, ParamValue, SpaceSchema};
///
/// let space = SpaceSchema::try_new([
///     ParamSpec::try_new("opt", Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap()).unwrap(),
///     ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
/// ])
/// .unwrap();
///
/// let grid = Grid::try_new(space).unwrap();
/// assert_eq!(grid.points(), 4);
///
/// // `amp` is declared last, so it varies fastest.
/// let first = grid.point_at(0).unwrap();
/// assert_eq!(first.get("opt"), Some(&ParamValue::Cat(0)));
/// assert_eq!(first.get("amp"), Some(&ParamValue::Bool(false)));
/// let second = grid.point_at(1).unwrap();
/// assert_eq!(second.get("opt"), Some(&ParamValue::Cat(0)));
/// assert_eq!(second.get("amp"), Some(&ParamValue::Bool(true)));
///
/// // And the fifth trial has nothing left to evaluate.
/// grid.point_at(4).expect_err("the fifth point is out of range");
/// ```
#[derive(Debug, Clone)]
pub struct Grid {
    /// The enumerated space, in declaration order.
    space: SpaceSchema,
    /// One axis per declared parameter, parallel to `space`.
    axes: Vec<Axis>,
    /// The product of the axis lengths; at most [`MAX_GRID_POINTS`].
    points: u64,
    /// The per-name uniform draw used for parameters the grid does not cover.
    fallback: Random,
}

impl Grid {
    /// Builds the grid of `space`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if any parameter is continuous (a float without
    /// a step), if any single parameter's grid exceeds [`MAX_GRID_POINTS`], or
    /// if the product of the cardinalities does. Nothing is allocated before
    /// those checks pass, so an accidentally unbounded space costs an error and
    /// not the process.
    pub fn try_new(space: SpaceSchema) -> Result<Self> {
        // Refuse *before* allocating: `cardinality` is arithmetic on counts.
        let points = space.cardinality().ok_or_else(|| {
            let offender = space
                .iter()
                .find(|spec| spec.distribution().cardinality().is_none())
                .map_or_else(|| "<unknown>".to_owned(), |spec| spec.name().to_owned());
            Error::InvalidSpace(format!(
                "a grid needs a finite space, but `{offender}` is continuous; \
                 give it a step or use a different sampler"
            ))
        })?;
        if points > MAX_GRID_POINTS {
            return Err(Error::InvalidSpace(format!(
                "a grid of {points} points exceeds the ceiling of {MAX_GRID_POINTS}"
            )));
        }

        let mut axes = Vec::with_capacity(space.len());
        for spec in &space {
            let values = spec.distribution().grid_values().ok_or_else(|| {
                Error::InvalidSpace(format!(
                    "`{}` cannot be enumerated (more than {MAX_GRID_POINTS} values)",
                    spec.name()
                ))
            })?;
            if values.is_empty() {
                return Err(Error::InvalidSpace(format!(
                    "`{}` has an empty support",
                    spec.name()
                )));
            }
            axes.push(Axis {
                name: spec.name().to_owned(),
                values,
            });
        }

        Ok(Self {
            space,
            axes,
            points,
            fallback: Random::new(),
        })
    }

    /// The space this grid enumerates.
    #[must_use]
    pub const fn space(&self) -> &SpaceSchema {
        &self.space
    }

    /// The number of grid points — the number of trials the grid can serve.
    ///
    /// An empty schema has exactly one point (the empty assignment), matching
    /// [`SpaceSchema::cardinality`].
    #[must_use]
    pub const fn points(&self) -> u64 {
        self.points
    }

    /// The assignment at grid point `index`.
    ///
    /// See the type documentation for the mixed-radix decomposition. This is a
    /// pure function: the same `index` always yields the same assignment.
    ///
    /// # Errors
    ///
    /// [`Error::SpaceExhausted`] if `index` is at or beyond
    /// [`points`](Grid::points).
    pub fn point_at(&self, index: u64) -> Result<Assignment> {
        if index >= self.points {
            return Err(Error::SpaceExhausted);
        }
        let mut params = Assignment::new();
        let mut rest = index;
        // Last-declared parameter first: it is the least significant digit.
        for axis in self.axes.iter().rev() {
            let radix = axis.radix();
            if radix == 0 {
                // Unreachable: `new` rejects empty axes. Reported rather than
                // divided by, so the library path cannot panic.
                return Err(Error::Sampler(format!(
                    "grid axis `{}` is empty",
                    axis.name
                )));
            }
            let digit = usize::try_from(rest % radix).map_err(|_| {
                Error::Sampler(format!("grid index for `{}` does not fit", axis.name))
            })?;
            rest /= radix;
            let value = *axis.values.get(digit).ok_or_else(|| {
                Error::Sampler(format!(
                    "grid axis `{}` is shorter than its radix",
                    axis.name
                ))
            })?;
            params.insert(axis.name.clone(), value);
        }
        Ok(params)
    }

    /// The grid value of `name` at grid point `index`, if the grid covers
    /// `name` **and** `dist` accepts that value.
    ///
    /// The second condition is what keeps the seam contract ("each value must
    /// lie in its declared support") true when a caller asks for a parameter
    /// with bounds that have drifted away from the ones the grid was built
    /// from. `None` routes the parameter to the uniform fallback.
    fn grid_value(&self, index: u64, name: &str, dist: &Distribution) -> Option<ParamValue> {
        let mut rest = index;
        for axis in self.axes.iter().rev() {
            let radix = axis.radix();
            if radix == 0 {
                return None;
            }
            let digit = rest % radix;
            rest /= radix;
            if axis.name != name {
                continue;
            }
            let value = *axis.values.get(usize::try_from(digit).ok()?)?;
            return admit(value, dist);
        }
        None
    }
}

/// `value` if `dist` accepts it, else `None` (route to the uniform fallback).
///
/// The one acceptance rule shared by [`Grid::grid_value`] and the decoded
/// point lookup in `sample_relative`, so both keep the seam contract ("each
/// value must lie in its declared support") identically.
fn admit(value: ParamValue, dist: &Distribution) -> Option<ParamValue> {
    dist.contains(&value).then_some(value)
}

impl super::Sampler for Grid {
    /// `true`: the grid is an enumeration of the space snapshotted in
    /// [`Grid::try_new`], so a bound that grows mid-study would change the
    /// grid's cardinality underneath the trial-number-to-point mapping.
    fn snapshots_space(&self) -> bool {
        true
    }

    /// The space the grid was constructed with.
    ///
    /// Deliberately **not** the study's declared space: a `Grid` enumerates
    /// what it was built to enumerate, and silently switching to a space with
    /// different cardinalities would break the trial-number-to-grid-point
    /// mapping mid-study. The two are normally the same schema; when they are
    /// not, parameters the grid does not cover still get values, through the
    /// uniform fallback documented on
    /// [`sample_independent`](crate::sampler::Sampler::sample_independent).
    ///
    /// # Errors
    ///
    /// Never; the signature is fallible because inference in general is.
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(self.space.clone())
    }

    /// The grid point of this trial's number.
    ///
    /// Binds exactly the parameters of `space`: those the grid covers take
    /// their grid value, and any others fall back to the uniform per-name draw
    /// (see [`sample_independent`](crate::sampler::Sampler::sample_independent)).
    ///
    /// # Errors
    ///
    /// [`Error::SpaceExhausted`] once the trial number reaches
    /// [`points`](Grid::points) — the grid search is over, and the study loop
    /// stops rather than returning the error to the caller.
    ///
    /// The ask that discovers this has **already** created its trial record
    /// durably, because creation and the lifecycle reservation are one atomic
    /// step, so the record cannot be withdrawn: it is finished `Failed` with this
    /// error as its reason. That trailing record is expected, not a fault — it
    /// carries no parameters, is invisible to samplers and to pending repulsion,
    /// and is asserted by `space_exhaustion_is_a_normal_stop`. It does count
    /// against `max_trials`, and a caller listing every trial will see it.
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a
    /// distribution outside the grid is malformed.
    fn sample_relative(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let index = trial.number.get();
        if index >= self.points {
            return Err(Error::SpaceExhausted);
        }
        // Decode the mixed-radix point once; every covered parameter is then a
        // lookup rather than a fresh decomposition of `index`.
        let point = self.point_at(index)?;
        let mut params = Assignment::new();
        for spec in space {
            let dist = spec.distribution();
            let value = match point.get(spec.name()).and_then(|value| admit(*value, dist)) {
                Some(value) => value,
                None => self.fallback.draw(trial.sampler_seed, spec.name(), dist)?,
            };
            params.insert(spec.name(), value);
        }
        Ok(params)
    }

    /// One parameter of this trial's grid point.
    ///
    /// # Parameters outside the grid
    ///
    /// A define-by-run objective may suggest a parameter the grid was never
    /// built for, and a caller may ask for a covered parameter with a
    /// distribution whose support no longer holds the grid value. Both cases
    /// fall back to **the uniform draw [`Random`] would have made** —
    /// `from_unit` of a coordinate drawn from
    /// `ChaCha8Rng::seed_from_u64(seed_for_name(trial.sampler_seed, name))`.
    ///
    /// That keeps three things true: the value is in the caller's declared
    /// support; it is a pure function of `(study seed, trial number, name)`,
    /// so it is as reproducible as the grid itself; and the grid's own
    /// enumeration is untouched, because an off-grid parameter never consumes
    /// a grid coordinate.
    ///
    /// # Errors
    ///
    /// [`Error::SpaceExhausted`] once the trial number reaches
    /// [`points`](Grid::points);
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `dist` is
    /// malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        let index = trial.number.get();
        if index >= self.points {
            return Err(Error::SpaceExhausted);
        }
        self.grid_value(index, name, dist)
            .map_or_else(|| self.fallback.draw(trial.sampler_seed, name, dist), Ok)
    }

    /// A no-op: the grid is a pure function of the trial number.
    ///
    /// Reseeding cannot move a grid point without breaking the
    /// visit-every-point-once guarantee, so it does not. It does not move the
    /// uniform fallback either — that is keyed on the trial's `sampler_seed`,
    /// exactly as [`Random::reseed`](Random) is. See
    /// [`Random`]'s `reseed` documentation for the full argument.
    fn reseed(&self, _seed: u64) {}
}

#[cfg(test)]
mod tests {
    use super::Grid;
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::sampler::{Random, Sampler};
    use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
    use crate::study::Direction;
    use crate::trial::TrialMeta;
    use crate::view::StudyView;
    use std::collections::BTreeSet;
    use std::sync::Arc;

    const STUDY: StudyId = StudyId::new(1);

    /// `a` (3 values) × `b` (2) × `c` (3) = 18 points.
    fn small_space() -> SpaceSchema {
        SpaceSchema::try_new([
            ParamSpec::try_new("a", Distribution::try_new_with_int(0, 2).unwrap()).unwrap(),
            ParamSpec::try_new("b", Distribution::new_with_boolean()).unwrap(),
            ParamSpec::try_new(
                "c",
                Distribution::try_new_with_categorical_labels(["x", "y", "z"]).unwrap(),
            )
            .unwrap(),
        ])
        .unwrap()
    }

    fn view(space: Option<SpaceSchema>) -> StudyView {
        StudyView::new(STUDY, vec![Direction::Minimize], space)
    }

    fn meta(number: u64) -> TrialMeta {
        TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), 42)
    }

    fn expected(a: i64, b: bool, c: u32) -> Assignment {
        [
            ("a", ParamValue::I64(a)),
            ("b", ParamValue::Bool(b)),
            ("c", ParamValue::Cat(c)),
        ]
        .into_iter()
        .collect()
    }

    // ---------------------------------------------------------- construction

    #[test]
    fn a_continuous_parameter_is_refused() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("ok", Distribution::new_with_boolean()).unwrap(),
            ParamSpec::try_new("lr", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let err = Grid::try_new(space).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidSpace(msg) if msg.contains("lr")),
            "got {err:?}"
        );
    }

    #[test]
    fn an_oversized_product_is_refused_without_allocating() {
        // 2^21 points from 21 booleans: each axis is tiny, the product is not.
        let space = SpaceSchema::try_new((0..21).map(|i| {
            ParamSpec::try_new(format!("b{i}"), Distribution::new_with_boolean()).unwrap()
        }))
        .unwrap();
        assert_eq!(space.cardinality(), Some(1 << 21));
        let err = Grid::try_new(space).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidSpace(msg) if msg.contains("exceeds the ceiling")),
            "got {err:?}"
        );

        // And a single unbounded axis is refused too.
        let wide = SpaceSchema::try_new([ParamSpec::try_new(
            "n",
            Distribution::try_new_with_int(0, i64::MAX).unwrap(),
        )
        .unwrap()])
        .unwrap();
        assert!(matches!(Grid::try_new(wide), Err(Error::InvalidSpace(_))));
    }

    #[test]
    fn an_empty_schema_has_exactly_one_point() {
        let grid = Grid::try_new(SpaceSchema::new()).unwrap();
        assert_eq!(grid.points(), 1);
        assert!(grid.point_at(0).unwrap().is_empty());
        assert!(matches!(grid.point_at(1), Err(Error::SpaceExhausted)));
    }

    // ------------------------------------------------------------ enumeration

    /// The defining property: every grid point is visited exactly once, and
    /// nothing else is ever produced.
    #[test]
    fn the_grid_is_covered_exactly_once() {
        let space = small_space();
        let grid = Grid::try_new(space.clone()).unwrap();
        assert_eq!(grid.points(), 18);

        let mut seen = BTreeSet::new();
        for index in 0..grid.points() {
            let params = grid.point_at(index).unwrap();
            assert_eq!(params.len(), 3);
            space.validate_assignment(&params).unwrap();
            for spec in &space {
                let value = params.get(spec.name()).unwrap();
                assert!(
                    spec.distribution().contains(value),
                    "{} got {value:?}",
                    spec.name()
                );
            }
            let key = format!("{:?}", params.iter().collect::<Vec<_>>());
            assert!(
                seen.insert(key),
                "grid point {index} repeated an assignment"
            );
        }
        assert_eq!(seen.len(), 18, "the whole cartesian product, once each");
    }

    /// EXPECTED VALUE — the mixed-radix mapping is part of the reproducibility
    /// contract: trial `n` must keep getting grid point `n`.
    #[test]
    fn the_mixed_radix_mapping_is_pinned() {
        let grid = Grid::try_new(small_space()).unwrap();
        // radices: a = 3 (most significant), b = 2, c = 3 (fastest).
        assert_eq!(grid.point_at(0).unwrap(), expected(0, false, 0));
        assert_eq!(grid.point_at(1).unwrap(), expected(0, false, 1));
        assert_eq!(grid.point_at(2).unwrap(), expected(0, false, 2));
        assert_eq!(grid.point_at(3).unwrap(), expected(0, true, 0));
        assert_eq!(grid.point_at(5).unwrap(), expected(0, true, 2));
        assert_eq!(grid.point_at(6).unwrap(), expected(1, false, 0));
        assert_eq!(grid.point_at(17).unwrap(), expected(2, true, 2));
    }

    #[test]
    fn exhaustion_starts_exactly_at_the_last_point() {
        let space = small_space();
        let grid = Grid::try_new(space.clone()).unwrap();
        let view = view(Some(space.clone()));

        grid.point_at(17).unwrap();
        assert!(matches!(grid.point_at(18), Err(Error::SpaceExhausted)));
        assert!(matches!(
            grid.point_at(u64::MAX),
            Err(Error::SpaceExhausted)
        ));

        grid.sample_relative(&view, &meta(17), &space)
            .expect("the last trial still gets a point");
        assert!(matches!(
            grid.sample_relative(&view, &meta(18), &space),
            Err(Error::SpaceExhausted)
        ));
        assert!(matches!(
            grid.sample_independent(
                &view,
                &meta(18),
                "a",
                &Distribution::try_new_with_int(0, 2).unwrap()
            ),
            Err(Error::SpaceExhausted)
        ));
    }

    // --------------------------------------------------------- sampler seam

    #[test]
    fn sampling_reproduces_the_grid_point() {
        let space = small_space();
        let grid = Grid::try_new(space.clone()).unwrap();
        let view = view(Some(space.clone()));

        for number in 0..grid.points() {
            let sampled = grid.sample_relative(&view, &meta(number), &space).unwrap();
            assert_eq!(sampled, grid.point_at(number).unwrap());
            // The independent path agrees, parameter by parameter.
            for spec in &space {
                let alone = grid
                    .sample_independent(&view, &meta(number), spec.name(), spec.distribution())
                    .unwrap();
                assert_eq!(Some(&alone), sampled.get(spec.name()));
            }
        }
    }

    #[test]
    fn the_inferred_space_is_the_configured_one() {
        let space = small_space();
        let grid = Grid::try_new(space.clone()).unwrap();
        // Even when the study declares something else entirely.
        let other =
            SpaceSchema::try_new([
                ParamSpec::try_new("z", Distribution::new_with_boolean()).unwrap()
            ])
            .unwrap();
        assert_eq!(
            grid.infer_relative_space(&view(Some(other))).unwrap(),
            space
        );
    }

    /// The documented fallback: a parameter the grid does not cover gets the
    /// uniform per-name draw, bit for bit.
    #[test]
    fn parameters_outside_the_grid_fall_back_to_the_uniform_draw() {
        let space = small_space();
        let grid = Grid::try_new(space.clone()).unwrap();
        let view = view(Some(space.clone()));
        let outside = Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap();

        for number in 0..grid.points() {
            let trial = meta(number);
            let value = grid
                .sample_independent(&view, &trial, "lr", &outside)
                .unwrap();
            assert_eq!(
                value,
                Random::new()
                    .draw(trial.sampler_seed, "lr", &outside)
                    .unwrap(),
                "the fallback must be Random's draw"
            );
            assert!(outside.contains(&value));
        }

        // The same holds inside `sample_relative` for a wider space.
        let mut wider = space;
        wider.declare("lr", outside.clone()).unwrap();
        let params = grid.sample_relative(&view, &meta(4), &wider).unwrap();
        assert_eq!(params.len(), 4);
        assert_eq!(params.get("a"), grid.point_at(4).unwrap().get("a"));
        assert_eq!(
            params.get("lr"),
            Some(
                &Random::new()
                    .draw(meta(4).sampler_seed, "lr", &outside)
                    .unwrap()
            )
        );
    }

    /// A caller whose bounds have drifted away from the grid value must still
    /// get a value inside *its own* support.
    #[test]
    fn a_drifted_distribution_falls_back_rather_than_returning_an_illegal_value() {
        let space = small_space();
        let grid = Grid::try_new(space).unwrap();
        let view = view(None);
        // The grid's `a` runs 0..=2; this caller only accepts 10..=12.
        let narrowed = Distribution::try_new_with_int(10, 12).unwrap();
        for number in 0..grid.points() {
            let value = grid
                .sample_independent(&view, &meta(number), "a", &narrowed)
                .unwrap();
            assert!(narrowed.contains(&value), "got {value:?}");
        }
    }

    /// `sample_relative` must bind exactly the space it was handed.
    #[test]
    fn sampling_binds_exactly_the_requested_space() {
        let grid = Grid::try_new(small_space()).unwrap();
        let subset =
            SpaceSchema::try_new([
                ParamSpec::try_new("b", Distribution::new_with_boolean()).unwrap()
            ])
            .unwrap();
        let params = grid
            .sample_relative(&view(None), &meta(3), &subset)
            .unwrap();
        assert_eq!(params.len(), 1);
        assert_eq!(params.get("b"), Some(&ParamValue::Bool(true)));
    }

    #[test]
    fn reseeding_moves_nothing_and_the_sampler_is_object_safe() {
        let space = small_space();
        let grid = Grid::try_new(space.clone()).unwrap();
        let before = grid.sample_relative(&view(None), &meta(7), &space).unwrap();
        grid.reseed(999);
        let after = grid.sample_relative(&view(None), &meta(7), &space).unwrap();
        assert_eq!(before, after);
        assert!(grid.state().unwrap().is_none());

        let boxed: Arc<dyn Sampler> = Arc::new(grid);
        assert_eq!(
            boxed.infer_relative_space(&view(None)).unwrap().len(),
            space.len()
        );
    }

    /// A stepped float axis (the awkward case: the span is not a whole number
    /// of steps) must enumerate on-grid values only.
    #[test]
    fn stepped_float_axes_stay_on_their_grid() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new(
                "f",
                Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new(
                "g",
                Distribution::try_new_with_stepped_float(0.0, 0.7, 0.1).unwrap(),
            )
            .unwrap(),
        ])
        .unwrap();
        let grid = Grid::try_new(space.clone()).unwrap();
        assert_eq!(grid.points(), 4 * 8);
        for index in 0..grid.points() {
            let params = grid.point_at(index).unwrap();
            for spec in &space {
                assert!(
                    spec.distribution()
                        .contains(params.get(spec.name()).unwrap()),
                    "point {index} left the grid of {}",
                    spec.name()
                );
            }
        }
    }
}
