//! The samplers the benchmark surface exposes behind a flag.
//!
//! Two tiers, deliberately kept apart:
//!
//! - **The gate kinds** ([`SamplerKind::ALL`]) — the uniform [`Random`]
//!   baseline, the quasi-random Sobol [`Qmc`], and the learning [`Tpe`]. This
//!   array *is* the gate matrix: the quality oracle iterates it and pins a
//!   golden curve against it, so it is a contract rather than a convenience.
//!   Adding a kind to it silently changes what the gate measures.
//! - **The frontier kinds** ([`SamplerKind::FRONTIER`]) — the facade
//!   samplers [`Gp`](SamplerKind::Gp) (GP-EI) and [`Cmaes`](SamplerKind::Cmaes),
//!   plus the rule-based [`Auto`](SamplerKind::Auto) picker. They exist so
//!   `atune-solver --sampler` can put the frontier work on an *external*
//!   benchmark's axes (kurobako, next to Optuna's own solvers), and they stay
//!   out of the in-tree gate on purpose: each already has a dedicated oracle
//!   with a differential and a regression bite (`tests/gp_oracle.rs`,
//!   `tests/cmaes_oracle.rs`), which pins far more than a curve in the gate
//!   matrix would, and [`Auto`](SamplerKind::Auto) is not a sampler at all —
//!   it is a *pick*, so it has no behaviour of its own to pin.
//!
//! Every kind is built with its default configuration; the point of the gate is
//! to guard *those* defaults, so the harness deliberately exposes no knobs.
//!
//! # Why CARBS is not a kind
//!
//! [`Carbs`](atune::carbs::Carbs) is the one facade sampler deliberately left
//! out, and the omission is load-bearing rather than an oversight. CARBS is
//! *cost-aware*: it requires a two-objective study whose second declared
//! objective is a [`Minimize`](Direction::Minimize) **cost** dimension, and it
//! refuses any other shape in `infer_relative_space` instead of silently
//! optimizing the wrong thing. A kurobako problem reports a single objective
//! value and has no channel for a cost — the adapter does not even advertise the
//! `MULTI_OBJECTIVE` capability — so a `carbs` arm would return an error for
//! every single `ask`. Adding one needs a cost-carrying problem source, not a
//! new match arm here.
//!
//! # What `auto` can resolve to (including samplers with no kind of their own)
//!
//! [`Auto`](SamplerKind::Auto) is a *pick*, not a sampler, and its rule ladder
//! ([`atune::auto_sampler()`]) can land on samplers this enum does not name. Two
//! matter to anyone reading an `atune-auto` benchmark result:
//!
//! - **[`Grid`](atune_core::sampler::Grid)** (rule 3) for a finite space of at
//!   most 256 points that the declared budget can enumerate — and `Grid`
//!   **exhausts**. The kurobako adapter answers past that point with uniform
//!   `Random` rather than failing the run; see the
//!   [`kurobako`](crate::kurobako) module docs, *A search space that runs out*,
//!   for what the substitution means for the resulting number.
//! - **[`Nsga2`](atune_core::sampler::Nsga2)** (rule 1) for a multi-objective
//!   study. Unreachable through the kurobako adapter, whose sessions are
//!   single-objective by construction (the solver does not advertise
//!   `MULTI_OBJECTIVE`, so kurobako refuses to start such a study), but reachable
//!   through [`build_for`](SamplerKind::build_for) with a multi-direction
//!   argument.
//!
//! Rules 4–7 land on [`Qmc`], [`Tpe`], [`GpEi`] or [`Cmaes`], each of which does
//! have its own kind here.

use atune::sampler::{Cmaes, GpEi};
use atune_core::sampler::{Qmc, Random, Sampler, Tpe};
use atune_core::space::SpaceSchema;
use atune_core::study::{Budget, Direction};
use std::sync::Arc;

/// The direction list a context-free [`build`](SamplerKind::build) assumes.
///
/// Single-objective minimization: what every surface in this crate runs
/// (the harness, the scheduler/PBT benches, and the kurobako adapter, whose
/// sessions are single-objective by construction because the solver does not
/// advertise the `MULTI_OBJECTIVE` capability).
const SINGLE_OBJECTIVE: &[Direction] = &[Direction::Minimize];

/// Which built-in sampler to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    /// Uniform independent sampling — the baseline every other sampler must beat.
    Random,
    /// The Sobol low-discrepancy (quasi-Monte-Carlo) sequence.
    Sobol,
    /// The Tree-structured Parzen Estimator, the learning sampler.
    Tpe,
    /// The in-house Gaussian-process sampler with the numerically stable
    /// logEI acquisition ([`GpEi`], the facade's `gp` feature).
    Gp,
    /// The in-house CMA-ES sampler ([`Cmaes`], the facade's `cmaes`
    /// feature) — the continuous specialist whose adapted covariance handles
    /// ill-conditioned, rotated valleys.
    Cmaes,
    /// The rule-based picker: the sampler [`atune::auto_sampler()`] chooses
    /// for the study's shape and budget.
    ///
    /// Not a sampler but a *decision*, so unlike every other kind it needs
    /// context — see [`build_for`](SamplerKind::build_for).
    ///
    /// # It can resolve to a sampler this enum does not name
    ///
    /// Rule 3 picks [`Grid`](atune_core::sampler::Grid) on a finite space of at
    /// most 256 points the declared budget can enumerate, and rule 1 picks
    /// [`Nsga2`](atune_core::sampler::Nsga2) on a multi-objective study (see the
    /// [module docs](self)). `Grid` is the consequential one: it reports
    /// [`SpaceExhausted`](atune_core::Error::SpaceExhausted) once it has handed
    /// out every point, which atune's own study loop treats as a normal stop but
    /// kurobako has no message for. The adapter therefore **substitutes uniform
    /// `Random` for the rest of that study** rather than fail the whole
    /// benchmark run, so an `atune-auto` score on a small finite domain can be a
    /// mixture of `auto`'s pick and random search — the
    /// [`kurobako`](crate::kurobako) module docs record the trade-off and the
    /// stderr line that announces it.
    Auto,
}

impl SamplerKind {
    /// The **gate** kinds, in a fixed order — the sampler-quality matrix.
    ///
    /// The quality oracle iterates exactly this array and the pinned TPE
    /// baseline golden is measured over it, so its contents are part of what
    /// the gate asserts. New kinds go in [`FRONTIER`](Self::FRONTIER), never
    /// here; use [`ALL_KINDS`](Self::ALL_KINDS) to iterate everything.
    pub const ALL: [Self; 3] = [Self::Random, Self::Sobol, Self::Tpe];

    /// The **frontier** kinds, in a fixed order — the facade arms reachable from
    /// `atune-solver --sampler` but outside the in-tree quality gate (see the
    /// [module docs](self) for why).
    pub const FRONTIER: [Self; 3] = [Self::Gp, Self::Cmaes, Self::Auto];

    /// Every kind, gate arms first then frontier arms — the exhaustive list, for
    /// a caller that wants all of them (label round-trips, CLI help, a
    /// construction smoke test).
    ///
    /// Deliberately *not* [`ALL`](Self::ALL): that array's contents are the
    /// gate's contract, and widening it would quietly change what the gate
    /// measures.
    pub const ALL_KINDS: [Self; 6] = [
        Self::Random,
        Self::Sobol,
        Self::Tpe,
        Self::Gp,
        Self::Cmaes,
        Self::Auto,
    ];

    /// The lowercase flag label (`random`, `sobol`, `tpe`, `gp`, `cmaes`,
    /// `auto`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Sobol => "sobol",
            Self::Tpe => "tpe",
            Self::Gp => "gp",
            Self::Cmaes => "cmaes",
            Self::Auto => "auto",
        }
    }

    /// Parses a flag label, accepting `qmc` as an alias of `sobol`.
    ///
    /// # Errors
    ///
    /// Returns the unrecognized label so a caller can report it.
    pub fn parse(label: &str) -> Result<Self, String> {
        match label {
            "random" => Ok(Self::Random),
            "sobol" | "qmc" => Ok(Self::Sobol),
            "tpe" => Ok(Self::Tpe),
            "gp" => Ok(Self::Gp),
            "cmaes" => Ok(Self::Cmaes),
            "auto" => Ok(Self::Auto),
            other => Err(other.to_owned()),
        }
    }

    /// Builds a fresh boxed sampler of this kind, without a study context.
    ///
    /// Every kind except [`Auto`](Self::Auto) is a fixed sampler, so this is the
    /// whole answer. [`Auto`](Self::Auto) *is* a function of the study's shape
    /// and budget, which this signature cannot supply; rather than invent a
    /// second rule ladder it asks [`atune::auto_sampler()`] about the degenerate
    /// study — an empty space, an unbounded budget — whose documented answer is
    /// uniform [`Random`]. Any caller that knows the space (the kurobako
    /// adapter does, from the problem's parameter domain) must use
    /// [`build_for`](Self::build_for) instead, or `auto` silently degrades to
    /// the baseline.
    #[must_use]
    pub fn build(self) -> Arc<dyn Sampler> {
        self.build_for(
            &SpaceSchema::empty(),
            &Budget::unbounded(),
            SINGLE_OBJECTIVE,
        )
    }

    /// Builds a fresh boxed sampler of this kind for a study of this shape.
    ///
    /// Only [`Auto`](Self::Auto) reads the arguments — it is exactly
    /// [`atune::auto_sampler()`], whose pick is a pure function of
    /// `(space, budget, directions)` with no RNG or ambient state
    /// (`docs/concepts/determinism.md`). Every other kind names its sampler
    /// outright and ignores them, so passing an approximate budget costs
    /// nothing except an `auto` pick.
    #[must_use]
    pub fn build_for(
        self,
        space: &SpaceSchema,
        budget: &Budget,
        directions: &[Direction],
    ) -> Arc<dyn Sampler> {
        match self {
            Self::Random => Arc::new(Random::new()),
            Self::Sobol => Arc::new(Qmc::new()),
            Self::Tpe => Arc::new(Tpe::new()),
            Self::Gp => Arc::new(GpEi::new()),
            Self::Cmaes => Arc::new(Cmaes::new()),
            // The bench harness never carries a growth policy, and `auto`
            // with an empty one is exactly the historical ladder; the sole
            // fallible arm (multi-objective under a policy) is therefore
            // unreachable, closed with the robust default rather than a
            // panic.
            Self::Auto => {
                atune::auto_sampler(space, budget, directions, &atune::space::SpacePolicy::new())
                    .unwrap_or_else(|_| Arc::new(Tpe::new()))
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{SINGLE_OBJECTIVE, SamplerKind};
    use crate::problem::Problem;
    use atune_core::space::SpaceSchema;
    use atune_core::study::Budget;

    /// How many variants [`SamplerKind`] has, stated where
    /// [`index_in_all_kinds`] is — so the two facts about the enum that the
    /// hand-written [`SamplerKind::ALL_KINDS`] cannot state about itself sit
    /// together and are updated together.
    const VARIANTS: usize = 6;

    /// Where a variant sits in [`SamplerKind::ALL_KINDS`], stated as an
    /// **exhaustive** `match`.
    ///
    /// `ALL_KINDS` is an array literal, so a variant added to
    /// [`label`](SamplerKind::label) and [`parse`](SamplerKind::parse) but
    /// forgotten there would escape the round-trip test, the CLI help and the
    /// tier partition with nothing red. Adding a variant makes this `match`
    /// non-exhaustive and **stops the build**; the only completion that compiles
    /// is a new index, and if that index is the array's length then
    /// [`all_kinds_lists_every_variant`] fails until the array (and `VARIANTS`)
    /// grow with it.
    ///
    /// It is a forcing function, not a proof: Rust cannot enumerate an enum
    /// without a derive, and this crate takes no proc-macro dependency for a
    /// six-variant flag. What it guarantees on its own is that the array is a
    /// duplicate-free, correctly ordered prefix of the variant set; what it
    /// *forces* is that a new variant cannot be added in silence.
    const fn index_in_all_kinds(kind: SamplerKind) -> usize {
        match kind {
            SamplerKind::Random => 0,
            SamplerKind::Sobol => 1,
            SamplerKind::Tpe => 2,
            SamplerKind::Gp => 3,
            SamplerKind::Cmaes => 4,
            SamplerKind::Auto => 5,
        }
    }

    #[test]
    fn labels_round_trip_and_qmc_is_an_alias() {
        for kind in SamplerKind::ALL_KINDS {
            assert_eq!(SamplerKind::parse(kind.label()).unwrap(), kind);
        }
        assert_eq!(SamplerKind::parse("qmc").unwrap(), SamplerKind::Sobol);
        assert!(SamplerKind::parse("nope").is_err());
    }

    /// [`SamplerKind::ALL_KINDS`] holds every variant, exactly once, in the
    /// order [`index_in_all_kinds`] names.
    ///
    /// The position map being the identity makes the array duplicate-free and
    /// correctly ordered; the length check against [`VARIANTS`] is what a newly
    /// added variant trips over.
    #[test]
    fn all_kinds_lists_every_variant() {
        for (index, kind) in SamplerKind::ALL_KINDS.into_iter().enumerate() {
            assert_eq!(
                index_in_all_kinds(kind),
                index,
                "{kind:?} is at ALL_KINDS[{index}] but is named as index {}",
                index_in_all_kinds(kind)
            );
        }
        assert_eq!(
            SamplerKind::ALL_KINDS.len(),
            VARIANTS,
            "ALL_KINDS does not list every variant of the enum"
        );
    }

    #[test]
    fn every_kind_builds_a_usable_sampler() {
        for kind in SamplerKind::ALL_KINDS {
            // Object-safe construction is all we assert here; behaviour is the
            // harness's job.
            let _sampler = kind.build();
            let _contextual =
                kind.build_for(&SpaceSchema::empty(), &Budget::trials(64), SINGLE_OBJECTIVE);
        }
    }

    /// The gate matrix is the first three kinds of the exhaustive list, and the
    /// frontier arms are the rest — i.e. the split is a partition, not two
    /// overlapping hand-maintained lists.
    #[test]
    fn the_gate_matrix_and_the_frontier_partition_every_kind() {
        assert_eq!(
            SamplerKind::ALL,
            [
                SamplerKind::ALL_KINDS[0],
                SamplerKind::ALL_KINDS[1],
                SamplerKind::ALL_KINDS[2]
            ]
        );
        assert_eq!(
            SamplerKind::FRONTIER,
            [
                SamplerKind::ALL_KINDS[3],
                SamplerKind::ALL_KINDS[4],
                SamplerKind::ALL_KINDS[5]
            ]
        );
        for kind in SamplerKind::ALL {
            assert!(
                !SamplerKind::FRONTIER.contains(&kind),
                "{kind:?} is in both tiers"
            );
        }
    }

    /// The **points** a sampler suggests on `problem`, in trial order.
    ///
    /// [`optimize`](crate::harness::optimize) returns the best-so-far curve,
    /// which is a lossy view of a sampler's decisions — a curve saturates, and
    /// two different searches then look identical. The identity a "which sampler
    /// did `auto` pick" test needs is the decision sequence itself, so this
    /// drives the same seam `optimize` does (`suggest` → evaluate → `record`)
    /// and keeps the assignments instead of the running minimum.
    fn suggested_points(
        sampler: &dyn atune_core::sampler::Sampler,
        problem: &Problem,
        seed: u64,
        budget: usize,
    ) -> Vec<atune_core::space::Assignment> {
        let schema = problem.schema().unwrap();
        let mut view = atune_core::study::StudyView::new(
            atune_core::id::StudyId::new(0),
            SINGLE_OBJECTIVE.to_vec(),
            Some(schema.clone()),
        );
        let mut points = Vec::with_capacity(budget);
        for n in 0..budget {
            let number = n as u64;
            let params = crate::harness::suggest(sampler, &view, seed, number).unwrap();
            let value = problem.eval(&params);
            crate::harness::record(
                &mut view,
                &schema,
                number,
                params.clone(),
                atune_core::trial::TrialState::Complete,
                Some(value),
            );
            points.push(params);
        }
        points
    }

    /// `Auto` really consults the space *and* the budget it is handed: the same
    /// 2-D continuous space picks a different sampler at a starved budget than
    /// at a model-sized one, and each pick is proved by a **behavioural** match
    /// — an identical decision sequence to the sampler it should have chosen,
    /// which a wrong pick cannot produce.
    ///
    /// This is what makes `atune-solver --budget` load-bearing rather than
    /// decorative: kurobako never transmits its budget, so that flag is the only
    /// input this rule can read.
    ///
    /// # Why the fixture and the comparison are what they are
    ///
    /// Both are deliberate, and the earlier version of this test got both wrong
    /// in the way `docs/project/contributing.md#numerical-validation` warns about:
    ///
    /// - **`shifted_sphere`, never `sphere`.** The centered sphere's optimum is
    ///   *exactly* Sobol point #1, so every QMC-warmed sampler reaches `f = 0`
    ///   at trial 1 and every best-so-far curve is bit-identical from there on.
    ///   Measured on the old fixture: the Sobol and GP curves compared **equal**
    ///   at both budgets while the underlying points differed — the assertions
    ///   held no matter which sampler `Auto` returned.
    /// - **Points, not curves.** A best-so-far curve is a running minimum, so it
    ///   can agree between two genuinely different searches even off-grid. The
    ///   suggestions cannot.
    /// - **Both picks run for the same number of trials.** The declared budget
    ///   (what `auto` reads) is varied; the trials actually run are held at
    ///   [`TRIALS`], so `assert_ne!` between the two picks compares two
    ///   samplers rather than two array lengths.
    ///
    /// Verified to bite by applying each mutation and re-running: `Auto =>
    /// Arc::new(Qmc::new())` fails the ample arm (`an ample budget on a 2-D
    /// space must pick GP-EI`), `Auto => Arc::new(GpEi::new())` fails the
    /// starved arm (`a starved budget must pick Sobol/QMC`). Under the old
    /// centered-sphere curve comparison, **both** mutations passed.
    #[test]
    fn auto_reads_the_space_and_the_budget_it_is_given() {
        /// The declared budget rule 4 reads as "no history model can be fitted"
        /// (fewer than 8 trials).
        const STARVED: u64 = 6;
        /// A declared budget comfortably above the `4·dim` floor rule 6 asks of
        /// a GP.
        const AMPLE: u64 = 24;
        /// Trials actually run, the same for every arm — past GP-EI's warmup
        /// floor (`max(5, 2·dim) = 5` here) so the fitted model, not the shared
        /// space-filling warmup, is what the comparison sees.
        const TRIALS: usize = 24;

        // Off-grid: the optimum must not sit on a Sobol node (see the test docs).
        let problem = Problem::shifted_sphere(2);
        let space = problem.schema().unwrap();

        // Rule 4: fewer than 8 trials cannot fit a history model, so a
        // space-filling QMC design wins.
        let starved_pick =
            SamplerKind::Auto.build_for(&space, &Budget::trials(STARVED), SINGLE_OBJECTIVE);
        let starved = suggested_points(&*starved_pick, &problem, 0, TRIALS);
        let sobol = suggested_points(&*SamplerKind::Sobol.build(), &problem, 0, TRIALS);
        assert_eq!(starved, sobol, "a starved budget must pick Sobol/QMC");

        // Rule 6: a low-dimensional all-continuous space with a model-sized
        // budget picks GP-EI (the `gp` feature is on for this crate).
        let ample_pick =
            SamplerKind::Auto.build_for(&space, &Budget::trials(AMPLE), SINGLE_OBJECTIVE);
        let ample = suggested_points(&*ample_pick, &problem, 0, TRIALS);
        let gp = suggested_points(&*SamplerKind::Gp.build(), &problem, 0, TRIALS);
        assert_eq!(ample, gp, "an ample budget on a 2-D space must pick GP-EI");

        // The two picks are distinguishable from *each other*, not merely from
        // Random: a comparison against the baseline would pass for any pair of
        // non-baseline samplers, including a pair that is really one sampler.
        assert_ne!(
            starved, ample,
            "the declared budget must change which sampler `auto` returns"
        );
    }
}
