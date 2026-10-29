use super::MoProblem;
use super::mo_problem;
use atune_core::Result;
use atune_core::pareto;
use atune_core::study::Direction;

// ====================================================================== the report

/// One searcher's run over one multi-objective problem, and the front metrics
/// computed from it.
///
/// The front is the one the **framework itself** reports
/// ([`Study::pareto_front`](atune_core::study::Study::pareto_front)) — copied **verbatim**, not recomputed and not
/// filtered here, so an assertion about it is an assertion about what a user
/// would actually get. In particular
/// [`front_is_feasible`](MoReport::front_is_feasible) is a statement about
/// atune's constrained ranking rather than about this module's bookkeeping.
#[derive(Debug, Clone, PartialEq)]
pub struct MoReport {
    /// The searcher's label.
    pub label: String,
    /// The study directions the objectives were ranked under.
    pub directions: Vec<Direction>,
    /// Every completed trial's objective vector, in trial-number order.
    pub values: Vec<Vec<f64>>,
    /// Each trial's constraint values: parallel to [`values`](MoReport::values)
    /// when the problem is constrained (an empty entry means the trial declared
    /// none), and empty when it is unconstrained.
    pub constraints: Vec<Vec<f64>>,
    /// The Pareto front the study reports, in trial-number order.
    pub front: Vec<Vec<f64>>,
    /// Each front member's constraint values, parallel to
    /// [`front`](MoReport::front).
    pub front_constraints: Vec<Vec<f64>>,
}

impl MoReport {
    /// How many trials the run completed.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        self.values.len()
    }

    /// How many points the reported front holds.
    #[must_use]
    pub fn front_size(&self) -> usize {
        self.front.len()
    }

    /// `true` if **every** member of the reported front is feasible.
    ///
    /// The feasibility-first claim, stated on the framework's own answer: because
    /// [`constrained_dominates`](atune_core::pareto::constrained_dominates) ranks
    /// any feasible solution above any infeasible one, a study that evaluated at
    /// least one feasible point must report a wholly feasible front. Trivially
    /// `true` for an unconstrained problem, where nothing declared feasibility
    /// either way.
    #[must_use]
    pub fn front_is_feasible(&self) -> bool {
        self.front_constraints.iter().all(pareto::is_feasible)
    }

    /// The **hypervolume** the front covers against `reference` — the coverage
    /// axis.
    ///
    /// Computed over the front's **feasible** members, exactly as
    /// [`StudyView::hypervolume`](atune_core::study::StudyView::hypervolume)
    /// does: an infeasible solution has not earned the objective space it appears
    /// to cover. (It reaches the front at all only when nothing feasible exists,
    /// which none of the fixtures here produce — see
    /// [`front_is_feasible`](MoReport::front_is_feasible).)
    ///
    /// # Errors
    ///
    /// Everything [`hypervolume`](atune_core::pareto::hypervolume) reports.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        let feasible: Vec<Vec<f64>> = self
            .front
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                self.front_constraints
                    .get(*index)
                    .is_none_or(pareto::is_feasible)
            })
            .map(|(_, point)| point.clone())
            .collect();
        pareto::hypervolume(&feasible, reference, &self.directions)
    }

    /// The front's span in one objective: `max − min` over its members.
    ///
    /// `0` for an empty or single-point front — which is the honest answer, and
    /// the reason a clone farm fails [`spread`](MoReport::spread).
    #[must_use]
    pub fn span(&self, objective: usize) -> f64 {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for point in &self.front {
            if let Some(value) = point.get(objective).filter(|v| v.is_finite()) {
                low = low.min(*value);
                high = high.max(*value);
            }
        }
        if low > high { 0.0 } else { high - low }
    }

    /// The **diversity** axis: the smallest fraction of the true front's span
    /// that the reported front covers, over all objectives.
    ///
    /// `1.0` means the front reaches from one extreme of the true front to the
    /// other in *every* objective; `0.0` means it is a single point. The minimum
    /// over objectives — not the mean — because a front that spreads along one
    /// axis and collapses along another has not covered the trade-off, and a mean
    /// would hide exactly that.
    ///
    /// This is the measurement crowding distance exists to move: a sampler that
    /// finds one good point and clones it scores `0` here while still scoring
    /// respectably on hypervolume, which is why the oracle asserts both.
    #[must_use]
    pub fn spread(&self, problem: &MoProblem) -> f64 {
        problem
            .front_span()
            .iter()
            .enumerate()
            .map(|(objective, reachable)| {
                if *reachable <= 0.0 {
                    0.0
                } else {
                    (self.span(objective) / reachable).clamp(0.0, 1.0)
                }
            })
            .fold(f64::INFINITY, f64::min)
            .min(1.0)
    }

    /// Schott's **spacing** metric: the standard deviation of each front member's
    /// distance to its nearest neighbour on the front.
    ///
    /// Lower is more evenly distributed. Reported rather than gated, and
    /// deliberately so: spacing measures *evenness*, not *extent*, so a front
    /// collapsed onto a single cluster scores a perfect `0`. It is the classic
    /// example of a diversity metric that a degenerate front games, which is why
    /// [`spread`](MoReport::spread) is the one the assertions use.
    ///
    /// `0` for a front of fewer than two points.
    #[must_use]
    pub fn spacing(&self) -> f64 {
        if self.front.len() < 2 {
            return 0.0;
        }
        let nearest: Vec<f64> = self
            .front
            .iter()
            .enumerate()
            .map(|(index, point)| {
                self.front
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != index)
                    .map(|(_, other)| mo_problem::euclid(point, other))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let mean = nearest.iter().sum::<f64>() / mo_problem::count(nearest.len());
        (nearest
            .iter()
            .map(|distance| (distance - mean) * (distance - mean))
            .sum::<f64>()
            / mo_problem::count(nearest.len()))
        .sqrt()
    }

    /// The **convergence** axis: the mean distance from the reported front to the
    /// true one (the generational distance).
    ///
    /// [`f64::INFINITY`] for an empty front — nothing to measure, never
    /// accidentally good.
    #[must_use]
    pub fn convergence(&self, problem: &MoProblem) -> f64 {
        if self.front.is_empty() {
            return f64::INFINITY;
        }
        self.front
            .iter()
            .map(|point| problem.distance_to_front(point))
            .sum::<f64>()
            / mo_problem::count(self.front.len())
    }

    /// The **inverted generational distance**: the mean, over a dense sample of
    /// the *true* front, of the distance to the nearest reported front member.
    ///
    /// The metric that measures convergence **and** coverage in one number, and
    /// the one this oracle leads with. [`convergence`](MoReport::convergence)
    /// (the plain generational distance) asks "is what I found near the front",
    /// which a run can score well on while covering a tenth of it — and which an
    /// *archive* front is unfairly punished by, since a study's reported front
    /// keeps every historical extreme, including the first trial's stray minimum
    /// in one objective. IGD asks the complementary question, "is every part of
    /// the front near something I found", so a gap costs and a stray does not.
    ///
    /// [`f64::INFINITY`] for an empty front.
    #[must_use]
    pub fn inverted_generational_distance(&self, problem: &MoProblem) -> f64 {
        if self.front.is_empty() {
            return f64::INFINITY;
        }
        let targets = problem.reference_set();
        if targets.is_empty() {
            return f64::INFINITY;
        }
        targets
            .iter()
            .map(|target| {
                self.front
                    .iter()
                    .map(|member| mo_problem::euclid(member, target))
                    .fold(f64::INFINITY, f64::min)
            })
            .sum::<f64>()
            / mo_problem::count(targets.len())
    }

    /// The mean distance to the true front of the **last `1/divisor`** of the
    /// evaluated points — where the search *ended up*, as opposed to what it
    /// archived.
    ///
    /// The complement to the two front metrics, and the sharpest statement of
    /// what a population-based sampler does: NSGA-II's last generation *is* its
    /// answer, while a study's reported front is an archive that keeps every
    /// historical extreme, and uniform random search's "front" is the lucky tail
    /// of a stationary cloud. Measuring the tail of the trial sequence compares
    /// the searchers where they actually differ.
    ///
    /// `tail_convergence(problem, 4)` is the last quarter. [`f64::INFINITY`] for
    /// an empty run.
    #[must_use]
    pub fn tail_convergence(&self, problem: &MoProblem, divisor: usize) -> f64 {
        let total = self.values.len();
        if total == 0 {
            return f64::INFINITY;
        }
        let keep = (total / divisor.max(1)).max(1);
        let tail = self.values.get(total.saturating_sub(keep)..).unwrap_or(&[]);
        if tail.is_empty() {
            return f64::INFINITY;
        }
        tail.iter()
            .map(|point| problem.distance_to_front(point))
            .sum::<f64>()
            / mo_problem::count(tail.len())
    }

    /// The fraction of completed trials that were **feasible**.
    ///
    /// `1.0` for an unconstrained problem (a trial that declared no constraints
    /// is not infeasible — it said nothing about feasibility).
    #[must_use]
    pub fn feasible_rate(&self) -> f64 {
        if self.constraints.is_empty() {
            return 1.0;
        }
        let feasible = self
            .constraints
            .iter()
            .filter(|values| pareto::is_feasible(values.iter()))
            .count();
        mo_problem::exact_count(feasible) / mo_problem::count(self.constraints.len())
    }

    /// The feasible fraction of the **last `1/divisor`** of the run.
    ///
    /// Where the population *ended up*, as opposed to where it started: the first
    /// generation is a uniform random draw whatever the sampler, so a whole-run
    /// feasibility rate is diluted by it. `tail_feasible_rate(4)` is the last
    /// quarter.
    #[must_use]
    pub fn tail_feasible_rate(&self, divisor: usize) -> f64 {
        let total = self.constraints.len();
        if total == 0 {
            return 1.0;
        }
        let keep = (total / divisor.max(1)).max(1);
        let tail = self
            .constraints
            .get(total.saturating_sub(keep)..)
            .unwrap_or(&[]);
        let feasible = tail
            .iter()
            .filter(|values| pareto::is_feasible(values.iter()))
            .count();
        mo_problem::exact_count(feasible) / mo_problem::count(tail.len())
    }

    /// How many evaluated points were **infeasible yet dominate** a member of the
    /// reported front on the raw objectives alone.
    ///
    /// The feasibility-first claim, stated so it can fail: if this is `0` the
    /// constrained problem never actually tempted the sampler, and asserting that
    /// the front is feasible would prove nothing. A positive count means the run
    /// really did evaluate better-looking illegal points and the front declined
    /// them.
    #[must_use]
    pub fn infeasible_dominators(&self) -> usize {
        self.values
            .iter()
            .zip(&self.constraints)
            .filter(|(values, constraints)| {
                !pareto::is_feasible(constraints.iter())
                    && self
                        .front
                        .iter()
                        .any(|member| pareto::dominates(values, member, &self.directions))
            })
            .count()
    }
}
