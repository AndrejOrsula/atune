use super::Side;
use super::measurement;
use super::policy::{GrowthReason, Open, Sides, SpacePolicy};
use super::proposal;
use crate::error::{Error, Result};
use crate::id::TrialNumber;
use crate::pareto::{self, Point};
use crate::space::{Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialState};
use std::collections::{BTreeMap, BTreeSet};

// ===================================================================== replay
//
// The active half: the growth rule replayed over a study's finished
// trials in number order, from the seed, deriving the live bounds — never
// storing them. `widen` is the only consumer the ask path has; `atune
// doctor`'s `GrowthStopped` reads the same replay after the fact.

/// One growth decision the replay took, in the order it took them.
///
/// The record the study loop turns into a `StudyEvent` and an `atune run` line,
/// and the doctor turns into a finding. Carries the parameter *name* (this is
/// an in-process record, not the `Copy` event; the event's name-sorted index is
/// derived by the emitter).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GrowthDecision {
    /// How many trials had completed when the decision was taken.
    pub completed: u64,
    /// The parameter it concerns.
    pub name: String,
    /// The side it concerns.
    pub side: Side,
    /// What was decided (any of the seven `GrowthReason`s).
    pub reason: GrowthReason,
    /// The live distribution *after* the decision — what a terminal line
    /// renders. Bounds stay out of the `StudyEvent`; a decision
    /// record is exactly where they do belong.
    pub live: Distribution,
}

/// One side's replay state.
#[derive(Debug, Clone, PartialEq, Default)]
struct SideState {
    /// Expansions taken (the expansion cap counts per side).
    expansions: u32,
    /// The brake that froze this side, if any. A frozen side never moves
    /// again — including by rollback, which freezes as it moves.
    frozen: Option<GrowthReason>,
    /// Completed-trial count when this side last moved; cooldown baseline.
    /// `None` means never moved, which counts from trial 0 so a first
    /// expansion can never be cooldown-blocked.
    last_moved_at: Option<u64>,
    /// The band the most recent expansion added — `(inner, outer]` in raw
    /// coordinates, `inner` being the pre-expansion bound. `None` before
    /// the first expansion (the first step is unprotected).
    band: Option<(f64, f64)>,
    /// Veto bookkeeping for [`band`](SideState::band): per configuration,
    /// whether **every** terminal trial of it failed (the veto counts configurations, not trials).
    ///
    /// Deliberately unbounded until the next expansion clears it: the veto is
    /// an exact majority over every distinct configuration in the band, and no
    /// cap or eviction can keep that majority exact (an evicted configuration
    /// could be the one that tips it). The ledger grows with the distinct
    /// terminal configurations in one band, not with the trial count.
    configs: BTreeMap<ConfigKey, bool>,
}

/// A whole-`params` dedup key with a total order: name-sorted pairs,
/// compared field-wise with [`ParamValue::total_cmp`] — `Assignment` is
/// deliberately not `Ord`, and this wrapper is the sanctioned spelling.
#[derive(Debug, Clone, PartialEq)]
struct ConfigKey(Vec<(String, ParamValue)>);

impl Eq for ConfigKey {}

impl Ord for ConfigKey {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        let mut a = self.0.iter();
        let mut b = other.0.iter();
        loop {
            match (a.next(), b.next()) {
                (None, None) => return core::cmp::Ordering::Equal,
                (None, Some(_)) => return core::cmp::Ordering::Less,
                (Some(_), None) => return core::cmp::Ordering::Greater,
                (Some((an, av)), Some((bn, bv))) => {
                    let by_name = an.cmp(bn);
                    if by_name != core::cmp::Ordering::Equal {
                        return by_name;
                    }
                    let by_value = av.total_cmp(bv);
                    if by_value != core::cmp::Ordering::Equal {
                        return by_value;
                    }
                }
            }
        }
    }
}

impl PartialOrd for ConfigKey {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl ConfigKey {
    /// The trial's `(name, value)` pairs in name order, which
    /// `Assignment::iter` already yields.
    fn new(trial: &FrozenTrial) -> Self {
        Self(
            trial
                .params
                .iter()
                .map(|(name, value)| (name.clone(), *value))
                .collect(),
        )
    }
}

/// One parameter's replay state: the live distribution derived from its
/// seed, plus both sides' counters and bands.
#[derive(Debug, Clone, PartialEq)]
struct ParamState {
    open: Open,
    live: Distribution,
    low: SideState,
    high: SideState,
}

impl ParamState {
    fn side(&self, side: Side) -> &SideState {
        match side {
            Side::Low => &self.low,
            Side::High => &self.high,
        }
    }

    fn side_mut(&mut self, side: Side) -> &mut SideState {
        match side {
            Side::Low => &mut self.low,
            Side::High => &mut self.high,
        }
    }

    /// Whether `side` can decide anything once `completed` trials have
    /// completed: the policy opens it, no brake froze it, and it is not
    /// cooling down (8 completed since it last moved; a side that never
    /// moved counts from trial 0).
    fn can_decide(&self, side: Side, completed: u64) -> bool {
        let permitted = matches!(
            (self.open.sides(), side),
            (Sides::Both, _) | (Sides::Up, Side::High) | (Sides::Down, Side::Low)
        );
        let state = self.side(side);
        permitted
            && state.frozen.is_none()
            && state
                .last_moved_at
                .is_none_or(|moved_at| completed.saturating_sub(moved_at) >= 8)
    }
}

/// One candidate trial's contribution to the top set: its objective value
/// and each open parameter's recorded value, kept so band membership needs
/// no second pass over the view.
#[derive(Debug, Clone, PartialEq)]
struct Candidate {
    number: u64,
    value: f64,
    constraints: Vec<f64>,
    open_values: BTreeMap<String, ParamValue>,
}

/// The growth rule replayed from the seed.
///
/// Derived by replay, never stored, and advanced incrementally per two cache
/// rules (evaluate every decision point in an interval; roll back and
/// re-advance when a gap fills below the watermark). Pure over the finished
/// prefix it has consumed: advancing twice over the same view is a no-op, and a
/// cold replay of the same trials produces the identical state (`warm == cold`,
/// unconditionally).
#[derive(Debug, Clone, PartialEq)]
pub struct GrowthReplay {
    /// Single-objective direction; a multi-objective study never carries a
    /// policy, so the replay refuses to guess and stays inert.
    direction: Option<Direction>,
    params: BTreeMap<String, ParamState>,
    /// Candidate values in consumed-trial order. Each decision derives the
    /// canonical constraint front, then sorts that front through
    /// [`pareto::quality_cmp`].
    candidates: Vec<Candidate>,
    /// Distinct parameter names seen in finished trials so far — the
    /// prefix-local `dim_k`.
    seen_names: BTreeSet<String>,
    /// Completed (Complete-state) trials consumed so far.
    completed: u64,
    /// The highest finished trial number consumed — the inclusive
    /// watermark. `None` before the first; keeping the maximum itself avoids
    /// an otherwise unavoidable overflow for trial `u64::MAX`.
    watermark: Option<u64>,
    /// How many finished trials were consumed, all numbered at or below the
    /// watermark — what makes a gap *detectable*: the view holding more
    /// finished trials through the watermark means one arrived late (a sparse
    /// prefix) and triggers rule 2. Finished states are terminal, so a consumed
    /// trial stays counted, and a replaced terminal record keeps its one slot.
    consumed: usize,
    /// Every decision taken, in order; consumers drain from an offset.
    decisions: Vec<GrowthDecision>,
}

impl GrowthReplay {
    /// A replay at the seed: nothing consumed, nothing grown.
    #[must_use]
    pub fn new(policy: &SpacePolicy, directions: &[Direction]) -> Self {
        let direction = match directions {
            [one] => Some(*one),
            _ => None,
        };
        let params = policy
            .iter()
            .map(|(name, open)| {
                (
                    name.to_owned(),
                    ParamState {
                        open: open.clone(),
                        live: open.seed().clone(),
                        low: SideState::default(),
                        high: SideState::default(),
                    },
                )
            })
            .collect();
        Self {
            direction,
            params,
            candidates: Vec::new(),
            seen_names: BTreeSet::new(),
            completed: 0,
            watermark: None,
            consumed: 0,
            decisions: Vec::new(),
        }
    }

    /// The live distribution for `name`, if the policy declares it.
    #[must_use]
    pub fn live(&self, name: &str) -> Option<&Distribution> {
        self.params.get(name).map(|param| &param.live)
    }

    /// The brake that froze `side` of `name`, if any — `atune doctor`'s
    /// `GrowthStopped` source, and `BoundaryPressure`'s suppression test.
    #[must_use]
    pub fn braked(&self, name: &str, side: Side) -> Option<GrowthReason> {
        self.params.get(name)?.side(side).frozen
    }

    /// Every decision taken so far, oldest first.
    #[must_use]
    pub fn decisions(&self) -> &[GrowthDecision] {
        &self.decisions
    }

    /// `true` when this replay was built over exactly `policy`'s parameter
    /// set — the staleness test for a cached replay whose policy has since
    /// gained a define-by-run registration.
    #[must_use]
    pub fn covers(&self, policy: &SpacePolicy) -> bool {
        self.params.len() == policy.len()
            && policy
                .iter()
                .all(|(name, _)| self.params.contains_key(name))
    }

    /// `true` if any bound currently differs from its seed.
    #[must_use]
    pub fn grew(&self) -> bool {
        self.params
            .values()
            .any(|param| param.live != *param.open.seed())
    }

    /// Advances over every finished trial the view holds that this replay
    /// has not consumed, evaluating the rule at each decision point in
    /// order. A finished trial arriving **below** the
    /// watermark — a filled gap, a resumed `Paused` trial — resets the
    /// replay to the seed and re-consumes everything, which
    /// is what makes `warm == cold` unconditional. Not rare: with several
    /// workers, trials finish out of number order, and each that lands
    /// below the watermark resets (open).
    ///
    /// Incremental: the gap test compares the view's finished count through
    /// the watermark with the consumed count in `O(log n)`, and only
    /// the trials numbered above the watermark are visited, so an advance
    /// costs the new and still-running trials above the watermark rather than
    /// a rescan of the whole view.
    pub fn advance(&mut self, view: &StudyView) {
        if self.direction.is_none() || self.params.is_empty() {
            return;
        }
        if let Some(watermark) = self.watermark
            && view.finished_through(TrialNumber::new(watermark)) != self.consumed
        {
            let fresh = Self::new_with_replay(self);
            *self = fresh;
        }
        match self.watermark {
            Some(watermark) => self.consume_all(view.after(TrialNumber::new(watermark)), view),
            None => self.consume_all(view.all(), view),
        }
    }

    /// Consumes the finished trials of `trials`, which are in number order.
    fn consume_all<'a>(&mut self, trials: impl Iterator<Item = &'a FrozenTrial>, view: &StudyView) {
        for trial in trials.filter(|trial| trial.state.is_finished()) {
            self.consume(trial, view);
        }
    }

    /// A same-policy, same-direction replay at the seed (the gap-fill
    /// reset).
    fn new_with_replay(other: &Self) -> Self {
        let mut fresh = Self {
            direction: other.direction,
            params: other
                .params
                .iter()
                .map(|(name, param)| {
                    (
                        name.clone(),
                        ParamState {
                            open: param.open.clone(),
                            live: param.open.seed().clone(),
                            low: SideState::default(),
                            high: SideState::default(),
                        },
                    )
                })
                .collect(),
            candidates: Vec::new(),
            seen_names: BTreeSet::new(),
            completed: 0,
            watermark: None,
            consumed: 0,
            decisions: Vec::new(),
        };
        fresh.decisions.reserve(other.decisions.len());
        fresh
    }

    /// Folds one finished trial in and evaluates the decision point.
    fn consume(&mut self, trial: &FrozenTrial, view: &StudyView) {
        let number = trial.number.get();
        self.watermark = Some(
            self.watermark
                .map_or(number, |watermark| watermark.max(number)),
        );
        self.consumed += 1;
        for name in trial.params.iter().map(|(name, _)| name) {
            self.seen_names.insert(name.to_owned());
        }

        // Veto bookkeeping: every terminal trial with a value inside an
        // active band contributes to that band's configuration ledger.
        let key = ConfigKey::new(trial);
        let failed = matches!(trial.state, TrialState::Failed);
        for (name, param) in &mut self.params {
            if let Some(value) = trial.params.get(name) {
                for side in [Side::Low, Side::High] {
                    let state = param.side_mut(side);
                    if let Some(band) = state.band
                        && proposal::value_in_raw_band(*value, band, side)
                    {
                        state
                            .configs
                            .entry(key.clone())
                            .and_modify(|all_failed| *all_failed &= failed)
                            .or_insert(failed);
                    }
                }
            }
        }

        // Candidates and the completed count: Complete trials only (a
        // pruned value is a partial-curve proxy and does not vote).
        if matches!(trial.state, TrialState::Complete) {
            self.completed += 1;
            let Some(direction) = self.direction else {
                return;
            };
            let comparable = trial.objective_value().is_some_and(|values| {
                measurement::is_comparable(values, core::slice::from_ref(&direction))
            });
            if comparable {
                let value = trial
                    .single_objective_value()
                    .unwrap_or_else(|| direction.worst_value());
                let open_values = self
                    .params
                    .keys()
                    .filter_map(|name| trial.params.get(name).map(|value| (name.clone(), *value)))
                    .collect();
                self.candidates.push(Candidate {
                    number,
                    value,
                    constraints: trial.constraints.clone(),
                    open_values,
                });
            }
            self.evaluate(view);
        }
    }

    /// One decision point (the firing rule), after a completed trial.
    fn evaluate(&mut self, view: &StudyView) {
        let Some(direction) = self.direction else {
            return;
        };
        let dim_k = u64::try_from(self.seen_names.len().max(self.params.len())).unwrap_or(u64::MAX);
        if self.completed < 16.max(4 * dim_k) {
            return; // warmup
        }
        // No side can decide here, so skip the top set every side would
        // ignore.
        let completed = self.completed;
        if !self.params.values().any(|param| {
            [Side::Low, Side::High]
                .into_iter()
                .any(|side| param.can_decide(side, completed))
        }) {
            return;
        }

        // The top set: best quartile of candidates, floor 4, cap 64.
        #[cfg(test)]
        tests::TOP_SETS.with(|built| built.set(built.get() + 1));
        let constraints: Vec<&[f64]> = self
            .candidates
            .iter()
            .map(|candidate| candidate.constraints.as_slice())
            .collect();
        let mut order = pareto::constraint_front_indices(&constraints);
        order.sort_by(|&a, &b| {
            pareto::quality_cmp(
                Point::new(
                    core::slice::from_ref(&self.candidates[a].value),
                    &self.candidates[a].constraints,
                ),
                self.candidates[a].number,
                Point::new(
                    core::slice::from_ref(&self.candidates[b].value),
                    &self.candidates[b].constraints,
                ),
                self.candidates[b].number,
                core::slice::from_ref(&direction),
            )
        });
        order.truncate(measurement::top_set_size(order.len()));
        if order.is_empty() {
            return;
        }
        let best = order[0];

        let names: Vec<String> = self.params.keys().cloned().collect();
        for name in names {
            for side in [Side::Low, Side::High] {
                self.evaluate_side(&name, side, &order, best, view);
            }
        }
    }

    /// The per-side guards, then the brakes, then the move.
    fn evaluate_side(
        &mut self,
        name: &str,
        side: Side,
        top: &[usize],
        best: usize,
        view: &StudyView,
    ) {
        let Some(param) = self.params.get(name) else {
            return;
        };
        if !param.can_decide(side, self.completed) {
            return;
        }

        // The failure veto is consulted first: it can freeze or roll
        // back without any crowding.
        if self.apply_veto(name, side, view) {
            return;
        }

        let Some(param) = self.params.get(name) else {
            return;
        };
        // Pressure over the top set, counting only members that recorded
        // the parameter, against the whole top-set size (out-of-range values clamp).
        let values: Vec<ParamValue> = top
            .iter()
            .filter_map(|&index| self.candidates[index].open_values.get(name).copied())
            .collect();
        if values.is_empty() {
            return;
        }
        let Ok(crowding) = measurement::pressure(&param.live, side, &values, top.len()) else {
            return;
        };
        if crowding < 0.5 {
            return;
        }
        // Single-objective: the best trial itself sits in the band (the
        // at-most-one-side resolution).
        let best_in_band = self.candidates[best]
            .open_values
            .get(name)
            .is_some_and(|value| {
                // A one-member top set is either fully in the band or not —
                // the same trick `atune`'s doctor uses, so the membership
                // rule has exactly one implementation.
                measurement::pressure(&param.live, side, core::slice::from_ref(value), 1)
                    .is_ok_and(|fraction| fraction >= 1.0)
            });
        if !best_in_band {
            return;
        }

        self.fire(name, side);
    }

    /// The two-tier failure veto over the side's active band. Returns
    /// `true` if it decided anything (the side is then frozen either way).
    fn apply_veto(&mut self, name: &str, side: Side, view: &StudyView) -> bool {
        let Some(param) = self.params.get(name) else {
            return false;
        };
        let state = param.side(side);
        let Some(band_range) = state.band else {
            return false; // The first expansion is unprotected.
        };
        let total = state.configs.len();
        if total < 3 {
            return false;
        }
        let failed = state
            .configs
            .values()
            .filter(|&&all_failed| all_failed)
            .count();
        if failed * 2 <= total {
            return false; // no majority failed.
        }
        let all_failed = failed == total;
        // The rollback guard: a running (or paused) trial with a value in the
        // band blocks the rollback tier, never the freeze tier.
        let running_in_band = view.running().any(|trial| {
            trial
                .params
                .get(name)
                .is_some_and(|value| proposal::value_in_raw_band(*value, band_range, side))
        });

        let completed = self.completed;
        let Some(param) = self.params.get_mut(name) else {
            return false;
        };
        if all_failed && !running_in_band {
            // Roll back: the bound returns to the band's inner edge.
            let rolled = proposal::shrink_to(&param.live, side, band_range.0);
            if let Ok(live) = rolled {
                param.live = live;
                let state = param.side_mut(side);
                state.frozen = Some(GrowthReason::VetoRolledBack);
                state.band = None;
                state.configs.clear();
                let live = param.live.clone();
                self.decisions.push(GrowthDecision {
                    completed,
                    name: name.to_owned(),
                    side,
                    reason: GrowthReason::VetoRolledBack,
                    live,
                });
                return true;
            }
            return false;
        }
        // Majority (or all-failed with a live trial in the band): freeze
        // only.
        let state = param.side_mut(side);
        state.frozen = Some(GrowthReason::VetoFrozen);
        let live = param.live.clone();
        self.decisions.push(GrowthDecision {
            completed,
            name: name.to_owned(),
            side,
            reason: GrowthReason::VetoFrozen,
            live,
        });
        true
    }

    /// The move itself: propose (the growth formulas), brake (brakes 1–4), or grow.
    fn fire(&mut self, name: &str, side: Side) {
        let completed = self.completed;
        let Some(param) = self.params.get_mut(name) else {
            return;
        };
        if param.side(side).expansions >= param.open.max_expansions_value() {
            Self::freeze(
                &mut self.decisions,
                param,
                name,
                side,
                completed,
                GrowthReason::CapReached,
            );
            return;
        }
        match proposal::propose(&param.live, side, param.open.factor_value()) {
            proposal::Proposal::Grow(live, inner_edge) => {
                // Brake 1: a proposal past the limit lands ON the limit (a
                // limit is attainable) — on a stepped side, on the last grid
                // point inside it — and freezes.
                let limit = match side {
                    Side::Low => param.open.limit_low(),
                    Side::High => param.open.limit_high(),
                };
                let (live, capped) = match proposal::clamp_to_limit(&live, side, limit) {
                    Some(clamped) => (clamped, true),
                    None => (live, false),
                };
                if capped && live == param.live {
                    // The last grid point inside the limit is the current
                    // bound: nothing moved, so freeze without counting an
                    // expansion or recording an empty band.
                    Self::freeze(
                        &mut self.decisions,
                        param,
                        name,
                        side,
                        completed,
                        GrowthReason::LimitReached,
                    );
                    return;
                }
                let outer_edge = proposal::raw_bound(&live, side);
                param.live = live.clone();
                let state = param.side_mut(side);
                state.expansions += 1;
                state.last_moved_at = Some(completed);
                state.band = Some((inner_edge, outer_edge));
                state.configs.clear();
                if capped {
                    state.frozen = Some(GrowthReason::LimitReached);
                }
                self.decisions.push(GrowthDecision {
                    completed,
                    name: name.to_owned(),
                    side,
                    reason: if capped {
                        GrowthReason::LimitReached
                    } else {
                        GrowthReason::Crowding
                    },
                    live,
                });
            }
            proposal::Proposal::AtSignBarrier(live) => {
                let outer_edge = proposal::raw_bound(&live, side);
                let inner_edge = proposal::raw_bound(&param.live, side);
                param.live = live.clone();
                let state = param.side_mut(side);
                state.expansions += 1;
                state.last_moved_at = Some(completed);
                state.band = Some((inner_edge, outer_edge));
                state.configs.clear();
                state.frozen = Some(GrowthReason::SignBarrier);
                self.decisions.push(GrowthDecision {
                    completed,
                    name: name.to_owned(),
                    side,
                    reason: GrowthReason::SignBarrier,
                    live,
                });
            }
            proposal::Proposal::Brake(reason) => {
                Self::freeze(&mut self.decisions, param, name, side, completed, reason);
            }
        }
    }

    fn freeze(
        decisions: &mut Vec<GrowthDecision>,
        param: &mut ParamState,
        name: &str,
        side: Side,
        completed: u64,
        reason: GrowthReason,
    ) {
        param.side_mut(side).frozen = Some(reason);
        let live = param.live.clone();
        decisions.push(GrowthDecision {
            completed,
            name: name.to_owned(),
            side,
            reason,
            live,
        });
    }
}

// ====================================================================== widen

/// The ask-path interposition: the ask-time space with every policy-open
/// parameter's live (replayed) range in place of its seed.
///
/// Plus the injection, which adds a policy-declared parameter the inferred
/// space does not carry (the define-by-run bootstrap: the policy is a partial
/// declared space).
///
/// Pure over its inputs, and **returns `space` untouched when there is
/// nothing to change** — the steady state costs exactly what it costs today.
/// Rebuilds by iterating `specs` in declaration order,
/// never the name index (`determinism.md`'s ordering promise; the
/// prefix-local `dim_k` needs it), with injected parameters appended after every declared
/// one, in policy (name) order.
///
/// # Errors
///
/// [`Error::InvalidSpace`] only for the structurally-impossible rebuild
/// failures (a duplicate or empty name from a schema that already refused
/// both) — typed, because library paths return `Result`, rather than
/// unwrapped.
pub fn widen(policy: &SpacePolicy, view: &StudyView, space: SpaceSchema) -> Result<SpaceSchema> {
    if policy.is_empty() {
        return Ok(space);
    }
    let mut replay = GrowthReplay::new(policy, view.directions());
    replay.advance(view);
    widen_with(&replay, policy, space)
}

/// [`widen`] over an already-advanced replay — the cache path: the study
/// handle keeps one [`GrowthReplay`] beside its view and advances it per
/// decision point, so the rule replays over new trials only.
///
/// # Errors
///
/// As [`widen`].
pub fn widen_with(
    replay: &GrowthReplay,
    policy: &SpacePolicy,
    space: SpaceSchema,
) -> Result<SpaceSchema> {
    let live_of = |name: &str| -> Option<&Distribution> {
        let live = replay.live(name)?;
        Some(live)
    };
    let mut changed = false;
    for spec in &space {
        if let Some(live) = live_of(spec.name())
            && live != spec.distribution()
        {
            changed = true;
        }
    }
    let injected: Vec<(&str, &Distribution)> = policy
        .iter()
        .filter(|(name, _)| space.distribution(name).is_none())
        .map(|(name, open)| (name, replay.live(name).unwrap_or_else(|| open.seed())))
        .collect();
    if !changed && injected.is_empty() {
        return Ok(space);
    }

    let rebuild_error = |name: &str| {
        Error::InvalidSpace(format!(
            "rebuilding the widened space failed at `{name}`: a name from a valid schema \
             cannot be empty or duplicated, so this is a bug in `widen`, not in the study"
        ))
    };
    let mut specs = Vec::with_capacity(space.len() + injected.len());
    for spec in &space {
        let dist = live_of(spec.name())
            .cloned()
            .unwrap_or_else(|| spec.distribution().clone());
        specs.push(ParamSpec::try_new(spec.name(), dist).map_err(|_| rebuild_error(spec.name()))?);
    }
    for (name, dist) in injected {
        specs.push(ParamSpec::try_new(name, dist.clone()).map_err(|_| rebuild_error(name))?);
    }
    SpaceSchema::try_new(specs).map_err(|_| rebuild_error("<schema>"))
}

#[cfg(test)]
#[path = "tests.rs"]
pub(super) mod tests;
