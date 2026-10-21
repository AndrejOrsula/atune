//! Growth measurement and policy vocabulary for [open search
//! spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/):
//! declaration, validation and the growth rule.
//!
//! This module provides the complete open-range vocabulary and engine. It
//! measures evidence (`top_set`, `band`, `pressure`), validates declarations,
//! and replays/applies growth (`GrowthReplay`, [`widen`]) deterministically.
//! The helpers themselves do not sample or persist study state; study
//! orchestration owns policy storage and inserts the resulting live range into
//! the ask path.
//!
//! | Item | Answers |
//! |---|---|
//! | [`top_set`] | which completed trials get a vote on where the optimum is |
//! | [`band`] | what counts as "at the bound" for one distribution |
//! | [`pressure`] | what fraction of the top set sits in that band |
//! | [`Open`] | one parameter's declared growth policy, and its builder |
//! | [`Open::validate`] | whether that declaration is well-formed |
//! | [`SpacePolicy`] | a whole study's growth policy, by parameter name |
//!
//! # Continuous vs. discrete bands
//!
//! A parameter's unit coordinate ([`Distribution::to_unit`]) already folds in
//! log scaling, so [`pressure`] measures a continuous band through it and
//! needs no separate case for `loguniform`. A discrete support (an
//! [`Int`](Distribution::Int), or a stepped [`Float`](Distribution::Float))
//! instead counts grid points exactly, in the parameter's own value domain —
//! see [`band`] for why a fixed unit-coordinate epsilon cannot serve a coarse
//! grid.
//!
//! # The active half
//!
//! [`widen`] and [`widen_with`] are what actually move a bound:
//! [`GrowthReplay`] replays the growth rule — the expansion formulas, the
//! cooldown, the failure veto and the sign barrier — deterministically over
//! a study view, and the ask path interposes the result between space
//! inference and sampling. Persisting a policy, the write-once seed check,
//! the DSL and derive spellings and the `suggest_open_*` methods live with
//! the study handle and its callers; what is *here* is everything that
//! computes, and nothing that stores.
// Design provenance: open spaces — `docs/concepts/search-spaces.md`.

mod measurement;
mod policy;

pub use measurement::{Band, Side, band, pressure, top_set};
pub use policy::{GrowthReason, LimitBound, Open, Sides, SpacePolicy, Spread};

use crate::error::{Error, Result};
use crate::id::TrialNumber;
use crate::pareto::{Point, constraint_front_indices, quality_cmp};
use crate::space::{Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialState};
use measurement::{is_comparable, top_set_size};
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
    fn of(trial: &FrozenTrial) -> Self {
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
    /// [`quality_cmp`].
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
    /// prefix) and triggers a replay reset. Finished states are terminal, so a consumed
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
    /// order, reusing prior decisions. A finished trial arriving **below** the
    /// watermark — a filled gap, a resumed `Paused` trial — resets the
    /// replay to the seed and re-consumes everything: rare
    /// by construction, and what makes `warm == cold` unconditional.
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
            let fresh = Self::new_from(self);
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
    fn new_from(other: &Self) -> Self {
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
        let key = ConfigKey::of(trial);
        let failed = matches!(trial.state, TrialState::Failed);
        for (name, param) in &mut self.params {
            if let Some(value) = trial.params.get(name) {
                for side in [Side::Low, Side::High] {
                    let state = param.side_mut(side);
                    if let Some(band) = state.band
                        && value_in_raw_band(*value, band, side)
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
            let comparable = trial
                .objective_value()
                .is_some_and(|values| is_comparable(values, core::slice::from_ref(&direction)));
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

        // The top set: best quartile of candidates, floor 4, cap 64.
        let constraints: Vec<&[f64]> = self
            .candidates
            .iter()
            .map(|candidate| candidate.constraints.as_slice())
            .collect();
        let mut order = constraint_front_indices(&constraints);
        order.sort_by(|&a, &b| {
            quality_cmp(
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
        order.truncate(top_set_size(order.len()));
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
        let permitted = matches!(
            (param.open.sides(), side),
            (Sides::Both, _) | (Sides::Up, Side::High) | (Sides::Down, Side::Low)
        );
        if !permitted || param.side(side).frozen.is_some() {
            return;
        }
        // Cooldown: 8 completed since this side last moved; a side that
        // never moved counts from trial 0.
        if let Some(moved_at) = param.side(side).last_moved_at
            && self.completed.saturating_sub(moved_at) < 8
        {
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
        let Ok(crowding) = pressure(&param.live, side, &values, top.len()) else {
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
                pressure(&param.live, side, core::slice::from_ref(value), 1)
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
                .is_some_and(|value| value_in_raw_band(*value, band_range, side))
        });

        let completed = self.completed;
        let Some(param) = self.params.get_mut(name) else {
            return false;
        };
        if all_failed && !running_in_band {
            // Roll back: the bound returns to the band's inner edge.
            let rolled = shrink_to(&param.live, side, band_range.0);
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
        match propose(&param.live, side, param.open.factor_value()) {
            Proposal::Grow(live, inner_edge) => {
                // Brake 1: a proposal past the limit lands exactly ON the
                // limit (a limit is attainable) and freezes.
                let limit = match side {
                    Side::Low => param.open.limit_low(),
                    Side::High => param.open.limit_high(),
                };
                let (live, capped) = match clamp_to_limit(&live, side, limit) {
                    Some(clamped) => (clamped, true),
                    None => (live, false),
                };
                let outer_edge = raw_bound(&live, side);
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
            Proposal::AtSignBarrier(live) => {
                let outer_edge = raw_bound(&live, side);
                let inner_edge = raw_bound(&param.live, side);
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
            Proposal::Brake(reason) => {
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

// --------------------------------------------------------- proposal arithmetic

/// The outcome of computing one side's next bound.
#[derive(Debug, Clone, PartialEq)]
enum Proposal {
    /// Grow to this distribution; the second field is the pre-move bound in
    /// raw coordinates (the new band's inner edge).
    Grow(Distribution, f64),
    /// The sign barrier: a linear side reached zero without crossing it — the move
    /// lands exactly at zero and the side freezes.
    AtSignBarrier(Distribution),
    /// Brakes 3–4: the proposal left its own type.
    Brake(GrowthReason),
}

/// The growth formulas with their four `NotRepresentable` clauses as a
/// **pre-check**: no constructor is ever handed a bound to reject, because
/// `validate`, `StateBlob` and the remote wire all trust the invariant that
/// a built distribution's bounds are finite.
#[expect(
    clippy::too_many_lines,
    reason = "one arm per support shape, each carrying its `NotRepresentable` clauses inline"
)]
fn propose(live: &Distribution, side: Side, factor: f64) -> Proposal {
    match *live {
        Distribution::Float {
            low,
            high,
            log: false,
            step,
        } => {
            let span = high - low;
            // Clause 1: a non-finite span (`float(-1e308, 1e308)` is legal).
            if !span.is_finite() || span <= 0.0 {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let mut delta = span * (factor - 1.0);
            if let Some(grid) = step {
                // A whole number of steps, rounded away, at least one.
                delta = (delta / grid).ceil().max(1.0) * grid;
            }
            // Clause 2: the proposed bound must stay finite.
            let proposed = match side {
                Side::Low => low - delta,
                Side::High => high + delta,
            };
            if !delta.is_finite() || !proposed.is_finite() {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            // Sign barrier: a seed on one side of zero clamps at zero. Stepped
            // supports keep their grid, so the clamp snaps to the last
            // whole step above zero instead of exactly zero.
            let crosses_zero = match side {
                Side::Low => low > 0.0 && proposed < 0.0,
                Side::High => high < 0.0 && proposed > 0.0,
            };
            if crosses_zero {
                let clamped = match (side, step) {
                    (Side::Low, None) => Distribution::Float {
                        low: 0.0,
                        high,
                        log: false,
                        step,
                    },
                    (Side::High, None) => Distribution::Float {
                        low,
                        high: 0.0,
                        log: false,
                        step,
                    },
                    (Side::Low, Some(grid)) => {
                        // The nearest grid point at or above zero, measured
                        // from the (unmoving) high anchor-to-be: keep the
                        // grid by stepping down from `low` a whole number
                        // of times without crossing zero.
                        let steps = (low / grid).floor();
                        let new_low = low - steps * grid;
                        Distribution::Float {
                            low: new_low,
                            high,
                            log: false,
                            step,
                        }
                    }
                    (Side::High, Some(grid)) => {
                        let steps = (-high / grid).floor();
                        let new_high = high + steps * grid;
                        Distribution::Float {
                            low,
                            high: new_high,
                            log: false,
                            step,
                        }
                    }
                };
                return Proposal::AtSignBarrier(clamped);
            }
            let grown = match side {
                Side::Low => Distribution::Float {
                    low: proposed,
                    high,
                    log: false,
                    step,
                },
                Side::High => Distribution::Float {
                    low,
                    high: proposed,
                    log: false,
                    step,
                },
            };
            let inner = match side {
                Side::Low => low,
                Side::High => high,
            };
            Proposal::Grow(grown, inner)
        }
        Distribution::Float {
            low,
            high,
            log: true,
            ..
        } => {
            let ratio = high / low;
            if !ratio.is_finite() || ratio <= 1.0 {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let multiplier = ratio_power(ratio, factor - 1.0);
            let proposed = match side {
                Side::Low => low / multiplier,
                Side::High => high * multiplier,
            };
            // Clause 2 (finite) and clause 4 (a log `low` must stay
            // strictly positive and normal — division underflows to +0.0
            // within the permitted cap).
            if !proposed.is_finite() {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            if matches!(side, Side::Low) && !(proposed > 0.0 && proposed.is_normal()) {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let (new_low, new_high, inner) = match side {
                Side::Low => (proposed, high, low),
                Side::High => (low, proposed, high),
            };
            Proposal::Grow(
                Distribution::Float {
                    low: new_low,
                    high: new_high,
                    log: true,
                    step: None,
                },
                inner,
            )
        }
        Distribution::Int {
            low,
            high,
            log: false,
            step,
        } => {
            // Span, delta and bound in `i128`, narrowed checked —
            // `contains` and `normalized` already widen the same way.
            let span = i128::from(high) - i128::from(low);
            let grid = i128::from(step.max(1));
            let delta = if factor.fract() == 0.0 && (2.0..=8.0).contains(&factor) {
                // Exact integer arithmetic for the integral factors, which
                // keeps them platform-exact.
                #[expect(clippy::cast_possible_truncation, reason = "guarded integral in 2..=8")]
                let factor = factor as i128;
                span.saturating_mul(factor - 1)
            } else {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "a span outside f64's window makes the checked narrowing below brake"
                )]
                let raw = (span as f64) * (factor - 1.0);
                if !raw.is_finite() {
                    return Proposal::Brake(GrowthReason::NotRepresentable);
                }
                let Some(delta) = exact_window_i128(raw.ceil()) else {
                    return Proposal::Brake(GrowthReason::NotRepresentable);
                };
                delta
            };
            // Whole steps, rounded away, at least one.
            let steps = (delta + grid - 1).div_euclid(grid).max(1);
            let Some(delta) = steps.checked_mul(grid) else {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            };
            let proposed = match side {
                Side::Low => i128::from(low).checked_sub(delta),
                Side::High => i128::from(high).checked_add(delta),
            };
            // Clause 3: outside `i64` is the brake, not a panic or a wrap.
            let Some(proposed) = proposed.and_then(|wide| i64::try_from(wide).ok()) else {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            };
            let (new_low, new_high, inner) = match side {
                Side::Low => (proposed, high, int_edge(low)),
                Side::High => (low, proposed, int_edge(high)),
            };
            Proposal::Grow(
                Distribution::Int {
                    low: new_low,
                    high: new_high,
                    log: false,
                    step,
                },
                inner,
            )
        }
        Distribution::Int {
            low,
            high,
            log: true,
            ..
        } => {
            // A log int narrows from `f64` by a checked conversion
            // (the last `NotRepresentable` clause; `suggest_cat` spells the idiom).
            let (Some(low_f), Some(high_f)) = (exact_window_f64(low), exact_window_f64(high))
            else {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            };
            let ratio = high_f / low_f;
            if !ratio.is_finite() || ratio <= 1.0 {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let multiplier = ratio_power(ratio, factor - 1.0);
            let proposed = match side {
                Side::Low => (low_f / multiplier).floor(),
                Side::High => (high_f * multiplier).ceil(),
            };
            if matches!(side, Side::Low) && proposed < 1.0 {
                // A log int's low cannot leave the positive integers.
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let Some(mut proposed) = exact_window_int(proposed) else {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            };
            // At least one whole step away from the range.
            proposed = match side {
                Side::Low => proposed.min(low.saturating_sub(1)),
                Side::High => proposed.max(high.saturating_add(1)),
            };
            let (new_low, new_high, inner) = match side {
                Side::Low => (proposed, high, int_edge(low)),
                Side::High => (low, proposed, int_edge(high)),
            };
            Proposal::Grow(
                Distribution::Int {
                    low: new_low,
                    high: new_high,
                    log: true,
                    step: 1,
                },
                inner,
            )
        }
        // Unreachable by policy validation (categoricals cannot grow);
        // braked defensively rather than panicking.
        Distribution::Cat { .. } | Distribution::Bool => {
            Proposal::Brake(GrowthReason::NotRepresentable)
        }
    }
}

/// `ratio^exponent`, as repeated multiplication for the integral exponents
/// `1..=7` (`powf` carries no correctly-rounded guarantee, so the
/// default `factor = 2.0` — exponent 1 — never crosses libm at all).
fn ratio_power(ratio: f64, exponent: f64) -> f64 {
    if exponent.fract() == 0.0 && (1.0..=7.0).contains(&exponent) {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "guarded integral in 1..=7"
        )]
        let times = exponent as u32;
        let mut result = 1.0;
        for _ in 0..times {
            result *= ratio;
        }
        result
    } else {
        ratio.powf(exponent)
    }
}

/// `2^53`, the edge of `f64`'s exact-integer window.
const EXACT_I64_WINDOW: i64 = 1 << 53;

/// `i64 -> f64`, only when exactly representable.
#[expect(clippy::cast_precision_loss, reason = "guarded: |v| <= 2^53")]
fn exact_window_f64(value: i64) -> Option<f64> {
    (value.abs() <= EXACT_I64_WINDOW).then_some(value as f64)
}

/// A finite integral `f64` inside the exact window, as `i64`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "guarded: finite, integral, in window"
)]
fn exact_window_int(value: f64) -> Option<i64> {
    #[expect(clippy::cast_precision_loss, reason = "2^53 is exactly representable")]
    let window = EXACT_I64_WINDOW as f64;
    (value.is_finite() && value.fract() == 0.0 && value.abs() <= window).then_some(value as i64)
}

/// A finite integral `f64` inside the exact window, as `i128`.
fn exact_window_i128(value: f64) -> Option<i128> {
    exact_window_int(value).map(i128::from)
}

/// An `i64` bound as the `f64` the band bookkeeping runs in. Values outside
/// the exact window saturate toward the window edge — band membership near
/// such bounds is already approximate in the trials' own `f64` projections,
/// and the veto only ever *narrows* on top of it.
#[expect(
    clippy::cast_precision_loss,
    reason = "documented saturation at the window edge"
)]
fn int_edge(value: i64) -> f64 {
    value.clamp(-EXACT_I64_WINDOW, EXACT_I64_WINDOW) as f64
}

/// A bound of `dist` on `side`, in raw coordinates.
fn raw_bound(dist: &Distribution, side: Side) -> f64 {
    match (dist, side) {
        (Distribution::Float { low, .. }, Side::Low) => *low,
        (Distribution::Float { high, .. }, Side::High) => *high,
        (Distribution::Int { low, .. }, Side::Low) => int_edge(*low),
        (Distribution::Int { high, .. }, Side::High) => int_edge(*high),
        (Distribution::Cat { .. } | Distribution::Bool, _) => f64::NAN,
    }
}

/// Whether `value` lies in the half-open band `(inner, outer]` (measured
/// away from the range) on `side`.
fn value_in_raw_band(value: ParamValue, band: (f64, f64), side: Side) -> bool {
    let Some(value) = value.as_f64().or_else(|| value.as_i64().map(int_edge)) else {
        return false;
    };
    let (inner, outer) = band;
    match side {
        Side::High => value > inner && value <= outer,
        Side::Low => value >= outer && value < inner,
    }
}

/// Rolls `side` of `live` back to `inner` (the pre-expansion bound, as
/// [`raw_bound`] recorded it).
fn shrink_to(live: &Distribution, side: Side, inner: f64) -> Result<Distribution> {
    let rolled = match (live, side) {
        (
            Distribution::Float {
                high, log, step, ..
            },
            Side::Low,
        ) => Distribution::Float {
            low: inner,
            high: *high,
            log: *log,
            step: *step,
        },
        (Distribution::Float { low, log, step, .. }, Side::High) => Distribution::Float {
            low: *low,
            high: inner,
            log: *log,
            step: *step,
        },
        (
            Distribution::Int {
                high, log, step, ..
            },
            Side::Low,
        ) => Distribution::Int {
            low: exact_window_int(inner).ok_or_else(|| {
                Error::InvalidSpace("a rollback bound left the exact integer window".into())
            })?,
            high: *high,
            log: *log,
            step: *step,
        },
        (Distribution::Int { low, log, step, .. }, Side::High) => Distribution::Int {
            low: *low,
            high: exact_window_int(inner).ok_or_else(|| {
                Error::InvalidSpace("a rollback bound left the exact integer window".into())
            })?,
            log: *log,
            step: *step,
        },
        (Distribution::Cat { .. } | Distribution::Bool, _) => {
            return Err(Error::Unsupported(
                "a categorical or boolean support has no bound to roll back".into(),
            ));
        }
    };
    rolled.validate()?;
    Ok(rolled)
}

/// Clamps a grown distribution's moved bound to `limit`, if it overshot.
/// Returns `Some(clamped)` exactly when clamping happened.
fn clamp_to_limit(grown: &Distribution, side: Side, limit: Option<f64>) -> Option<Distribution> {
    let limit = limit?;
    match (grown, side) {
        (
            Distribution::Float {
                low,
                high,
                log,
                step,
            },
            Side::Low,
        ) if *low < limit => Some(Distribution::Float {
            low: limit,
            high: *high,
            log: *log,
            step: *step,
        }),
        (
            Distribution::Float {
                low,
                high,
                log,
                step,
            },
            Side::High,
        ) if *high > limit => Some(Distribution::Float {
            low: *low,
            high: limit,
            log: *log,
            step: *step,
        }),
        (
            Distribution::Int {
                low,
                high,
                log,
                step,
            },
            Side::Low,
        ) => {
            let floor = exact_window_int(limit.ceil())?;
            (*low < floor).then_some(Distribution::Int {
                low: floor,
                high: *high,
                log: *log,
                step: *step,
            })
        }
        (
            Distribution::Int {
                low,
                high,
                log,
                step,
            },
            Side::High,
        ) => {
            let ceiling = exact_window_int(limit.floor())?;
            (*high > ceiling).then_some(Distribution::Int {
                low: *low,
                high: ceiling,
                log: *log,
                step: *step,
            })
        }
        _ => None,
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
        specs.push(ParamSpec::new(spec.name(), dist).map_err(|_| rebuild_error(spec.name()))?);
    }
    for (name, dist) in injected {
        specs.push(ParamSpec::new(name, dist.clone()).map_err(|_| rebuild_error(name))?);
    }
    SpaceSchema::new(specs).map_err(|_| rebuild_error("<schema>"))
}

#[cfg(test)]
mod tests {
    use super::{GrowthReason, GrowthReplay, Open, Side, SpacePolicy, widen};
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::space::{Distribution, ParamValue};
    use crate::study::{Direction, StudyView};
    use crate::trial::{FrozenTrial, TrialState};

    pub(super) const STUDY: StudyId = StudyId::new(1);

    pub(super) fn view(directions: Vec<Direction>) -> StudyView {
        StudyView::new(STUDY, directions, None)
    }

    pub(super) fn complete(number: u64, values: Vec<f64>) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(1000 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Complete;
        trial.values = Some(values);
        trial
    }

    // ---------------------------------------------------------- the replay

    /// A completed trial recording one open parameter's value.
    fn done(number: u64, objective: f64, name: &str, value: ParamValue) -> FrozenTrial {
        let mut trial = complete(number, vec![objective]);
        trial.params.insert(name, value);
        trial
    }

    /// A failed trial recording one open parameter's value.
    fn failed(number: u64, name: &str, value: ParamValue) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(1000 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Failed;
        trial.params.insert(name, value);
        trial
    }

    /// Sixteen minimizing trials whose four best crowd `x`'s upper bound —
    /// the firing shape, one parameter, `uniform(0, 100, open=up)`.
    fn pressed_view() -> (SpacePolicy, StudyView) {
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..16 {
            let value = if number < 4 { 99.5 } else { 50.0 };
            #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
            view.upsert(done(number, number as f64, "x", ParamValue::F64(value)));
        }
        (policy, view)
    }

    #[test]
    fn a_pressed_bound_grows_by_the_factor_and_widen_reports_it() {
        let (policy, view) = pressed_view();
        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(
            replay.live("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 200.0,
                log: false,
                step: None
            }),
            "span 100 doubles on the pressed side"
        );
        assert_eq!(replay.decisions().len(), 1);
        assert_eq!(replay.decisions()[0].reason, GrowthReason::Crowding);
        assert_eq!(replay.decisions()[0].side, Side::High);

        // widen() carries the live range into a declared schema, in
        // declaration order, and injects nothing that is already there.
        let schema = crate::space::SpaceSchema::new([crate::space::ParamSpec::new(
            "x",
            Distribution::float(0.0, 100.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let widened = widen(&policy, &view, schema).unwrap();
        assert_eq!(
            widened.distribution("x"),
            replay.live("x"),
            "the ask-time space is the replayed live range"
        );
    }

    #[test]
    fn least_violating_prefix_can_drive_growth_before_feasibility() {
        let (policy, mut view) = pressed_view();
        let trials: Vec<FrozenTrial> = view.all().cloned().collect();
        for mut trial in trials {
            trial.constraints = if trial.number.get() < 4 {
                vec![1.0]
            } else {
                vec![2.0]
            };
            view.upsert(trial);
        }

        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(
            replay.live("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 200.0,
                log: false,
                step: None
            }),
            "the least-violating constrained front supplies usable boundary evidence"
        );
    }

    /// Growth uses the same trial-number tie break as [`top_set`]. Equal
    /// violations and reversed objectives must still select the first four
    /// pressed configurations.
    #[test]
    fn replay_equal_infeasible_violations_break_ties_by_trial_number() {
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..16_u64 {
            let value = if number < 4 { 99.5 } else { 50.0 };
            let mut trial = done(
                number,
                f64::from(u32::try_from(15 - number).unwrap()),
                "x",
                ParamValue::F64(value),
            );
            trial.constraints = vec![1.0];
            view.upsert(trial);
        }

        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(
            replay.live("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 200.0,
                log: false,
                step: None
            })
        );
    }

    #[test]
    fn purity_and_stability_hold_and_warm_equals_cold_across_a_gap_fill() {
        let (policy, view) = pressed_view();

        // Purity: same view, same replay.
        let mut a = GrowthReplay::new(&policy, view.directions());
        a.advance(&view);
        let mut b = GrowthReplay::new(&policy, view.directions());
        b.advance(&view);
        assert_eq!(a, b, "same view => same state");

        // Stability + warm==cold: feed the same trials incrementally with a
        // GAP (trial 7 withheld past the watermark, then filled) — the warm
        // replay must reset and land exactly where the cold one does, and
        // the earlier decisions must be a prefix-stable record.
        let mut warm = GrowthReplay::new(&policy, view.directions());
        // Rebuild a view missing trial 7, advance, then fill the gap.
        let mut missing = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for trial in view.all() {
            if trial.number.get() != 7 {
                missing.upsert(trial.clone());
            }
        }
        warm.advance(&missing);
        warm.advance(&view); // the full view: trial 7 arrives below the watermark
        let mut cold = GrowthReplay::new(&policy, view.directions());
        cold.advance(&view);
        assert_eq!(warm, cold, "gap-fill resets and re-lands exactly");
    }

    /// The replay watermark is inclusive, so the largest possible trial number
    /// cannot overflow. A late gap still rebuilds the prefix, while a duplicate
    /// terminal update is consumed once because the view is keyed by number.
    #[test]
    fn replay_handles_max_number_gaps_duplicates_and_rebuilds() {
        fn terminal(number: u64, objective: f64, value: f64) -> FrozenTrial {
            let mut trial =
                FrozenTrial::new(TrialId::new(number), TrialNumber::new(number), STUDY, 0);
            trial.state = TrialState::Complete;
            trial.values = Some(vec![objective]);
            trial.params.insert("x", ParamValue::F64(value));
            trial
        }

        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        view.upsert(terminal(u64::MAX, 1.0, 50.0));
        view.upsert(terminal(2, 2.0, 50.0));

        let mut warm = GrowthReplay::new(&policy, view.directions());
        warm.advance(&view);
        assert_eq!(warm.watermark, Some(u64::MAX));
        assert_eq!(warm.completed, 2);

        // Trial 1 arrives below the inclusive watermark after 2 and MAX were
        // already consumed: this is a genuine sparse-prefix rebuild.
        view.upsert(terminal(1, 3.0, 50.0));
        warm.advance(&view);
        assert_eq!(warm.watermark, Some(u64::MAX));
        assert_eq!(warm.completed, 3);

        // Replacing an already-consumed terminal record must not count it twice.
        view.upsert(terminal(2, 2.0, 50.0));
        warm.advance(&view);
        assert_eq!(warm.completed, 3);
        assert_eq!(warm.consumed, 3);

        // An unfinished trial below the watermark is not a gap; its finish is.
        let mut late = terminal(3, 4.0, 50.0);
        late.state = TrialState::Running;
        view.upsert(late.clone());
        warm.advance(&view);
        assert_eq!((warm.completed, warm.consumed), (3, 3));
        late.state = TrialState::Complete;
        view.upsert(late);
        warm.advance(&view);
        assert_eq!((warm.completed, warm.consumed), (4, 4));

        let mut cold = GrowthReplay::new(&policy, view.directions());
        cold.advance(&view);
        assert_eq!(warm, cold, "a rebuilt warm replay equals a cold replay");
    }

    /// Advancing after every state change, with finishes out of number order,
    /// unfinished (`Waiting`, `Running`, `Paused`) trials below the watermark,
    /// replaced terminal records and late gap fills, lands on exactly the state
    /// a cold replay of the same view reaches at every step.
    #[test]
    fn incremental_replay_equals_a_cold_rebuild_after_interleaved_finishes_and_gap_fills() {
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let value_of = |number: u64| match number {
            0..=5 => 99.5,
            30..=34 => 150.0,
            _ => 50.0,
        };
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..40 {
            let mut trial = FrozenTrial::new(
                TrialId::new(1000 + number),
                TrialNumber::new(number),
                STUDY,
                0,
            );
            trial.state = if number == 12 {
                TrialState::Waiting
            } else {
                TrialState::Running
            };
            trial.params.insert("x", ParamValue::F64(value_of(number)));
            view.upsert(trial);
        }
        let mut warm = GrowthReplay::new(&policy, view.directions());
        let mut check = |view: &StudyView| {
            warm.advance(view);
            let mut cold = GrowthReplay::new(&policy, view.directions());
            cold.advance(view);
            assert_eq!(warm, cold);
            warm.decisions().len()
        };
        check(&view);
        let finish = |number: u64| {
            if (30..=34).contains(&number) {
                failed(number, "x", ParamValue::F64(value_of(number)))
            } else {
                #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
                done(
                    number,
                    number as f64,
                    "x",
                    ParamValue::F64(value_of(number)),
                )
            }
        };
        for step in 0..40_u64 {
            let number = (step * 17) % 40;
            if number == 12 {
                continue;
            }
            if step == 5 {
                let mut paused = view.get(TrialNumber::new(3)).unwrap().clone();
                paused.state = TrialState::Paused;
                view.upsert(paused);
                check(&view);
            }
            view.upsert(finish(number));
            check(&view);
            view.upsert(finish(number));
            check(&view);
        }
        view.upsert(finish(12));
        let decisions = check(&view);
        assert!(decisions > 0, "the pressed bound grew at least once");
    }

    #[test]
    fn the_no_growth_case_returns_the_input_schema_untouched() {
        // Interior optimum: nothing fires, and widen answers with the very
        // same schema value.
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..20 {
            #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
            view.upsert(done(number, number as f64, "x", ParamValue::F64(50.0)));
        }
        let schema = crate::space::SpaceSchema::new([crate::space::ParamSpec::new(
            "x",
            Distribution::float(0.0, 100.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let widened = widen(&policy, &view, schema.clone()).unwrap();
        assert_eq!(widened, schema, "no decision, no rebuild");
    }

    #[test]
    fn a_define_by_run_policy_is_injected_into_an_empty_space() {
        let (policy, view) = pressed_view();
        let widened = widen(&policy, &view, crate::space::SpaceSchema::empty()).unwrap();
        assert_eq!(
            widened.distribution("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 200.0,
                log: false,
                step: None
            }),
            "the policy is a partial declared space, injected live"
        );
    }

    #[test]
    fn an_all_failed_band_rolls_back_and_freezes() {
        let (policy, view) = pressed_view();
        let mut grown = view;
        // Three distinct configurations in the added band (100, 200], every
        // one failed; enough completions after them to pass the cooldown.
        for (offset, value) in [(16, 150.0), (17, 160.0), (18, 170.0)] {
            grown.upsert(failed(offset, "x", ParamValue::F64(value)));
        }
        for number in 19..29 {
            #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
            grown.upsert(done(
                number,
                40.0 + number as f64,
                "x",
                ParamValue::F64(60.0),
            ));
        }
        let mut replay = GrowthReplay::new(&policy, grown.directions());
        replay.advance(&grown);
        assert_eq!(
            replay.braked("x", Side::High),
            Some(GrowthReason::VetoRolledBack),
            "three all-failed configurations give the range back"
        );
        assert_eq!(
            replay.live("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 100.0,
                log: false,
                step: None
            }),
            "the bound returned to the band's inner edge"
        );

        // Advanced one finish at a time, the replay lands on the same state.
        let (_, mut incremental) = pressed_view();
        let mut warm = GrowthReplay::new(&policy, incremental.directions());
        warm.advance(&incremental);
        for trial in grown.all().filter(|trial| trial.number.get() >= 16) {
            incremental.upsert(trial.clone());
            warm.advance(&incremental);
        }
        assert_eq!(warm, replay);
    }

    #[test]
    fn stepped_growth_keeps_every_recorded_grid_point_supported() {
        // Grid closure: int_step(0, 10, 3) supports {0, 3, 6, 9};
        // growth by whole steps keeps each supported after the move.
        let seed = Distribution::int_step(0, 10, 3).unwrap();
        let policy = SpacePolicy::new()
            .insert("k", Open::new(seed.clone()))
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..16 {
            let value = if number < 4 { 9 } else { 3 };
            #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
            view.upsert(done(number, number as f64, "k", ParamValue::I64(value)));
        }
        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        let live = replay.live("k").expect("k is open").clone();
        assert_ne!(live, seed, "the pressed grid grew");
        for point in [0_i64, 3, 6, 9] {
            assert!(
                live.contains(&ParamValue::I64(point)),
                "{point} fell out of support after growth: {live:?}"
            );
        }
    }

    #[test]
    fn a_limit_is_attainable_and_freezes_at_the_ceiling() {
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up().limit(..=150.0))
            .unwrap();
        let (_, view) = pressed_view();
        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(
            replay.live("x").and_then(|live| match live {
                Distribution::Float { high, .. } => Some(*high),
                _ => None,
            }),
            Some(150.0),
            "the overshooting proposal lands exactly on the limit"
        );
        assert_eq!(
            replay.braked("x", Side::High),
            Some(GrowthReason::LimitReached)
        );
    }
}
