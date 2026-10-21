//! `atune doctor`'s advisory engine for [open search
//! spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/).
//!
//! [`Diagnosis::compute`] reads a finished or in-progress study and reports
//! findings a user can act on. **Nothing here samples, mutates or persists
//! anything** — every rule is a pure function of a [`StudyView`], plus, for
//! two rules, the sampler the study is actually configured with (a fact the
//! view itself cannot carry — see [`Diagnosis::compute`]'s own
//! documentation). A caller with a [`SpacePolicy`] can use
//! [`Diagnosis::compute_with_policy`] (or [`Diagnosis::compute_snapshot`]) to
//! include the policy-aware growth finding; the policy-free [`Diagnosis::compute`] entry
//! point deliberately evaluates only the general findings.
//!
//! | Rule | Fires when | Fix |
//! |---|---|---|
//! | [`Rule::BoundaryPressure`] | a bound is crowded — the growth rule's own band/pressure test, eagerly (no warmup/cooldown/freeze — see below) | widen that bound |
//! | [`Rule::ScaleMismatch`] | the top set fits the other scale far better | flip `linear`/`log` (never automated) |
//! | [`Rule::Inert`] | PED-ANOVA importance is below [`INERT_THRESHOLD`] on every objective, over at least [`MIN_TRIALS_FOR_INERT`] completed trials | fix it to a good trial's value |
//! | [`Rule::Interior`] | no boundary pressure, and the top set is concentrated in one factor-of-2 window | narrow to the observed window |
//! | [`Rule::GrowthStopped`] | a policy-open side stopped, and replay identifies the brake | inspect the brake or raise its limit |
//! | [`Rule::SamplerMismatch`] | `auto_sampler_choice` disagrees with the configured sampler | switch samplers |
//! | [`Rule::BudgetStarved`] | fewer completed trials than the configured sampler wants | more trials, or fewer parameters |
//!
//! Below [`MIN_TRIALS_TO_DIAGNOSE`] completed trials, [`Diagnosis::compute`]
//! reports [`Diagnosis::insufficient_data`] rather than guessing from noise —
//! a tool whose first output on a 3-trial study is a page of confident advice
//! would teach users to ignore it.
//!
//! Above it, a rule that still could not be evaluated is listed in
//! [`Diagnosis::unchecked`] with its reason — the two sampler rules without a
//! configured sampler, [`Rule::Inert`] below its own trial floor — so an empty
//! [`Diagnosis::findings`] is an all-clear only when `unchecked` is empty too.
//!
//! # Policy-aware diagnosis
//!
//! `GrowthStopped` needs a policy to identify the brake (and, for a rolled-back
//! side, the ceiling it discovered). [`Diagnosis::compute`] supplies an empty
//! policy and therefore stays policy-free; the native doctor supplies the
//! persisted policy through [`Diagnosis::compute_snapshot`], so native doctor,
//! report, and GUI surfaces can report `GrowthStopped` and suppress
//! [`Rule::BoundaryPressure`] on a braked side. Direct raw-view callers and
//! synthetic fixtures without persisted policy use the policy-free entry point.
//!
//! The growth vocabulary and replay engine live in `atune_core`; this module
//! consumes their decisions while keeping diagnosis read-only.

use std::collections::BTreeMap;

use atune_core::space::SpacePolicy;
use atune_core::space::{
    Distribution, GrowthReason, ParamSpec, ParamValue, Side, SpaceSchema, pressure,
};
use atune_core::study::{Study, StudySnapshot, StudyView};
use serde::Serialize;

use crate::auto_sampler::SamplerChoice;

mod rules;

/// Below this many completed trials, [`Diagnosis::compute`] reports
/// [`Diagnosis::insufficient_data`] and emits no findings at all.
pub const MIN_TRIALS_TO_DIAGNOSE: u64 = 8;

/// [`Rule::Inert`]'s trial floor: below this many completed trials, an
/// importance estimate is noise, and calling a parameter useless on that
/// basis is the worst false positive this module can produce.
pub const MIN_TRIALS_FOR_INERT: u64 = 32;

/// [`Rule::Inert`]'s importance floor: a PED-ANOVA importance below this, on
/// every objective, is indistinguishable from a parameter that does not
/// matter.
pub const INERT_THRESHOLD: f64 = 0.01;

/// A recommendation the user can act on.
///
/// `description` always stands on its own; `param_line` additionally gives a
/// literal, paste-ready CLI line when the fix is expressible that way. Some
/// fixes ([`Rule::BudgetStarved`], and [`Rule::SamplerMismatch`] since this
/// module cannot confirm the CLI's current sampler-flag spelling) are prose
/// only, so `param_line` is `None` for those, not a guessed string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Fix {
    /// What to do, in words, independent of whether a literal CLI line exists.
    pub description: String,
    /// A literal `--param 'name=...'` line, when the fix is one edit away.
    pub param_line: Option<String>,
}

/// Which rule produced a [`Finding`], with that rule's own measurements.
///
/// Embedding the measurement (not just the rule's name) is what makes the
/// `--format json` output a machine-checkable contract rather than prose a
/// script would have to parse (a CI sweep wants `pressure >= 0.5` on a
/// named side, not a sentence to grep).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind")]
pub enum Rule {
    /// A bound is crowded: `pressure` on `side` is at least `0.5`, and — for
    /// a single-objective study — the best trial sits in that band.
    /// Never fires for a pinned parameter (`low == high`): upstream band
    /// membership answers "in band" on *both* sides for one, which would
    /// otherwise draw two self-contradicting findings for the same
    /// parameter — including, in a loop worth naming, for a parameter the
    /// module's own `Inert` fix just pinned.
    ///
    /// # Freeze suppression
    ///
    /// This rule must stay silent on a frozen or rolled-back
    /// side, so it does not contradict `GrowthStopped`. The policy-aware
    /// replay supplies that state; an empty policy has no braked sides.
    BoundaryPressure {
        /// Which bound is crowded.
        side: Side,
        /// The measured crowding fraction (`pressure`), in `[0, 1]`.
        pressure: f64,
    },
    /// A policy-open side stopped growing — which brake fired.
    ///
    /// Reachable only on a study with a declared policy; reconstructed by
    /// replaying the growth rule with the same
    /// [`GrowthReplay`](atune_core::space::GrowthReplay) the live ask path
    /// uses, so the diagnosis and the study can never disagree about why a
    /// side stopped.
    GrowthStopped {
        /// Which bound stopped.
        side: Side,
        /// The brake that stopped it.
        reason: GrowthReason,
    },
    /// The top set fits the other scale far better than this one.
    ScaleMismatch {
        /// `true` for linear-to-log; `false` for log-to-linear.
        to_log: bool,
    },
    /// PED-ANOVA importance is below [`INERT_THRESHOLD`] on every objective.
    Inert {
        /// The largest (least-inert) per-objective importance found, so a
        /// multi-objective study's report names the closest call.
        importance: f64,
    },
    /// No boundary pressure, and the top set is concentrated inside one
    /// factor-of-2 window — the same window [`Rule::ScaleMismatch`] uses.
    Interior {
        /// The window's low end, in the parameter's own value domain.
        low: ParamValue,
        /// The window's high end, in the parameter's own value domain.
        high: ParamValue,
    },
    /// `auto_sampler_choice` on the study's realised shape and budget picks a
    /// different sampler than the one it is configured with.
    SamplerMismatch {
        /// The study's configured sampler, as its `SamplerChoice` name.
        configured: String,
        /// What `auto_sampler_choice` would pick instead.
        suggested: String,
    },
    /// Fewer completed trials than the configured sampler wants before its
    /// model is trustworthy.
    BudgetStarved {
        /// How many trials have completed.
        completed: u64,
        /// How many the configured sampler wants.
        needed: u64,
    },
}

/// One piece of advice: which rule fired, on which parameter (if any), why,
/// and what to do about it.
///
/// A finding is advice, never a fact the study proved — see each [`Rule`]
/// variant's own firing condition for exactly when it is warranted.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Finding {
    /// The parameter this finding is about. `None` for a study-level finding
    /// ([`Rule::SamplerMismatch`], [`Rule::BudgetStarved`]).
    pub parameter: Option<String>,
    /// Human-readable evidence — the "why" a renderer shows under the
    /// headline.
    pub message: String,
    /// What the user can do about it.
    pub fix: Fix,
    /// The rule that fired, with its own measurements.
    pub rule: Rule,
}

/// A rule a diagnosis did not evaluate, and why — so its silence is not read
/// as an all-clear.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Unchecked {
    /// The rule, spelled as [`Rule`]'s `kind` tag: `"SamplerMismatch"`,
    /// `"BudgetStarved"` or `"Inert"`.
    pub kind: &'static str,
    /// Why it was not evaluated, as a sentence fragment a renderer can print
    /// after the kind.
    pub reason: String,
}

/// The result of reading one study.
///
/// Serializes to a stable JSON contract: a
/// nightly CI sweep can fail on a non-empty `findings`, or on
/// `insufficient_data`, without a renderer in the loop. `unchecked` is
/// omitted when every rule ran, so a fully evaluated diagnosis serializes
/// exactly as before the field existed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Diagnosis {
    /// How many trials had completed when this diagnosis was computed.
    pub completed: u64,
    /// `true` when <code>completed < [MIN_TRIALS_TO_DIAGNOSE]</code>, in which case
    /// `findings` is always empty because no rule was even evaluated —
    /// distinct from a study with plenty of trials and genuinely nothing to
    /// report.
    pub insufficient_data: bool,
    /// Zero or more findings, in a fixed but unspecified order (grouped by
    /// rule, not by parameter). Empty either because there is not enough data
    /// yet ([`Diagnosis::insufficient_data`]) or because nothing fired.
    pub findings: Vec<Finding>,
    /// The rules that were not evaluated although the study cleared
    /// [`MIN_TRIALS_TO_DIAGNOSE`], in rule order. Always empty with
    /// [`Diagnosis::insufficient_data`], which already says no rule ran.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unchecked: Vec<Unchecked>,
}

impl Diagnosis {
    /// Reads `view` and reports.
    ///
    /// `sampler` is the study's actually-configured sampler, named as the
    /// [`SamplerChoice`] `auto_sampler_choice` would have picked it as — the
    /// one fact [`Rule::SamplerMismatch`] and [`Rule::BudgetStarved`] need
    /// that a [`StudyView`] cannot carry (it has no method that returns a
    /// sampler, and never will: a sampler is a runtime object, not
    /// study-recorded data). Pass `None` when the caller does not know it —
    /// an imported study, or a sampler `SamplerChoice` cannot name (`Dehb`,
    /// `Carbs`, or a third-party [`Sampler`](atune_core::sampler::Sampler));
    /// both rules simply do not fire rather than guessing.
    ///
    /// The sampler comparison is independent of growth policy; the
    /// policy-aware sampler selection receives its policy at the rule call
    /// site. This keeps the raw view API useful for callers that do not have
    /// storage-backed policy data.
    #[must_use]
    pub fn compute(view: &StudyView, sampler: Option<SamplerChoice>) -> Self {
        Self::compute_with_policy(view, sampler, &SpacePolicy::new())
    }

    /// Computes a diagnosis from a canonical, hydrated study observation.
    ///
    /// The raw [`compute`](Self::compute) and [`compute_with_policy`](Self::compute_with_policy)
    /// entry points remain available for callers that already own a
    /// [`StudyView`]. A snapshot carries persisted constraints, replicate fans,
    /// and the declared growth policy alongside the view, so all study-owned
    /// findings use one population and one policy read.
    #[must_use]
    pub fn compute_snapshot(snapshot: &StudySnapshot, sampler: Option<SamplerChoice>) -> Self {
        Self::compute_with_policy(snapshot.view(), sampler, snapshot.policies())
    }

    /// Takes one canonical snapshot from `study` and computes its diagnosis.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the snapshot cannot be read.
    pub fn compute_study(
        study: &Study,
        sampler: Option<SamplerChoice>,
    ) -> atune_core::error::Result<Self> {
        let snapshot = study.snapshot()?;
        Ok(Self::compute_snapshot(&snapshot, sampler))
    }

    /// [`compute`](Diagnosis::compute), with the study's declared growth
    /// policy — what makes `GrowthStopped` reachable and lets
    /// `BoundaryPressure` stand down on a braked side. `atune
    /// doctor` loads the per-parameter slots and passes them here; a caller
    /// without policy data passes the empty policy and gets only the
    /// policy-free findings.
    #[must_use]
    pub fn compute_with_policy(
        view: &StudyView,
        sampler: Option<SamplerChoice>,
        policy: &SpacePolicy,
    ) -> Self {
        let completed = trial_count(view.completed().count());
        if completed < MIN_TRIALS_TO_DIAGNOSE {
            return Self {
                completed,
                insufficient_data: true,
                findings: Vec::new(),
                unchecked: Vec::new(),
            };
        }
        let (findings, unchecked) = rules::run(view, sampler, policy);
        Self {
            completed,
            insufficient_data: false,
            findings,
            unchecked,
        }
    }
}

/// A trial count, from a slice/iterator length. Saturates rather than
/// panicking on a `usize` wider than `u64` (unreachable on any real platform,
/// but an unchecked cast is forbidden regardless).
fn trial_count(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// The realised search space: the union of every parameter any
/// visible trial recorded, each one's range taken from the highest-numbered
/// visible trial that carries it — the two rules `atune doctor` needs in
/// place of the ask-time space the active path gets for free, so this works
/// unchanged on a define-by-run study or one with no declared space at all
/// (an imported Optuna journal).
///
/// [`StudyView::visible`] is trial-number ordered, so a later trial's entry
/// simply overwrites an earlier one for the same name — no explicit trial-
/// number comparison needed. Declared in **name order** (this schema is
/// synthesized, not user-authored, so there is no original declaration order
/// to preserve; name order is simply a deterministic, reproducible choice).
fn realised_space(view: &StudyView) -> SpaceSchema {
    let mut latest: BTreeMap<String, Distribution> = BTreeMap::new();
    for trial in view.visible() {
        for (name, dist) in &trial.distributions {
            latest.insert(name.clone(), dist.clone());
        }
    }
    let specs: Vec<ParamSpec> = latest
        .into_iter()
        .filter_map(|(name, dist)| ParamSpec::new(name, dist).ok())
        .collect();
    SpaceSchema::new(specs).unwrap_or_else(|_| SpaceSchema::empty())
}

/// Dispatches band membership for one value, mirroring `growth::pressure`'s
/// own kind check but degrading to "not in band" on a mismatch instead of
/// erroring — this module never fails a whole diagnosis over one
/// unexpectedly-shaped value.
fn in_band(dist: &Distribution, side: Side, value: ParamValue) -> bool {
    // Reuses the public `pressure` as a one-value crowding test: a top set of
    // exactly one member is either fully in the band (`1.0`) or not (`0.0`),
    // so this needs no access to `growth`'s private membership helpers.
    pressure(dist, side, core::slice::from_ref(&value), 1).is_ok_and(|fraction| fraction >= 1.0)
}

#[cfg(test)]
mod tests;
