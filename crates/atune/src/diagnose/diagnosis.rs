use std::collections::BTreeMap;

use atune_core::space::SpacePolicy;
use atune_core::space::{Distribution, GrowthReason, ParamSpec, ParamValue, Side, SpaceSchema};
use atune_core::study::{Study, StudySnapshot, StudyView};
use serde::Serialize;

use crate::auto_sampler::SamplerChoice;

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
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Fix {
    /// What to do, in words, independent of whether a literal CLI line exists.
    pub description: String,
    /// A literal `--param 'name=...'` line, when the fix is one edit away.
    pub param_line: Option<String>,
}

impl Fix {
    /// Creates a recommendation for a custom diagnosis renderer.
    #[must_use]
    pub fn new(description: String, param_line: Option<String>) -> Self {
        Self {
            description,
            param_line,
        }
    }
}

/// Which rule produced a [`Finding`], with that rule's own measurements.
///
/// Embedding the measurement (not just the rule's name) is what makes the
/// `--format json` output a machine-checkable contract rather than prose a
/// script would have to parse (a CI sweep wants `pressure >= 0.5` on a
/// named side, not a sentence to grep). New rule kinds may be added, so Rust
/// callers must account for rules this version does not recognize.
#[non_exhaustive]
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
    /// `auto_sampler_choice` picks a different sampler for the realised shape
    /// when called with an unbounded budget, since the configured budget is
    /// not part of a [`StudyView`].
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
#[non_exhaustive]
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

impl Finding {
    /// Creates a finding for a custom diagnosis renderer or synthetic report.
    #[must_use]
    pub fn new(parameter: Option<String>, message: String, fix: Fix, rule: Rule) -> Self {
        Self {
            parameter,
            message,
            fix,
            rule,
        }
    }
}

/// A rule a diagnosis did not evaluate, and why — so its silence is not read
/// as an all-clear.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Unchecked {
    /// The rule, spelled as [`Rule`]'s `kind` tag: `"SamplerMismatch"`,
    /// `"BudgetStarved"` or `"Inert"`.
    pub kind: &'static str,
    /// Why it was not evaluated, as a sentence fragment a renderer can print
    /// after the kind.
    pub reason: String,
}

impl Unchecked {
    /// Creates a record that a diagnosis rule was not evaluated.
    #[must_use]
    pub fn new(kind: &'static str, reason: String) -> Self {
        Self { kind, reason }
    }
}

/// The result of reading one study.
///
/// Serializes to a stable JSON contract: a
/// nightly CI sweep can fail on a non-empty `findings`, or on
/// `insufficient_data`, without a renderer in the loop. `unchecked` is
/// omitted when every rule ran, so a fully evaluated diagnosis serializes
/// exactly as before the field existed.
#[non_exhaustive]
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
    /// Creates a diagnosis report for a custom renderer or synthetic report.
    #[must_use]
    pub fn new(
        completed: u64,
        insufficient_data: bool,
        findings: Vec<Finding>,
        unchecked: Vec<Unchecked>,
    ) -> Self {
        Self {
            completed,
            insufficient_data,
            findings,
            unchecked,
        }
    }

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
        let (findings, unchecked) = super::rules::run(view, sampler, policy);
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
pub(super) fn trial_count(n: usize) -> u64 {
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
pub(super) fn realised_space(view: &StudyView) -> SpaceSchema {
    let mut latest: BTreeMap<String, Distribution> = BTreeMap::new();
    for trial in view.visible() {
        for (name, dist) in &trial.distributions {
            latest.insert(name.clone(), dist.clone());
        }
    }
    let specs: Vec<ParamSpec> = latest
        .into_iter()
        .filter_map(|(name, dist)| ParamSpec::try_new(name, dist).ok())
        .collect();
    SpaceSchema::try_new(specs).unwrap_or_else(|_| SpaceSchema::new())
}

/// Dispatches band membership for one value, mirroring `growth::pressure`'s
/// own kind check but degrading to "not in band" on a mismatch instead of
/// erroring — this module never fails a whole diagnosis over one
/// unexpectedly-shaped value.
pub(super) fn in_band(dist: &Distribution, side: Side, value: ParamValue) -> bool {
    // Reuses the public `pressure` as a one-value crowding test: a top set of
    // exactly one member is either fully in the band (`1.0`) or not (`0.0`),
    // so this needs no access to `growth`'s private membership helpers.
    atune_core::space::pressure(dist, side, core::slice::from_ref(&value), 1)
        .is_ok_and(|fraction| fraction >= 1.0)
}
