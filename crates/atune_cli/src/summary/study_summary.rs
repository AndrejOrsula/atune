use atune::space::SpacePolicy;
use atune::storage::{OutboxRecord, SnapshotConsistency};
use atune::study::Direction;
use atune::trial::FrozenTrial;

/// How many trials sit in each life-cycle state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StateCounts {
    /// Trials in any state.
    pub(crate) total: usize,
    /// `Waiting` trials (created, not yet picked up).
    pub(crate) waiting: usize,
    /// `Running` trials (a worker is evaluating them).
    pub(crate) running: usize,
    /// `Paused` trials (suspended by a scheduler).
    pub(crate) paused: usize,
    /// `Complete` trials (finished successfully).
    pub(crate) complete: usize,
    /// `Pruned` trials (stopped early by a scheduler).
    pub(crate) pruned: usize,
    /// `Failed` trials (stopped by an error).
    pub(crate) failed: usize,
}

/// A reduced, render-ready snapshot of a study.
///
/// Built once for `atune report`, and rebuilt each refresh tick for `atune top`
/// (through [`from_reader`](StudySummary::from_reader), which reads the
/// observer's refreshed [`StudySnapshot`] — so a study being written by a
/// concurrent `atune run` simply shows its latest synced state).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StudySummary {
    /// The study name.
    pub(crate) name: String,
    /// The study seed.
    pub(crate) seed: u64,
    /// The objective directions (one, unless multi-objective).
    pub(crate) directions: Vec<Direction>,
    /// The persisted open-search policy used by policy-aware presentation
    /// findings. Synthetic summaries have an empty policy.
    pub(crate) policy: SpacePolicy,
    /// The storage epoch guarantee for this observer snapshot.
    pub(crate) consistency: SnapshotConsistency,
    /// The declared objective names, if any.
    pub(crate) metric_names: Option<Vec<String>>,
    /// What an intermediate `step` counts (the resource-unit label).
    pub(crate) resource_unit: String,
    /// Every trial, ordered by trial number.
    pub(crate) trials: Vec<FrozenTrial>,
    /// The best trial (single-objective only; `None` otherwise or if empty).
    pub(crate) best: Option<FrozenTrial>,
    /// The canonical constrained Pareto front, in deterministic trial-number
    /// order. Empty when no visible trial has a comparable objective vector.
    pub(crate) pareto_front: Vec<FrozenTrial>,
    /// The per-state trial counts.
    pub(crate) counts: StateCounts,
    /// The best-value-so-far curve, as `(trial number, best value)` in trial
    /// order — the optimization history. It is
    /// [`StudyView::incumbent_curve`](atune::study::StudyView::incumbent_curve),
    /// the one curve `atune report`, `atune top` and the GUI draw: it
    /// walks the visible trials
    /// [`StudyView::best`](atune::study::StudyView::best) ranks, so while every
    /// value is finite its last incumbent is the trial `best` names. `best` can
    /// also name an infinite value (an imported `-inf`, say) that the curve
    /// cannot plot and omits. The curve is empty for a multi-objective study.
    pub(crate) history: Vec<(u64, f64)>,
    /// The parameter names, in declaration order when a space is declared, else
    /// the sorted union of every trial's parameter names.
    pub(crate) param_order: Vec<String>,
    /// One pre-rendered line per growth decision, in decision order — the
    /// bound-movement record. Empty for a study with no
    /// open parameter. The policy map comes from the same hydrated snapshot:
    /// exact backends enumerate all persisted slots in that read, while a
    /// `BestEffort` fallback can include only configured or trial-known names.
    pub(crate) growth: Vec<String>,
    /// Terminal finalizations that have not reached the `Done` phase.
    ///
    /// These are deliberately data in a report, never work for the renderer to
    /// process. A writable study load may recover them; an observer only shows
    /// their current phase and acknowledged effect ids.
    pub(crate) pending_finalizations: Vec<OutboxRecord>,
}
