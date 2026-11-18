//! Study snapshots and reporting accessors.

use super::{CachedView, CheckpointOrigin, CheckpointReference, Study};
use crate::checkpoint::{CHECKPOINT_STATE, TrialCheckpoints};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::pareto;
use crate::pareto::constraint::{CONSTRAINT_STATE, TrialConstraints};
use crate::storage::Storage;
use crate::study::{LineageEntry, Recipe, ResourceLedger, StopHandle, StudySnapshot, StudyView};
use crate::trial::{FrozenTrial, TrialDelta, TrialState};
use std::collections::BTreeMap;
use std::sync::MutexGuard;

impl Study {
    /// A fresh snapshot of the study.
    ///
    /// Syncs once — incrementally, from the handle's cursor — and returns the
    /// folded view. This is the read path every convenience method below goes
    /// through, and the one a caller should use too: re-reading the whole
    /// study per question is exactly the chattiness the cursor exists to
    /// kill. When the sampler
    /// [`reads_constraints`](crate::sampler::Sampler::reads_constraints), each
    /// newly synced completed or pruned trial also carries its recorded
    /// constraint values.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study vanished from storage;
    /// [`Error::Storage`] on a backend fault or a poisoned internal lock.
    pub fn view(&self) -> Result<StudyView> {
        let mut guard = self.lock_view()?;
        let mut page = self.storage.sync(self.id, guard.view.cursor())?;
        if self.sampler.reads_constraints() {
            attach_finished_constraints(self.storage.as_ref(), self.id, &mut page.deltas)?;
        }
        guard.apply(page.deltas, page.cursor)?;
        Ok(guard.view.clone())
    }

    /// A canonical hydrated observation of the study.
    ///
    /// Constraints, replicate fans, space policies, and pending terminal
    /// finalizations are read with the trials through one storage snapshot
    /// request. Built-in backends provide one read epoch; compatible custom
    /// backends expose [`crate::storage::SnapshotConsistency::BestEffort`]
    /// through the returned snapshot instead of making an atomicity claim.
    /// Samplers and schedulers continue to use the lighter raw [`view`](Self::view).
    ///
    /// # Errors
    ///
    /// A storage read or side-state decoding error.
    pub fn snapshot(&self) -> Result<StudySnapshot> {
        StudySnapshot::read(self.storage.as_ref(), self.id, &self.config)
    }

    /// The best trial of a single-objective study, if there is one —
    /// **feasibility first**.
    ///
    /// `None` for a multi-objective study, whose honest answer is
    /// [`pareto_front`](Study::pareto_front) — see [`StudyView::best`].
    ///
    /// Like [`pareto_front`](Study::pareto_front) this attaches each visible
    /// trial's recorded constraint values before ranking (storage cannot carry
    /// them on the record), so a trial that violated its constraints never wins
    /// while a feasible one exists, whatever the objectives say. That is the same
    /// relation the Pareto front uses, so the two answers cannot disagree about
    /// feasibility. An unconstrained study is unaffected: with nothing recorded
    /// the ranking is the plain objective comparison it always was.
    ///
    /// # Cost
    ///
    /// A **reporting** call through one storage snapshot request. It is not a
    /// per-suggest path.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus [`Error::Storage`] if a constraint blob
    /// cannot be decoded.
    pub fn best_trial(&self) -> Result<Option<FrozenTrial>> {
        Ok(self.snapshot()?.best_trial().cloned())
    }

    /// This handle's cooperative stop flag; see [`crate::study::StopHandle`].
    ///
    /// Every clone shares the flag, so an objective, a signal handler or a
    /// monitoring thread can stop the search while
    /// [`optimize`](Study::optimize) runs.
    #[must_use]
    pub fn stop_handle(&self) -> StopHandle {
        self.stop.clone()
    }

    /// Whether this handle's [`target_value`](crate::study::StudyBuilder::target_value) is
    /// met by a feasible best trial.
    pub(super) fn target_reached(&self) -> Result<bool> {
        let Some(target) = self.target else {
            return Ok(false);
        };
        let [direction] = *self.config.directions() else {
            return Ok(false);
        };
        let snapshot = self.snapshot()?;
        Ok(snapshot.best_trial().is_some_and(|best| {
            best.declared_constraints().is_none_or(pareto::is_feasible)
                && best
                    .single_objective_value()
                    .is_some_and(|value| !value.is_nan() && !direction.is_better(target, value))
        }))
    }

    /// How many trials the study has, in any state.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn trial_count(&self) -> Result<usize> {
        Ok(self.view()?.len())
    }

    /// The checkpoint references a trial recorded, if any.
    ///
    /// atune stores checkpoint **references**, never bytes
    /// ([population-based
    /// training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)): each entry maps a resource
    /// [`step`](crate::study::ResourceUnit) to an opaque reference string that an
    /// objective wrote through
    /// [`TrialCtx::record_checkpoint`](crate::objective::TrialCtx::record_checkpoint).
    /// `Ok(None)` when the trial recorded none.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn trial_checkpoints(&self, trial: TrialId) -> Result<Option<TrialCheckpoints>> {
        CHECKPOINT_STATE.read(self.storage.as_ref(), self.id, trial)
    }

    /// A trial's most advanced checkpoint reference, if it recorded one.
    ///
    /// This is the reference a [`Fork`](crate::scheduler::Decision::Fork) child
    /// or a resumed trial starts from.
    ///
    /// # Errors
    ///
    /// As [`trial_checkpoints`](Study::trial_checkpoints).
    pub fn latest_checkpoint(&self, trial: TrialId) -> Result<Option<String>> {
        Ok(self
            .latest_checkpoint_at(trial)?
            .map(|(_, reference)| reference))
    }

    // Kept crate-internal so that the public accessor stays reference-only.
    /// A trial's most advanced checkpoint as `(step, reference)`, if it recorded
    /// one.
    ///
    /// The step-preserving sibling of [`latest_checkpoint`](Study::latest_checkpoint):
    /// the study loop needs the *step* as well as the reference so a fork child or
    /// a resumed trial can continue the resource axis from where its predecessor
    /// left off ([`TrialCtx::parent_step`](crate::objective::TrialCtx::parent_step)),
    /// rather than restart it at zero.
    ///
    /// # Errors
    ///
    /// As [`trial_checkpoints`](Study::trial_checkpoints).
    pub(crate) fn latest_checkpoint_at(&self, trial: TrialId) -> Result<Option<(u64, String)>> {
        Ok(self.trial_checkpoints(trial)?.and_then(|checkpoints| {
            checkpoints
                .latest()
                .map(|checkpoint| (checkpoint.step, checkpoint.reference.to_owned()))
        }))
    }

    /// Where a trial starting from `trial`'s checkpoints starts: the
    /// trial-level latest `(step, reference)`, and each fan replicate's own
    /// latest, from one read.
    ///
    /// The replicate map is empty unless `trial` recorded references inside a
    /// multi-seed fan; a replicate without an entry starts from the trial-level
    /// pair.
    ///
    /// # Errors
    ///
    /// As [`trial_checkpoints`](Study::trial_checkpoints).
    pub(crate) fn checkpoint_origin(&self, trial: TrialId) -> Result<CheckpointOrigin> {
        let Some(checkpoints) = self.trial_checkpoints(trial)? else {
            return Ok(CheckpointOrigin {
                latest: None,
                replicates: BTreeMap::new(),
            });
        };
        let latest = checkpoints.latest().map(|checkpoint| CheckpointReference {
            step: checkpoint.step,
            reference: checkpoint.reference.to_owned(),
        });
        let replicates: BTreeMap<u32, (u64, String)> = checkpoints
            .replicates
            .keys()
            .filter_map(|&replicate| {
                checkpoints.latest_for(replicate).map(|checkpoint| {
                    (
                        replicate,
                        (checkpoint.step, checkpoint.reference.to_owned()),
                    )
                })
            })
            .collect();
        Ok(CheckpointOrigin { latest, replicates })
    }

    /// The constraint values a trial recorded, if it recorded any.
    ///
    /// **`≤ 0` is satisfied, `> 0` is violated**
    /// ([`pareto::constraint`](crate::pareto::constraint)). `Ok(None)` when the
    /// trial declared none. Calling
    /// [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)
    /// with an empty list is also undeclared: it is a no-op and creates no
    /// canonical state. An undeclared trial is distinct from a declared trial
    /// whose values are all satisfied.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn trial_constraints(&self, trial: TrialId) -> Result<Option<Vec<f64>>> {
        Ok(CONSTRAINT_STATE
            .read::<TrialConstraints>(self.storage.as_ref(), self.id, trial)?
            .and_then(|constraints| (!constraints.values.is_empty()).then_some(constraints.values)))
    }

    /// The study's **Pareto front**: the non-dominated set of completed trials.
    ///
    /// The multi-objective analogue of [`best_trial`](Study::best_trial), which
    /// correctly answers `None` for a multi-objective study because a front has
    /// no total order ([read the front, not the
    /// best](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)). Trials are returned in
    /// **trial-number order**, so the answer does not depend on completion
    /// order, and a single-objective study gets the (possibly tied) best trials
    /// — the degenerate case, not a special case.
    ///
    /// Ranking is [`constrained_dominates`](crate::pareto::constrained_dominates):
    /// if trials recorded constraint values, a feasible trial outranks an
    /// infeasible one whatever their objectives say, and the front is the
    /// feasible one whenever any trial is feasible.
    ///
    /// # Cost
    ///
    /// This is a **reporting** call through one storage snapshot request, not a
    /// hot path. Ranking itself is `O(M·N²)`.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus [`Error::Storage`] if a constraint blob
    /// cannot be decoded.
    pub fn pareto_front(&self) -> Result<Vec<FrozenTrial>> {
        Ok(self
            .snapshot()?
            .pareto_front()
            .into_iter()
            .cloned()
            .collect())
    }

    /// The **nadir point** of the study's comparable trials: the componentwise
    /// worst objective value observed.
    ///
    /// The conventional default reference for [`hypervolume`](Study::hypervolume)
    /// — see [`nadir_point`](crate::pareto::nadir_point) for why a hypervolume
    /// *history* must nonetheless be measured against one **fixed** reference
    /// rather than a moving nadir. `Ok(None)` when no trial has a comparable
    /// objective vector yet.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn nadir_point(&self) -> Result<Option<Vec<f64>>> {
        Ok(self.snapshot()?.nadir_point())
    }

    /// The **hypervolume** the study's Pareto front covers, bounded by
    /// `reference`.
    ///
    /// The standard scalar quality measure of a multi-objective run: it rewards
    /// a front for converging *and* for spreading out, which no single number
    /// derived from one objective can. Larger is better whatever the directions
    /// are. Only **feasible** front members count.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus everything
    /// [`hypervolume`](crate::pareto::hypervolume) reports — notably
    /// [`Error::InvalidSpace`] above
    /// [`MAX_EXACT_HYPERVOLUME_DIM`](crate::pareto::MAX_EXACT_HYPERVOLUME_DIM)
    /// objectives, where an exact computation would take exponential time and is
    /// refused rather than silently attempted.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        self.snapshot()?.hypervolume(reference)
    }

    /// The study's fork genealogy — the population tree a forking scheduler
    /// (such as [`Pbt`](crate::scheduler::Pbt)) builds.
    ///
    /// Reads one hydrated snapshot and reconstructs, per trial, its parent and
    /// the recovered explore perturbation (the parameter difference from its
    /// parent).
    /// This is the inspectable lineage the design calls the headline PBT
    /// artifact and the tree the GUI renders ([read the
    /// genealogy](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)); the pure
    /// reconstruction is [`fork_lineage`](crate::study::fork_lineage). Entries are
    /// in trial-number order, so the answer does not depend on completion order.
    ///
    /// # Errors
    ///
    /// As [`snapshot`](Study::snapshot).
    pub fn lineage(&self) -> Result<Vec<LineageEntry>> {
        Ok(self.snapshot()?.lineage())
    }

    /// The schedule that produced `leaf`, as a versioned [`Recipe`](crate::study::Recipe).
    ///
    /// Reads one hydrated snapshot and walks from `leaf` back through each
    /// trial's `atune.lineage` record while it inherited a checkpoint: the
    /// segments run from the start of the leaf's training (a root, a fresh
    /// restart, or a child that started without a checkpoint) to the leaf,
    /// each with its full typed configuration, the step range it trained, and
    /// the fork or restart event that began it.
    /// [`Recipe::to_json`](crate::study::Recipe::to_json) is the
    /// deterministic `atune.recipe` version-1 export.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if `leaf` is not in the study; [`Error::Lineage`]
    /// naming the trial when a trial on the path is a fork without an
    /// `atune.lineage` record (written before the record existed) or names a
    /// donor the study does not contain — nothing is inferred from reports;
    /// otherwise as [`snapshot`](Study::snapshot).
    pub fn recipe(&self, leaf: TrialId) -> Result<Recipe> {
        self.snapshot()?.recipe(leaf)
    }

    /// The study's [`ResourceLedger`](crate::study::ResourceLedger): per
    /// trial, the resource it was charged for, the resource its lineage
    /// represents, its training age since initialization or the last restart,
    /// and each stored evaluation stage's replicate count, plus the study
    /// total — the fidelity the budget gate has charged.
    ///
    /// # Errors
    ///
    /// As [`snapshot`](Study::snapshot).
    pub fn resource_ledger(&self) -> Result<ResourceLedger> {
        Ok(self.snapshot()?.resource_ledger())
    }

    /// Locks the view, reporting poisoning as a storage fault.
    pub(super) fn lock_view(&self) -> Result<MutexGuard<'_, CachedView>> {
        self.view
            .lock()
            .map_err(|_| Error::Storage("the study view lock is poisoned".into()))
    }
}

/// Copies each completed or pruned delta's recorded constraint values onto it.
///
/// The ask-time hydration a [`Sampler::reads_constraints`] sampler opts into.
/// A finished trial's constraints are immutable, so hydrating each delta once,
/// as it is synced, keeps the handle's cached view hydrated without re-reading
/// trials it already holds. Running trials have no settled values yet and
/// failed ones carry no objective, so neither is read.
pub(super) fn attach_finished_constraints(
    storage: &dyn Storage,
    study: StudyId,
    deltas: &mut [TrialDelta],
) -> Result<()> {
    for delta in deltas {
        let trial = &mut delta.trial;
        if !matches!(trial.state, TrialState::Complete | TrialState::Pruned) {
            continue;
        }
        if let Some(recorded) =
            CONSTRAINT_STATE.read::<TrialConstraints>(storage, study, trial.id)?
        {
            trial.constraints = recorded.values;
        }
    }
    Ok(())
}
