use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::storage::{Cursor, MemStorage, ParamWrite, Scope, StateBlob, Storage, SyncPage};
use crate::study::StudyConfig;
use crate::trial::{TrialState, TrialTemplate};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// The suite's own tests: a battery that cannot fail is worthless, so each
// headline invariant is re-checked against a backend that deliberately
// violates exactly that one invariant, and the check must panic.

#[cfg(test)]
use crate::attrs::UserAttrs;
use crate::storage::conformance;
#[cfg(test)]
use crate::trial::FrozenTrial;
#[cfg(test)]
use crate::trial::TrialRecord;
#[cfg(test)]
use core::slice;
use std::any::Any;
use std::thread;

/// Asserts that `check` rejects a backend carrying `defect`, and returns the
/// panic payload the joined thread captured.
///
/// Only the fact that it panicked is asserted here; [`must_reject_naming`]
/// also asserts what the report says.
fn must_reject(
    defect: Defect,
    check: fn(&dyn Fn() -> Box<dyn Storage>),
    check_name: &str,
) -> Box<dyn Any + Send> {
    let factory = move || Box::new(BrokenStorage::new(defect)) as Box<dyn Storage>;
    let outcome = thread::spawn(move || check(&factory)).join();
    let Err(payload) = outcome else {
        panic!("{check_name} passed against a backend that {defect:?} — the check does not bite");
    };
    payload
}

/// Asserts that `check` rejects a backend carrying `defect`, and that its
/// report names `invariant` — so the check fails for the defect it is meant to
/// catch, not for an unrelated reason.
fn must_reject_naming(
    defect: Defect,
    check: fn(&dyn Fn() -> Box<dyn Storage>),
    check_name: &str,
    invariant: &str,
) {
    let payload = must_reject(defect, check, check_name);
    expect_report_names(payload.as_ref(), check_name, invariant);
}

/// Asserts that a check's panic `payload` names both `check_name` and
/// `invariant`.
fn expect_report_names(payload: &(dyn Any + Send), check_name: &str, invariant: &str) {
    let report = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .unwrap_or_default();
    assert!(
        report.contains(check_name) && report.contains(invariant),
        "{check_name} failed for another reason than `{invariant}`:\n{report}"
    );
}

#[test]
fn every_headline_invariant_is_actually_enforced() {
    must_reject(
        Defect::SkipsATrialNumber,
        conformance::check_contiguous_trial_numbers,
        "check_contiguous_trial_numbers",
    );
    must_reject(
        Defect::ReportsALostRaceAsAnError,
        conformance::check_lost_transitions_are_ok_false,
        "check_lost_transitions_are_ok_false",
    );
    must_reject(
        Defect::LetsFinishedTrialsBeWritten,
        conformance::check_finished_trials_are_immutable,
        "check_finished_trials_are_immutable",
    );
    must_reject(
        Defect::SkipsTheCompatibilityGate,
        conformance::check_distribution_compatibility_gate,
        "check_distribution_compatibility_gate",
    );
    must_reject(
        Defect::WritesParamsOneByOne,
        conformance::check_write_params_is_atomic,
        "check_write_params_is_atomic",
    );
    must_reject(
        Defect::IgnoresARepeatedReportStep,
        conformance::check_intermediate_values_are_ordered_and_keyed_by_step,
        "check_intermediate_values_are_ordered_and_keyed_by_step",
    );
    must_reject(
        Defect::IgnoresTheSyncCursor,
        conformance::check_sync_returns_deltas_after_the_cursor,
        "check_sync_returns_deltas_after_the_cursor",
    );
    must_reject(
        Defect::MovesTheCursorBackwards,
        conformance::check_sync_at_head_is_empty_and_idempotent,
        "check_sync_at_head_is_empty_and_idempotent",
    );
    must_reject(
        Defect::InventsItsOwnHeartbeatTime,
        conformance::check_heartbeat_records_the_supplied_timestamp,
        "check_heartbeat_records_the_supplied_timestamp",
    );
    must_reject(
        Defect::DropsTheTemplate,
        conformance::check_create_trial_honours_the_template,
        "check_create_trial_honours_the_template",
    );
    must_reject(
        Defect::SwallowsTheErrorText,
        conformance::check_error_text_survives_onto_a_failed_trial,
        "check_error_text_survives_onto_a_failed_trial",
    );
    must_reject(
        Defect::LosesDeltasWhenPaging,
        conformance::check_sync_limited_pages_fold_to_one_full_sync,
        "check_sync_limited_pages_fold_to_one_full_sync",
    );
    must_reject(
        Defect::ClaimsMoreOnAFullPage,
        conformance::check_sync_limited_pages_fold_to_one_full_sync,
        "check_sync_limited_pages_fold_to_one_full_sync",
    );
    must_reject(
        Defect::MisreportsTheSyncHead,
        conformance::check_sync_head_is_the_full_sync_cursor,
        "check_sync_head_is_the_full_sync_cursor",
    );
    must_reject_naming(
        Defect::ReEmitsARefusedTransition,
        conformance::check_refused_writes_leave_sync_at_the_head,
        "check_refused_writes_leave_sync_at_the_head",
        "a refused or lost write leaves no delta for a sync at the head",
    );
}

/// An unsabotaged [`BrokenStorage`] leaves a sync at the head alone, so the
/// rejection of [`Defect::ReEmitsARefusedTransition`] above is caused by that
/// defect alone.
#[test]
fn an_unsabotaged_wrapper_leaves_sync_at_the_head() {
    conformance::check_refused_writes_leave_sync_at_the_head(
        &(|| Box::new(BrokenStorage::new(Defect::Nothing)) as Box<dyn Storage>),
    );
}

/// The reference backend must, of course, still pass everything.
#[test]
fn the_reference_backend_passes_the_whole_suite() {
    super::run_all(&(|| Box::new(MemStorage::new()) as Box<dyn Storage>));
}

/// The factory type the location checks take.
type Location = Box<dyn Fn() -> Box<dyn Storage>>;

/// A location whose handles share one [`MemStorage`], each sabotaged by
/// `defect`.
fn shared_location(defect: Defect) -> Location {
    let shared = Arc::new(MemStorage::new());
    Box::new(move || Box::new(BrokenStorage::on(Arc::clone(&shared), defect)) as Box<dyn Storage>)
}

/// A location that keeps nothing: every handle opens a fresh, empty store, as
/// a backend whose acknowledged writes never reach its file would.
fn amnesiac_location() -> Location {
    Box::new(|| Box::new(MemStorage::new()) as Box<dyn Storage>)
}

/// Asserts that the location check `check` panics against `location`, and
/// that its report names `invariant` — so the check fails for the defect it is
/// meant to catch, not for an unrelated reason.
fn must_reject_location(
    location: fn() -> Location,
    check: fn(&dyn Fn() -> Location),
    check_name: &str,
    invariant: &str,
) {
    let outcome = thread::spawn(move || check(&location)).join();
    let Err(payload) = outcome else {
        panic!("{check_name} passed against a defective location — the check does not bite");
    };
    expect_report_names(payload.as_ref(), check_name, invariant);
}

/// Locations whose handles share one correct store pass every location check
/// that does not need the catalog capability (which [`BrokenStorage`] lacks),
/// so the rejections below are caused by their defects alone.
#[test]
fn a_correct_shared_location_passes_the_location_checks() {
    let location = || shared_location(Defect::Nothing);
    conformance::check_committed_state_survives_reopen(&location);
    conformance::check_refused_writes_leave_nothing_after_reopen(&location);
    conformance::check_two_handles_see_each_others_commits(&location);
    conformance::check_handles_number_trials_race_free(&location);
    conformance::check_exactly_one_handle_wins_a_transition(&location);
}

#[test]
fn every_location_invariant_is_actually_enforced() {
    must_reject_location(
        amnesiac_location,
        conformance::check_committed_state_survives_reopen,
        "check_committed_state_survives_reopen",
        "a handle on the location must read the study's configuration",
    );
    must_reject_location(
        || shared_location(Defect::WritesParamsOneByOne),
        conformance::check_refused_writes_leave_nothing_after_reopen,
        "check_refused_writes_leave_nothing_after_reopen",
        "a reopened handle observes the study exactly as it was before the refused",
    );
    must_reject_location(
        amnesiac_location,
        conformance::check_two_handles_see_each_others_commits,
        "check_two_handles_see_each_others_commits",
        "a second handle must read a study the first one created",
    );
    must_reject_location(
        || shared_location(Defect::SkipsATrialNumber),
        conformance::check_handles_number_trials_race_free,
        "check_handles_number_trials_race_free",
        "handles creating trials at once observe every number exactly once",
    );
    must_reject_location(
        amnesiac_location,
        conformance::check_study_catalog_create_if_empty_is_atomic_across_handles,
        "check_study_catalog_create_if_empty_is_atomic_across_handles",
        "exactly one handle creates the study",
    );
    must_reject_location(
        || shared_location(Defect::ReportsALostRaceAsAnError),
        conformance::check_exactly_one_handle_wins_a_transition,
        "check_exactly_one_handle_wins_a_transition",
        "a contended transition is Ok(true) or Ok(false), never an error",
    );
}

#[test]
fn locator_rejects_a_backend_without_the_catalog_capability() {
    let storage = BrokenStorage::new(Defect::SkipsATrialNumber);
    let locator = crate::study::StudyLocator::new(&storage);
    assert!(matches!(
        locator.find_by_name("anything"),
        Err(Error::Unsupported(_))
    ));
}

/// One deliberately broken invariant, for the suite's own tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Defect {
    /// Sabotages nothing: the correct shared location the location checks are
    /// calibrated against.
    Nothing,
    /// Leaves a gap in the per-study trial numbering.
    SkipsATrialNumber,
    /// Turns a lost `try_transition` race into an error.
    ReportsALostRaceAsAnError,
    /// Pretends a write to a finished trial succeeded.
    LetsFinishedTrialsBeWritten,
    /// Accepts an incompatible distribution for an existing name.
    SkipsTheCompatibilityGate,
    /// Applies a parameter batch entry by entry, so a failure leaves debris.
    WritesParamsOneByOne,
    /// Drops a report whose step was already seen instead of overwriting it.
    IgnoresARepeatedReportStep,
    /// Returns the whole study from every `sync`, cursor or no cursor.
    IgnoresTheSyncCursor,
    /// Hands back a cursor that moves backwards.
    MovesTheCursorBackwards,
    /// Substitutes a timestamp of its own for the caller's.
    InventsItsOwnHeartbeatTime,
    /// Creates the trial but throws the [`TrialTemplate`] away.
    DropsTheTemplate,
    /// Accepts `set_error` and records nothing.
    SwallowsTheErrorText,
    /// Truncates a bounded sync to the page but returns the *head* cursor, so
    /// every delta it left out is silently skipped.
    LosesDeltasWhenPaging,
    /// Marks an exactly full page as truncated, so the caller always comes
    /// back for an empty page that the bound never cut off.
    ClaimsMoreOnAFullPage,
    /// Bumps an unfinished trial's sync sequence when a transition on it is
    /// lost or refused, so a reader at the head is handed the untouched trial
    /// again.
    ReEmitsARefusedTransition,
    /// Reports a sync head behind the feed, as a backend that forgot to
    /// override `sync_head` with its own study head might.
    MisreportsTheSyncHead,
}

/// A [`MemStorage`](crate::storage::MemStorage) with exactly one invariant
/// sabotaged, used to prove the checks above are not decorative.
#[cfg(test)]
#[derive(Debug)]
struct BrokenStorage {
    inner: Arc<MemStorage>,
    defect: Defect,
    creations: AtomicU64,
}

#[cfg(test)]
impl BrokenStorage {
    fn new(defect: Defect) -> Self {
        Self::on(Arc::new(MemStorage::new()), defect)
    }

    /// Bumps `trial`'s sync sequence without changing it, unless it is
    /// finished: an empty batch is a write that alters nothing else.
    fn touch_unfinished(&self, trial: TrialId) -> Result<()> {
        if self.inner.get_trial(trial)?.state.is_finished() {
            return Ok(());
        }
        self.inner.write_params(trial, &[])
    }

    /// One more handle on `inner`, which other handles may share.
    fn on(inner: Arc<MemStorage>, defect: Defect) -> Self {
        Self {
            inner,
            defect,
            creations: AtomicU64::new(0),
        }
    }
}

#[cfg(test)]
impl Storage for BrokenStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        self.inner.study_user_attrs(study)
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        self.inner.set_study_user_attr(study, key, value)
    }

    fn set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        self.inner.set_trial_user_attr(trial, key, value)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        if self.defect == Defect::SkipsATrialNumber {
            let nth = self.creations.fetch_add(1, Ordering::SeqCst);
            if nth == 3 {
                // Burn a number: the caller never sees this one.
                self.inner.create_trial(study, None)?;
            }
        }
        if self.defect == Defect::DropsTheTemplate {
            // The exact shape of a backend that forgets enqueued trials and
            // fork lineage: everything else about creation is correct.
            return self.inner.create_trial(study, None);
        }
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        let outcome = self.inner.try_transition(trial, from, to);
        if self.defect == Defect::ReEmitsARefusedTransition
            && !outcome.as_ref().is_ok_and(|won| *won)
        {
            self.touch_unfinished(trial)?;
        }
        let outcome = outcome?;
        if !outcome && self.defect == Defect::ReportsALostRaceAsAnError {
            return Err(Error::LostRace);
        }
        Ok(outcome)
    }

    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        match self.defect {
            Defect::WritesParamsOneByOne => {
                for entry in batch {
                    self.inner.write_params(trial, slice::from_ref(entry))?;
                }
                Ok(())
            }
            Defect::SkipsTheCompatibilityGate | Defect::LetsFinishedTrialsBeWritten => {
                match self.inner.write_params(trial, batch) {
                    Err(Error::Incompatible { .. } | Error::Conflict(_)) => Ok(()),
                    other => other,
                }
            }
            _ => self.inner.write_params(trial, batch),
        }
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        if self.defect == Defect::IgnoresARepeatedReportStep
            && let Ok(frozen) = self.inner.get_trial(trial)
            && frozen.intermediates.iter().any(|seen| seen.step == step)
        {
            return Ok(());
        }
        match self.inner.report(trial, step, values) {
            Err(Error::Conflict(_)) if self.defect == Defect::LetsFinishedTrialsBeWritten => Ok(()),
            other => other,
        }
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        match self.inner.set_values(trial, values) {
            Err(Error::Conflict(_)) if self.defect == Defect::LetsFinishedTrialsBeWritten => Ok(()),
            other => other,
        }
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        if self.defect == Defect::SwallowsTheErrorText {
            // Reports success, records nothing — the failure mode that loses
            // the most interesting data a tuning run produces.
            return self.inner.get_trial(trial).map(|_| ());
        }
        match self.inner.set_error(trial, message) {
            Err(Error::Conflict(_)) if self.defect == Defect::LetsFinishedTrialsBeWritten => Ok(()),
            other => other,
        }
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        let stamp = if self.defect == Defect::InventsItsOwnHeartbeatTime {
            now_millis.wrapping_add(1)
        } else {
            now_millis
        };
        match self.inner.heartbeat(trial, stamp) {
            Err(Error::Conflict(_)) if self.defect == Defect::LetsFinishedTrialsBeWritten => Ok(()),
            other => other,
        }
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        match self.defect {
            Defect::IgnoresTheSyncCursor => self.inner.sync(study, Cursor::BEGIN),
            Defect::MovesTheCursorBackwards => {
                let page = self.inner.sync(study, cursor)?;
                Ok(SyncPage {
                    cursor: Cursor::BEGIN,
                    ..page
                })
            }
            _ => self.inner.sync(study, cursor),
        }
    }

    fn sync_head(&self, study: StudyId) -> Result<Cursor> {
        if self.defect == Defect::MisreportsTheSyncHead {
            self.inner.sync_head(study)?;
            return Ok(Cursor::BEGIN);
        }
        self.inner.sync_head(study)
    }

    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        if self.defect == Defect::LosesDeltasWhenPaging {
            return sync_limited_loses_deltas(self.inner.as_ref(), study, cursor, max_trials);
        }
        let mut page = self.inner.sync_limited(study, cursor, max_trials)?;
        if self.defect == Defect::ClaimsMoreOnAFullPage
            && max_trials != 0
            && page.deltas.len() == max_trials
            && !page.more
        {
            page.more = true;
            page.cursor = page
                .deltas
                .last()
                .map_or(cursor, |delta| Cursor::new(delta.seq));
        }
        Ok(page)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

fn sync_limited_loses_deltas(
    inner: &dyn Storage,
    study: StudyId,
    cursor: Cursor,
    max_trials: usize,
) -> Result<SyncPage> {
    let SyncPage {
        mut deltas,
        cursor: next,
        ..
    } = inner.sync(study, cursor)?;
    let more = max_trials != 0 && deltas.len() > max_trials;
    if more {
        deltas.truncate(max_trials);
    }
    // The defect: the cursor covers changes this page never handed out.
    Ok(SyncPage {
        deltas,
        cursor: next,
        more,
    })
}
