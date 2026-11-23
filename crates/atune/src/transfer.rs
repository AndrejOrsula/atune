//! Transfer / warm-start: seed a fresh study from a prior study's history.
//!
//! A new study starts cold — its history is empty, so a history-reading sampler
//! ([`Tpe`](crate::sampler::Tpe), the feature-gated `GpEi`/`Cmaes`/`Carbs`, …)
//! spends its first trials exploring blind. **Warm-start** carries a related
//! prior study's *already-evaluated* configurations across so the new study's
//! sampler models them from trial zero.
//!
//! # No new sampler seam is needed
//!
//! Every view-reading sampler recomputes its model from
//! [`StudyView::completed`](crate::study::StudyView) on each `ask`, so
//! warm-start is just **writing the prior's completed trials into the new
//! study's storage as completed trials**. This is deliberately *not*
//! [`Study::enqueue`](crate::study::Study::enqueue): an enqueued config is one
//! the loop **re-evaluates**, spending budget and recomputing the objective;
//! warm-start injects the already-known value as finished history and runs
//! nothing.
//!
//! # The write-path
//!
//! [`seed_study`] never re-samples a source configuration. It stages and
//! validates one complete source trial, then reconstructs it through the
//! destination's atomic lifecycle capability: reserve → claim → fenced
//! parameter/report writes → terminal completion with its initial outbox
//! intent. A failed reconstruction is durably terminalized as `Failed` before
//! its backend error is returned, so a retry cannot mistake an in-flight
//! destination record for committed history.
//!
//! # The transfer lease
//!
//! A transfer claims each reconstructed trial as worker `0`
//! (`WorkerId::new(0)`) with a zero heartbeat and never renews the lease: the
//! claim lives only for the few lifecycle calls that rebuild one trial, and no
//! objective runs under it. Worker `0` is also the default worker identity of
//! the study builder and the journal and `SQLite` options. Sharing the number
//! grants nothing: every fenced write must present the claim's owner token
//! (trial, worker *and* epoch), which only the transfer holds.
//!
//! A process that dies between the claim and the terminal write therefore
//! leaves one `Running` destination trial owned by worker `0` whose heartbeat
//! never advances. Only stale fail-over repairs it:
//! [`fail_over_stale`](atune_core::storage::fail_over_stale) recovers it like
//! any abandoned lease. A [`FailoverPolicy`](atune_core::storage::FailoverPolicy)
//! sees the same unchanged lease on two sweeps at least its grace apart (or on
//! the first sweep under
//! [exclusive ownership](atune_core::storage::FailoverPolicy::with_exclusive_owner))
//! and moves the trial to `Failed`, so it never becomes warm history. With
//! [requeue](atune_core::storage::FailoverPolicy::with_requeue) on, its
//! configuration comes back as a `Waiting` trial that the study **evaluates**,
//! like any requeued configuration; leave requeue off where the destination
//! should hold only history. Conversely, a sweeper whose grace is
//! shorter than one trial's reconstruction can fail a live transfer claim; the
//! transfer's next fenced write is then rejected and the transfer aborts with
//! an error rather than committing the trial.
//!
//! # What is carried, and what is skipped
//!
//! - **Only `Complete` trials.** The source is
//!   [`StudyView::completed`](crate::study::StudyView), which excludes
//!   `Running`/`Failed`/`Waiting` **and `Pruned`**. A pruned trial's
//!   "objective" is a partial-curve proxy, not a value the configuration ever
//!   actually achieved, so injecting it as *completed* history would teach the
//!   new sampler a number that never happened; pruned trials are therefore not
//!   seeded.
//! - **Stable order.** Trials are seeded in prior-trial-**number** order
//!   (`completed()` iterates the view's number-keyed `BTreeMap`), so the seeded
//!   study is replayable and seeding twice yields identical storage state.
//! - **Faithful values.** Each trial's parameters, the distribution each was
//!   drawn from, its intermediate curve and its final objective vector are
//!   carried verbatim; nothing is re-derived.
//! - **Graceful on a space mismatch.** The destination's declared space is not
//!   re-imposed here — a prior trial's own recorded distributions are written,
//!   and the study-wide compatibility gate accepts numeric bound drift. A
//!   prior trial whose objective **arity**, recorded parameter data, or
//!   destination compatibility is rejected with [`Error::Incompatible`], is
//!   counted as incompatible, and is not counted as committed. Every other
//!   error aborts the transfer.

use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, WorkerId};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FencedMutation, FencedMutationRequest,
    FinalizationIntent, ParamWrite, ReservationOutcome, ReserveAndCreateRequest, Storage,
    TerminalOutcome, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
};
use atune_core::study::StudyView;
use atune_core::trial::{FrozenTrial, Intermediate};
use core::result;
use std::collections::BTreeSet;
use std::fmt::{Display, Formatter};
use std::{error, fmt};

/// The outcome counters for one warm-start transfer.
//
// `parsed` counts complete source trials inspected. `attempted` counts staged
// compatible trials for which a destination reservation was requested.
// `committed` counts trials whose atomic terminal+outbox operation succeeded.
// `incompatible` is the only non-error skip class. `failed` counts a
// reconstruction that hit a non-incompatible error before the transfer
// aborted.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransferReport {
    /// Complete source trials parsed from the source view.
    pub parsed: usize,
    /// Compatible source trials for which destination reconstruction began.
    pub attempted: usize,
    /// Trials durably completed in the destination.
    pub committed: usize,
    /// Trials skipped because of a typed semantic incompatibility.
    pub incompatible: usize,
    /// Trials that hit a non-incompatible failure before transfer abort.
    pub failed: usize,
}

impl TransferReport {
    /// The number of committed trials, under the original warm-start wording.
    #[must_use]
    pub const fn seeded(self) -> usize {
        self.committed
    }

    /// The number of skipped trials, under the original warm-start wording.
    #[must_use]
    pub const fn skipped(self) -> usize {
        self.incompatible
    }

    /// Compatibility alias for callers that called the old return value a
    /// trial count.
    #[must_use]
    pub const fn count(self) -> usize {
        self.committed
    }
}

/// Compatibility alias for code that names the result after seeding.
pub type SeedReport = TransferReport;

/// A warm-start transfer that stopped on an error, with the exact counters it
/// had reached.
///
/// [`seed_study_detailed`] returns this for every error, so the counters
/// incremented before the failing trial (including the attempt that hit an
/// [`Error::LostRace`]) reach the caller beside the unchanged typed error.
/// Retry decisions stay with the error: [`is_retryable`](Self::is_retryable)
/// answers exactly as [`Error::is_retryable`] does.
///
/// Converting into [`Error`] gives the error [`seed_study_with_report`]
/// returns: a failure before any source trial was inspected and
/// [`Error::LostRace`] stay as they are, and any other error becomes an
/// [`Error::Storage`] message that spells out the counters.
#[non_exhaustive]
#[derive(Debug)]
#[must_use]
pub struct TransferError {
    /// The error that stopped the transfer, unchanged.
    pub error: Error,
    /// The counters when the transfer stopped. `failed` is zero exactly when
    /// the error came before any source trial was inspected.
    pub report: TransferReport,
}

impl TransferError {
    /// Whether retrying the transfer can succeed, as [`Error::is_retryable`].
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        self.error.is_retryable()
    }

    /// An error raised before any source trial was inspected.
    fn unstarted(error: Error) -> Self {
        Self {
            error,
            report: TransferReport::default(),
        }
    }
}

impl Display for TransferError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let report = self.report;
        write!(
            f,
            "warm-start transfer aborted with {}; report parsed={} attempted={} committed={} incompatible={} failed={}",
            self.error,
            report.parsed,
            report.attempted,
            report.committed,
            report.incompatible,
            report.failed,
        )
    }
}

impl error::Error for TransferError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        Some(&self.error)
    }
}

impl From<TransferError> for Error {
    fn from(aborted: TransferError) -> Self {
        if aborted.report.failed == 0 || matches!(aborted.error, Self::LostRace) {
            // A failure before the first trial carries no counters, and the
            // typed race signal stays retryable; it is still an error, never
            // a skip.
            return aborted.error;
        }
        Self::Storage(aborted.to_string())
    }
}

/// The worker identity of a transfer's short-lived lifecycle lease.
///
/// Worker `0` is shared with other default identities; the claim's owner token
/// (trial, worker and epoch) is what fences the lease. A crash mid-trial
/// leaves a `Running` trial under this worker that only stale fail-over
/// recovers (see the [module docs](self#the-transfer-lease)).
const TRANSFER_WORKER: WorkerId = WorkerId::new(0);
/// Transfers do not evaluate a trial, so their initial heartbeat is the
/// deterministic zero timestamp accepted by every backend, and they never
/// renew it: a stale-owner sweep proves staleness by two unchanged
/// observations, never by this timestamp.
const TRANSFER_HEARTBEAT_MILLIS: u64 = 0;

#[derive(Debug)]
struct StagedTrial {
    params: Vec<ParamWrite>,
    intermediates: Vec<Intermediate>,
    values: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeedOutcome {
    Committed,
    Incompatible,
}

/// Seeds `into`'s study `into_study` from the `Complete` trials of `prior`'s
/// study `prior_study`, and returns how many trials were committed.
///
/// Call this **before** running the new study's loop: the seeded trials take
/// contiguous trial numbers when the destination is fresh and no attempt
/// fails. Failed attempts remain terminal records and a later retry receives
/// the next number; successful history still becomes visible before the first
/// new `ask`.
///
/// Both handles use the [`Storage`] read seam, so this is testable against an
/// in-memory backend and works across backends: the prior can be a journal, a
/// `SQLite` database or a remote server (open it with
/// [`open_storage`](crate::open_storage), or use [`seed_from_spec`]) while the
/// destination is any storage the new study runs on.
///
/// See the [module docs](self) for exactly what is carried and what is skipped.
///
/// # Errors
///
/// [`Error::NotFound`](crate::Error) if either study does not exist, and any
/// backend fault from reading the prior ([`sync`](crate::storage::Storage)) or
/// any destination lifecycle operation. A destination without the lifecycle
/// capability returns [`Error::Unsupported`]
/// rather than falling back to raw partial CRUD. A prior trial that merely
/// cannot be represented in the destination is skipped only when the typed
/// error is [`Error::Incompatible`].
pub fn seed_study(
    prior: &dyn Storage,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> Result<usize> {
    Ok(seed_study_with_report(prior, prior_study, into, into_study)?.committed)
}

/// Seeds a study and returns exact parsing, attempt, commit, incompatibility
/// and failure counters.
//
// This is the report-bearing form of [`seed_study`]. The old function remains
// a count-returning compatibility wrapper; callers that need migration
// accounting should use this function (or [`seed_study_report`]).
///
/// # Errors
///
/// Returns the same source, lifecycle-capability, incompatibility and backend
/// errors as [`seed_study`]. Non-incompatible destination failures abort after
/// cleanup; their exact counters are included in the returned storage error,
/// except [`Error::LostRace`], which is returned bare so it stays retryable.
/// [`seed_study_detailed`] returns the counters beside every error, the race
/// included.
pub fn seed_study_with_report(
    prior: &dyn Storage,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> Result<TransferReport> {
    seed_study_detailed(prior, prior_study, into, into_study).map_err(Error::from)
}

/// Seeds a study and returns its counters on success **and** on error.
///
/// The same transfer as [`seed_study_with_report`]; only the error differs. A
/// [`TransferError`] keeps the stopping error exactly as the source or
/// destination raised it, typed and unwrapped, beside the counters reached
/// before it. A destination [`Error::LostRace`] therefore arrives with the
/// attempt that lost it already counted in `attempted` and `failed`, and the
/// trials committed before it in `committed`.
///
/// # Errors
///
/// A [`TransferError`] carrying any error [`seed_study_with_report`] can
/// return, before its counters are folded into a storage message.
pub fn seed_study_detailed(
    prior: &dyn Storage,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> result::Result<TransferReport, TransferError> {
    // Build a read view of the prior study, exactly as `StudyBuilder::load`
    // does: config for the directions/space, then a full sync from the start.
    let prior_cfg = prior
        .study_config(prior_study)
        .map_err(TransferError::unstarted)?;
    let mut view = StudyView::new(
        prior_study,
        prior_cfg.directions().to_vec(),
        prior_cfg.space().cloned(),
    );
    let page = prior
        .sync(prior_study, Cursor::BEGIN)
        .map_err(TransferError::unstarted)?;
    view.apply(page.deltas, page.cursor)
        .map_err(TransferError::unstarted)?;

    // The destination's objective arity: a prior whose objective vector is a
    // different width is not a compatible warm-start source, trial by trial.
    let into_arity = into
        .study_config(into_study)
        .map_err(TransferError::unstarted)?
        .directions()
        .len();
    let lifecycle = into.trial_lifecycle().ok_or_else(|| {
        TransferError::unstarted(Error::Unsupported(
            "warm-start transfer requires trial lifecycle capability".into(),
        ))
    })?;

    let mut report = TransferReport::default();
    // `completed()` yields `Complete` trials in trial-number order (the view's
    // `all` is a `BTreeMap` keyed by number), so the write order is stable and
    // the seeded study is replayable.
    for trial in view.completed() {
        report.parsed += 1;
        if let Err(error) =
            process_transfer_trial(trial, into_arity, lifecycle, into_study, &mut report)
        {
            report.failed += 1;
            return Err(TransferError { error, report });
        }
    }
    Ok(report)
}

fn process_transfer_trial(
    trial: &FrozenTrial,
    into_arity: usize,
    lifecycle: &dyn TrialLifecycleStorage,
    into_study: StudyId,
    report: &mut TransferReport,
) -> Result<()> {
    let staged = match stage_trial(trial, into_arity) {
        Ok(staged) => staged,
        Err(error) if is_incompatible(&error) => {
            report.incompatible += 1;
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    report.attempted += 1;
    match seed_one(lifecycle, into_study, staged)? {
        SeedOutcome::Committed => report.committed += 1,
        SeedOutcome::Incompatible => report.incompatible += 1,
    }
    Ok(())
}

/// Alias for callers that prefer the noun before the operation.
///
/// # Errors
///
/// Returns the same errors as [`seed_study_with_report`].
pub fn seed_study_report(
    prior: &dyn Storage,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> Result<TransferReport> {
    seed_study_with_report(prior, prior_study, into, into_study)
}

/// Opens a prior storage from a spec string and seeds `into` from it.
///
/// The convenience over [`seed_study`] for the common case where the prior
/// lives in a file: `prior_spec` is any [`open_storage`](crate::open_storage)
/// spec (`":memory:"`, a `*.atj` journal, a `*.db` database, an
/// `atune://host:port` server). `prior_study` names the study within it. A
/// caller enforcing a single-study policy can resolve that identity with
/// [`StudyLocator::find_only`](crate::study::StudyLocator::find_only). Storage
/// IDs are backend-assigned and must not be guessed.
///
/// # Errors
///
/// Whatever [`open_storage`](crate::open_storage) raises for a bad or
/// unsupported spec, plus everything [`seed_study`] can return.
pub fn seed_from_spec(
    prior_spec: &str,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> Result<usize> {
    Ok(seed_from_spec_with_report(prior_spec, prior_study, into, into_study)?.committed)
}

/// Opens a prior storage from a spec and returns exact transfer counters.
///
/// # Errors
///
/// Returns errors from opening the source storage and the same transfer errors
/// as [`seed_study_with_report`].
pub fn seed_from_spec_with_report(
    prior_spec: &str,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> Result<TransferReport> {
    let prior = crate::open_storage(prior_spec)?;
    seed_study_with_report(prior.as_ref(), prior_study, into, into_study)
}

/// Alias for [`seed_from_spec_with_report`].
///
/// # Errors
///
/// Returns the same errors as [`seed_from_spec_with_report`].
pub fn seed_from_spec_report(
    prior_spec: &str,
    prior_study: StudyId,
    into: &dyn Storage,
    into_study: StudyId,
) -> Result<TransferReport> {
    seed_from_spec_with_report(prior_spec, prior_study, into, into_study)
}

/// Fully validates one complete source trial before touching the destination.
fn stage_trial(trial: &FrozenTrial, into_arity: usize) -> Result<StagedTrial> {
    let values = trial.objective_value().ok_or_else(|| {
        incompatible(
            "<objective>",
            "complete trial has no final objective values",
        )
    })?;
    if values.len() != into_arity {
        return Err(incompatible(
            "<objective>",
            format!(
                "source has {} objective value(s), destination declares {into_arity}",
                values.len()
            ),
        ));
    }

    if trial.params.len() != trial.distributions.len() {
        return Err(incompatible(
            "<parameters>",
            "source parameter and distribution records do not have the same entries",
        ));
    }

    let mut params = Vec::with_capacity(trial.params.len());
    for (name, value) in &trial.params {
        let Some(distribution) = trial.distributions.get(name) else {
            return Err(incompatible(
                name,
                "source parameter has no recorded distribution",
            ));
        };
        if let Err(error) = distribution.validate() {
            return Err(incompatible(
                name,
                format!("source distribution is invalid: {error}"),
            ));
        }
        if !distribution.contains(value) {
            return Err(incompatible(
                name,
                "source value is outside its recorded distribution",
            ));
        }
        params.push(ParamWrite {
            name: name.clone(),
            distribution: distribution.clone(),
            value: *value,
        });
    }

    // Storage reports are keyed by step. Reject malformed duplicate source
    // entries before reserve; accepting them would silently change the curve.
    let mut seen_steps = BTreeSet::new();
    for Intermediate { step, .. } in &trial.intermediates {
        if !seen_steps.insert(*step) {
            return Err(incompatible(
                "<intermediates>",
                format!("source contains duplicate report step {step}"),
            ));
        }
    }

    Ok(StagedTrial {
        params,
        intermediates: trial.intermediates.clone(),
        values: values.to_vec(),
    })
}

fn incompatible(param: impl Into<String>, reason: impl Into<String>) -> Error {
    Error::Incompatible {
        param: param.into(),
        reason: reason.into(),
    }
}

fn is_incompatible(error: &Error) -> bool {
    matches!(error, Error::Incompatible { .. })
}

/// Writes one staged completed prior trial through the lifecycle capability.
fn seed_one(
    lifecycle: &dyn TrialLifecycleStorage,
    into_study: StudyId,
    staged: StagedTrial,
) -> Result<SeedOutcome> {
    let Some(reservation) = reserve_transfer_trial(lifecycle, into_study)? else {
        return Ok(SeedOutcome::Incompatible);
    };
    let token = match claim_transfer_trial(lifecycle, reservation, staged.params) {
        Ok(token) => token,
        Err(error) => return abort_reservation(lifecycle, reservation, error),
    };
    for Intermediate { step, values } in staged.intermediates {
        if let Err(error) = lifecycle.fenced_mutate(FencedMutationRequest::new(
            token,
            FencedMutation::Report { step, values },
        )) {
            return abort_claim(lifecycle, token, error);
        }
    }
    commit_transfer_trial(lifecycle, token, staged.values)
}

fn reserve_transfer_trial(
    lifecycle: &dyn TrialLifecycleStorage,
    into_study: StudyId,
) -> Result<Option<TrialReservation>> {
    match lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(into_study, None)) {
        Ok(ReservationOutcome::Created(reservation)) => Ok(Some(reservation)),
        Ok(ReservationOutcome::Exhausted) => Err(Error::Storage(
            "warm-start destination lifecycle budget is exhausted".into(),
        )),
        Err(error) if is_incompatible(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

fn claim_transfer_trial(
    lifecycle: &dyn TrialLifecycleStorage,
    reservation: TrialReservation,
    params: Vec<ParamWrite>,
) -> Result<TrialOwnerToken> {
    lifecycle.claim(
        ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            TRANSFER_WORKER,
            TRANSFER_HEARTBEAT_MILLIS,
        )
        .with_params(params),
    )
}

fn commit_transfer_trial(
    lifecycle: &dyn TrialLifecycleStorage,
    token: TrialOwnerToken,
    values: Vec<f64>,
) -> Result<SeedOutcome> {
    match lifecycle.terminal_with_intent(
        TerminalRequest::new(token, TerminalOutcome::Complete(values)),
        FinalizationIntent::default(),
    ) {
        Ok(_) => Ok(SeedOutcome::Committed),
        Err(error) => abort_claim(lifecycle, token, error),
    }
}

fn abort_reservation(
    lifecycle: &dyn TrialLifecycleStorage,
    reservation: TrialReservation,
    error: Error,
) -> Result<SeedOutcome> {
    match lifecycle.abandon(AbandonRequest::new(
        reservation,
        format!("warm-start claim failed: {error}"),
    )) {
        Ok(true) => classify_aborted(error),
        Ok(false) => Err(Error::LostRace),
        Err(cleanup) => Err(cleanup_error(&error, &cleanup)),
    }
}

fn abort_claim(
    lifecycle: &dyn TrialLifecycleStorage,
    token: TrialOwnerToken,
    error: Error,
) -> Result<SeedOutcome> {
    let reason = format!("warm-start reconstruction failed: {error}");
    match lifecycle.terminal_with_intent(
        TerminalRequest::new(token, TerminalOutcome::Failed(reason)),
        FinalizationIntent::default(),
    ) {
        Ok(_) => classify_aborted(error),
        Err(cleanup) => Err(cleanup_error(&error, &cleanup)),
    }
}

fn classify_aborted(error: Error) -> Result<SeedOutcome> {
    if is_incompatible(&error) {
        Ok(SeedOutcome::Incompatible)
    } else {
        Err(error)
    }
}

fn cleanup_error(original: &Error, cleanup: &Error) -> Error {
    Error::Storage(format!(
        "warm-start failed with {original}; cleanup failed with {cleanup}"
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

    use super::TransferReport;
    use atune_core::error::{Error, Result};
    use atune_core::id::{StudyId, TrialId, WorkerId};
    use atune_core::space::{Distribution, ParamValue, Scale};
    use atune_core::storage::{
        AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutation,
        FencedMutationRequest, FinalizationIntent, LeaseObservation, MemStorage, OutboxKey,
        ParamWrite, RenewRequest, ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob,
        Storage, SyncPage, TerminalOutcome, TerminalRequest, TrialLifecycleStorage,
        TrialOwnerToken,
    };
    use atune_core::study::{Direction, Study, StudyConfig, StudyView};
    use atune_core::trial::{FrozenTrial, Intermediate, TrialRecord, TrialState, TrialTemplate};

    /// Builds a prior study with `values` completed trials, each carrying one
    /// float parameter `x` (drawn from `[0, 1]`) and one objective value.
    fn prior_with(storage: &dyn Storage, name: &str, points: &[(f64, f64)]) -> StudyId {
        let study = storage
            .create_study(StudyConfig::new(name).with_seed(7))
            .unwrap();
        let dist = Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, None).unwrap();
        for (x, y) in points {
            let id = storage.create_trial(study, None).unwrap().id;
            storage
                .write_params(
                    id,
                    &[ParamWrite {
                        name: "x".to_owned(),
                        distribution: dist.clone(),
                        value: ParamValue::F64(*x),
                    }],
                )
                .unwrap();
            storage.set_values(id, &[*y]).unwrap();
            assert!(
                storage
                    .try_transition(id, TrialState::Waiting, TrialState::Running)
                    .unwrap()
            );
            assert!(
                storage
                    .try_transition(id, TrialState::Running, TrialState::Complete)
                    .unwrap()
            );
        }
        study
    }

    fn prior_with_curve(storage: &dyn Storage) -> StudyId {
        let study = storage
            .create_study(StudyConfig::new("prior-curve").with_seed(7))
            .unwrap();
        let dist = Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, None).unwrap();
        let id = storage.create_trial(study, None).unwrap().id;
        storage
            .write_params(
                id,
                &[ParamWrite {
                    name: "x".to_owned(),
                    distribution: dist,
                    value: ParamValue::F64(0.4),
                }],
            )
            .unwrap();
        storage.report(id, 1, &[0.9]).unwrap();
        storage.report(id, 2, &[0.5]).unwrap();
        storage.set_values(id, &[0.3]).unwrap();
        assert!(
            storage
                .try_transition(id, TrialState::Waiting, TrialState::Running)
                .unwrap()
        );
        assert!(
            storage
                .try_transition(id, TrialState::Running, TrialState::Complete)
                .unwrap()
        );
        study
    }

    /// A fresh single-objective destination study in a fresh backend.
    fn fresh_dest() -> (MemStorage, StudyId) {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("dest")).unwrap();
        (storage, study)
    }

    /// A completed view over `storage`'s study `id`.
    fn view_of(storage: &dyn Storage, id: StudyId) -> StudyView {
        let cfg = storage.study_config(id).unwrap();
        let mut view = StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        let page = storage.sync(id, Cursor::BEGIN).unwrap();
        view.apply(page.deltas, page.cursor).unwrap();
        view
    }

    fn states_of(storage: &dyn Storage, study: StudyId) -> Vec<TrialState> {
        storage
            .sync(study, Cursor::BEGIN)
            .unwrap()
            .deltas
            .into_iter()
            .map(|delta| delta.trial.state)
            .collect()
    }

    const FAULT_NONE: u8 = 0;
    const FAULT_RESERVE: u8 = 1;
    const FAULT_CLAIM: u8 = 2;
    const FAULT_REPORT_0: u8 = 3;
    const FAULT_REPORT_1: u8 = 4;
    const FAULT_TERMINAL: u8 = 5;
    const FAULT_RESERVE_INCOMPATIBLE: u8 = 6;

    /// A one-shot fault injector for the lifecycle mutation sequence. The
    /// inner memory backend remains the oracle for all validation and durable
    /// state, so the test exercises the real capability boundary.
    struct FaultStorage {
        inner: MemStorage,
        fault: AtomicU8,
        report_calls: AtomicUsize,
        /// Claims that pass through before an armed claim fault may fire.
        claims_before_fault: AtomicUsize,
        abandon_race: bool,
    }

    impl FaultStorage {
        fn new(fault: u8) -> Self {
            Self {
                inner: MemStorage::new(),
                fault: AtomicU8::new(fault),
                report_calls: AtomicUsize::new(0),
                claims_before_fault: AtomicUsize::new(0),
                abandon_race: false,
            }
        }

        fn new_with_abandon_race(fault: u8) -> Self {
            Self {
                abandon_race: true,
                ..Self::new(fault)
            }
        }

        /// Loses the reservation cleanup race at the claim after `claims`
        /// successful ones, so earlier trials commit first.
        fn new_with_abandon_race_after(claims: usize) -> Self {
            Self {
                claims_before_fault: AtomicUsize::new(claims),
                ..Self::new_with_abandon_race(FAULT_CLAIM)
            }
        }

        fn take_fault(&self, point: u8) -> bool {
            self.fault
                .compare_exchange(point, FAULT_NONE, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        }
    }

    impl Storage for FaultStorage {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            Some(self)
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    impl TrialLifecycleStorage for FaultStorage {
        fn reserve_and_create_if_budget(
            &self,
            request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            if self.take_fault(FAULT_RESERVE_INCOMPATIBLE) {
                return Err(Error::Incompatible {
                    param: "x".into(),
                    reason: "injected destination incompatibility".into(),
                });
            }
            if self.take_fault(FAULT_RESERVE) {
                return Err(Error::Storage("injected reserve fault".into()));
            }
            TrialLifecycleStorage::reserve_and_create_if_budget(&self.inner, request)
        }

        fn abandon(&self, request: AbandonRequest) -> Result<bool> {
            if self.abandon_race {
                // Model the other claimant winning the race before this
                // cleanup call returns. It terminalizes the record so the
                // transfer still has no active ghost while the caller sees
                // the required error for Ok(false).
                let token = TrialLifecycleStorage::claim(
                    &self.inner,
                    ClaimRequest::new(
                        ClaimTarget::Reservation(request.reservation),
                        WorkerId::new(99),
                        0,
                    ),
                )?;
                TrialLifecycleStorage::terminal_with_intent(
                    &self.inner,
                    TerminalRequest::new(
                        token,
                        TerminalOutcome::Failed("simulated reservation race".into()),
                    ),
                    FinalizationIntent::default(),
                )?;
                return Ok(false);
            }
            TrialLifecycleStorage::abandon(&self.inner, request)
        }

        fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
            TrialLifecycleStorage::observe(&self.inner, trial)
        }

        fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
            // A checked decrement, spelled as a compare-exchange loop because
            // `fetch_update` is deprecated and its replacement, `try_update`,
            // is newer than the 1.92 MSRV.
            let mut left = self.claims_before_fault.load(Ordering::SeqCst);
            let passed = loop {
                let Some(next) = left.checked_sub(1) else {
                    break false;
                };
                match self.claims_before_fault.compare_exchange_weak(
                    left,
                    next,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break true,
                    Err(actual) => left = actual,
                }
            };
            if !passed && self.take_fault(FAULT_CLAIM) {
                return Err(Error::Storage("injected claim fault".into()));
            }
            TrialLifecycleStorage::claim(&self.inner, request)
        }

        fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
            TrialLifecycleStorage::renew(&self.inner, request)
        }

        fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
            TrialLifecycleStorage::fail_stale(&self.inner, request)
        }

        fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
            let fault = match &request.mutation {
                FencedMutation::Report { .. } => {
                    match self.report_calls.fetch_add(1, Ordering::SeqCst) {
                        0 => FAULT_REPORT_0,
                        1 => FAULT_REPORT_1,
                        _ => FAULT_NONE,
                    }
                }
                _ => FAULT_NONE,
            };
            if fault != FAULT_NONE && self.take_fault(fault) {
                return Err(Error::Storage("injected fenced mutation fault".into()));
            }
            TrialLifecycleStorage::fenced_mutate(&self.inner, request)
        }

        fn terminal(&self, request: TerminalRequest) -> Result<()> {
            TrialLifecycleStorage::terminal(&self.inner, request)
        }

        fn terminal_with_intent(
            &self,
            request: TerminalRequest,
            intent: FinalizationIntent,
        ) -> Result<OutboxKey> {
            if matches!(&request.outcome, TerminalOutcome::Complete(_))
                && self.take_fault(FAULT_TERMINAL)
            {
                return Err(Error::Storage("injected terminal fault".into()));
            }
            TrialLifecycleStorage::terminal_with_intent(&self.inner, request, intent)
        }
    }

    #[test]
    fn seeds_prior_completed_trials_with_params_values_and_count() {
        let prior_storage = MemStorage::new();
        let points = [(0.10, 1.0), (0.20, 2.0), (0.30, 3.0)];
        let prior = prior_with(&prior_storage, "prior", &points);

        let (dest_storage, dest) = fresh_dest();
        let seeded = super::seed_study(&prior_storage, prior, &dest_storage, dest).unwrap();
        assert_eq!(seeded, 3, "every completed prior trial is seeded");

        // The destination now holds the same completed trials, in the same
        // (trial-number) order, with the same params and values.
        let view = view_of(&dest_storage, dest);
        let seeded_trials: Vec<_> = view.completed().collect();
        assert_eq!(seeded_trials.len(), 3);
        for (trial, (x, y)) in seeded_trials.iter().zip(points.iter()) {
            assert_eq!(trial.params.get("x"), Some(&ParamValue::F64(*x)));
            assert_eq!(trial.single_objective_value(), Some(*y));
            assert!(matches!(
                trial.distributions.get("x"),
                Some(Distribution::Float { .. })
            ));
        }
        // Stable order: seeded numbers are contiguous from zero, in value order.
        let numbers: Vec<u64> = seeded_trials.iter().map(|t| t.number.get()).collect();
        assert_eq!(numbers, [0, 1, 2]);
    }

    #[test]
    fn a_seeded_study_sees_the_warm_history_before_any_new_trial() {
        let prior_storage = MemStorage::new();
        let prior = prior_with(
            &prior_storage,
            "prior",
            &[(0.1, 1.0), (0.5, 0.25), (0.9, 4.0)],
        );

        // Warm-start a fresh study, then load it through the public handle: the
        // sampler's view already carries the prior history, and `best` is the
        // prior's minimum — all before the loop runs a single new trial.
        let dest_storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let dest = dest_storage.create_study(StudyConfig::new("warm")).unwrap();
        let seeded = super::seed_study(&prior_storage, prior, dest_storage.as_ref(), dest).unwrap();
        assert_eq!(seeded, 3);

        let study = Study::builder()
            .storage(Arc::clone(&dest_storage))
            .load(dest)
            .unwrap();
        let view = study.view().unwrap();
        assert_eq!(
            view.completed().count(),
            3,
            "the sampler sees the warm history on its first ask"
        );
        assert_eq!(
            view.best().map(FrozenTrial::single_objective_value),
            Some(Some(0.25)),
            "the prior's best is already the study's best"
        );
    }

    #[test]
    fn seeding_twice_yields_identical_storage_state() {
        let prior_storage = MemStorage::new();
        let prior = prior_with(&prior_storage, "prior", &[(0.1, 1.0), (0.2, 2.0)]);

        let seed_into_fresh = || {
            let (dest_storage, dest) = fresh_dest();
            super::seed_study(&prior_storage, prior, &dest_storage, dest).unwrap();
            // Serialize the resulting completed trials as the observable state.
            let view = view_of(&dest_storage, dest);
            serde_json::to_string(&view).unwrap()
        };

        assert_eq!(
            seed_into_fresh(),
            seed_into_fresh(),
            "the seed is a pure function of the prior; the frozen clock keeps it byte-stable"
        );
    }

    #[test]
    fn multi_objective_arity_mismatch_is_skipped_not_seeded() {
        // A single-objective prior cannot warm-start a two-objective study: the
        // objective width disagrees, so nothing is seeded and nothing panics.
        let prior_storage = MemStorage::new();
        let prior = prior_with(&prior_storage, "prior", &[(0.1, 1.0), (0.2, 2.0)]);

        let dest_storage = MemStorage::new();
        let dest = dest_storage
            .create_study(
                StudyConfig::new("mo")
                    .with_directions([Direction::Minimize, Direction::Maximize])
                    .unwrap(),
            )
            .unwrap();

        let report =
            super::seed_study_with_report(&prior_storage, prior, &dest_storage, dest).unwrap();
        assert_eq!(
            report,
            TransferReport {
                parsed: 2,
                attempted: 0,
                committed: 0,
                incompatible: 2,
                failed: 0,
            },
            "arity mismatch is staged and counted without a destination mutation"
        );
        assert!(
            states_of(&dest_storage, dest)
                .iter()
                .all(|state| state.is_finished()),
            "an incompatible source cannot leave an active destination trial"
        );
        assert_eq!(view_of(&dest_storage, dest).completed().count(), 0);
    }

    #[test]
    fn reservation_incompatibility_is_skipped_without_a_destination_record() {
        let prior_storage = MemStorage::new();
        let prior = prior_with(&prior_storage, "prior", &[(0.4, 0.3)]);
        let destination = FaultStorage::new(FAULT_RESERVE_INCOMPATIBLE);
        let study = destination
            .create_study(StudyConfig::new("destination"))
            .unwrap();

        let report =
            super::seed_study_with_report(&prior_storage, prior, &destination, study).unwrap();
        assert_eq!(
            report,
            TransferReport {
                parsed: 1,
                attempted: 1,
                committed: 0,
                incompatible: 1,
                failed: 0,
            }
        );
        assert_eq!(states_of(&destination, study), [] as [TrialState; 0]);

        let retry =
            super::seed_study_with_report(&prior_storage, prior, &destination, study).unwrap();
        assert_eq!(retry.committed, 1, "the one-shot skip did not poison retry");
    }

    #[test]
    fn a_missing_prior_study_is_an_error_not_a_panic() {
        let prior_storage = MemStorage::new();
        let (dest_storage, dest) = fresh_dest();
        // Nothing was ever created in the prior storage.
        let result = super::seed_study(&prior_storage, StudyId::new(0), &dest_storage, dest);
        let _ = result.expect_err("a missing prior study is a typed error");
    }

    /// A prior whose distributions clash with a parameter already seeded into the
    /// destination is rejected by the fenced compatibility gate. The provisional
    /// destination trial is then terminalized as `Failed`, so the incompatible
    /// source is skipped without leaving a `Waiting`/`Running` ghost.
    #[test]
    fn a_prior_with_clashing_distributions_is_skipped_not_aborted() {
        let (dest_storage, dest) = fresh_dest();
        // First seed a Float-`x` prior — succeeds and fixes `x` as Float in `dest`.
        let base_storage = MemStorage::new();
        let base = prior_with(&base_storage, "base", &[(0.2, 1.0)]);
        assert_eq!(
            super::seed_study(&base_storage, base, &dest_storage, dest).unwrap(),
            1
        );

        // A second prior whose `x` is an Int — a kind clash the dest's gate rejects.
        let clash_storage = MemStorage::new();
        let clash = clash_storage
            .create_study(StudyConfig::new("clash"))
            .unwrap();
        let int_dist = Distribution::try_new_with_int(0, 10).unwrap();
        let clash_trial = clash_storage.create_trial(clash, None).unwrap().id;
        clash_storage
            .write_params(
                clash_trial,
                &[ParamWrite {
                    name: "x".to_owned(),
                    distribution: int_dist,
                    value: ParamValue::I64(3),
                }],
            )
            .unwrap();
        clash_storage.set_values(clash_trial, &[2.0]).unwrap();
        clash_storage
            .try_transition(clash_trial, TrialState::Waiting, TrialState::Running)
            .unwrap();
        clash_storage
            .try_transition(clash_trial, TrialState::Running, TrialState::Complete)
            .unwrap();

        let report =
            super::seed_study_with_report(&clash_storage, clash, &dest_storage, dest).unwrap();
        assert_eq!(
            report,
            TransferReport {
                parsed: 1,
                attempted: 1,
                committed: 0,
                incompatible: 1,
                failed: 0,
            },
            "only Error::Incompatible is a skipped transfer"
        );
        assert!(
            states_of(&dest_storage, dest)
                .iter()
                .all(|state| state.is_finished()),
            "an incompatible fenced write cannot leave a lifecycle ghost"
        );
        assert_eq!(view_of(&dest_storage, dest).completed().count(), 1);
        assert_eq!(view_of(&dest_storage, dest).failed().count(), 1);
    }

    /// The intermediate learning curve is carried verbatim onto the seeded trial.
    #[test]
    fn intermediate_curves_are_carried() {
        let prior_storage = MemStorage::new();
        let prior = prior_storage
            .create_study(StudyConfig::new("prior"))
            .unwrap();
        let float_dist =
            Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, None).unwrap();
        let id = prior_storage.create_trial(prior, None).unwrap().id;
        prior_storage
            .write_params(
                id,
                &[ParamWrite {
                    name: "x".to_owned(),
                    distribution: float_dist,
                    value: ParamValue::F64(0.4),
                }],
            )
            .unwrap();
        // Report a two-point curve (the seed_one order: report before the final
        // value and the terminal transition).
        prior_storage.report(id, 1, &[0.9]).unwrap();
        prior_storage.report(id, 2, &[0.5]).unwrap();
        prior_storage.set_values(id, &[0.3]).unwrap();
        prior_storage
            .try_transition(id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        prior_storage
            .try_transition(id, TrialState::Running, TrialState::Complete)
            .unwrap();

        let (dest_storage, dest) = fresh_dest();
        assert_eq!(
            super::seed_study(&prior_storage, prior, &dest_storage, dest).unwrap(),
            1
        );

        let view = view_of(&dest_storage, dest);
        let seeded = view.completed().next().expect("one seeded trial");
        assert_eq!(
            seeded.intermediates,
            vec![
                Intermediate {
                    step: 1,
                    values: vec![0.9]
                },
                Intermediate {
                    step: 2,
                    values: vec![0.5]
                }
            ],
            "the (step, value) curve survives the transfer"
        );
    }

    #[test]
    fn every_destination_fault_aborts_without_a_ghost_and_retry_commits() {
        let prior_storage = MemStorage::new();
        let prior = prior_with_curve(&prior_storage);

        for fault in [
            FAULT_RESERVE,
            FAULT_CLAIM,
            FAULT_REPORT_0,
            FAULT_REPORT_1,
            FAULT_TERMINAL,
        ] {
            let destination = FaultStorage::new(fault);
            let study = destination
                .create_study(StudyConfig::new("fault-destination"))
                .unwrap();

            let first = super::seed_study(&prior_storage, prior, &destination, study);
            first
                .as_ref()
                .expect_err(&format!("fault point {fault} must abort"));
            assert!(
                matches!(
                    &first,
                    Err(Error::Storage(message))
                        if message.contains(
                            "report parsed=1 attempted=1 committed=0 incompatible=0 failed=1"
                        )
                ),
                "fault point {fault} must report exact failed counts: {first:?}"
            );
            assert!(
                states_of(&destination, study)
                    .iter()
                    .all(|state| state.is_finished()),
                "fault point {fault} left a Waiting/Running destination ghost"
            );

            // The injected fault is one-shot. A retry must reconstruct the
            // source trial and must not mistake the failed provisional record
            // for a committed warm-start.
            let retry =
                super::seed_study_with_report(&prior_storage, prior, &destination, study).unwrap();
            assert_eq!(
                retry,
                TransferReport {
                    parsed: 1,
                    attempted: 1,
                    committed: 1,
                    incompatible: 0,
                    failed: 0,
                },
                "fault point {fault} must remain retryable"
            );
            assert!(
                states_of(&destination, study)
                    .iter()
                    .all(|state| state.is_finished()),
                "retry at fault point {fault} left an active destination ghost"
            );
            assert_eq!(view_of(&destination, study).completed().count(), 1);
        }
    }

    #[test]
    fn a_losing_reservation_cleanup_race_is_an_error_and_remains_retryable() {
        let prior_storage = MemStorage::new();
        let prior = prior_with(&prior_storage, "prior", &[(0.4, 0.3)]);
        let destination = FaultStorage::new_with_abandon_race(FAULT_CLAIM);
        let study = destination
            .create_study(StudyConfig::new("race-destination"))
            .unwrap();

        assert!(matches!(
            super::seed_study(&prior_storage, prior, &destination, study),
            Err(Error::LostRace)
        ));
        assert!(
            states_of(&destination, study)
                .iter()
                .all(|state| state.is_finished()),
            "a losing cleanup race must not leave an active ghost"
        );

        let retry =
            super::seed_study_with_report(&prior_storage, prior, &destination, study).unwrap();
        assert_eq!(retry.committed, 1);
        assert_eq!(retry.failed, 0);
    }

    #[test]
    fn a_lost_race_returns_the_counters_reached_before_it() {
        let prior_storage = MemStorage::new();
        let prior = prior_with(&prior_storage, "prior", &[(0.4, 0.3), (0.6, 0.5)]);
        // The first trial commits; the second loses its cleanup race after
        // `parsed` and `attempted` were already incremented for it.
        let destination = FaultStorage::new_with_abandon_race_after(1);
        let study = destination
            .create_study(StudyConfig::new("race-destination"))
            .unwrap();

        let aborted = super::seed_study_detailed(&prior_storage, prior, &destination, study)
            .expect_err("the second trial loses its race");
        assert!(matches!(aborted.error, Error::LostRace), "{aborted:?}");
        assert!(aborted.is_retryable());
        assert_eq!(
            aborted.report,
            TransferReport {
                parsed: 2,
                attempted: 2,
                committed: 1,
                incompatible: 0,
                failed: 1,
            },
            "the counters incremented before the losing attempt survive"
        );
        assert!(
            aborted
                .to_string()
                .contains("report parsed=2 attempted=2 committed=1 incompatible=0 failed=1"),
            "{aborted}"
        );
        // Folded into the crate error, the race keeps its typed retry signal,
        // exactly as `seed_study_with_report` returns it.
        assert!(matches!(Error::from(aborted), Error::LostRace));
        assert!(
            states_of(&destination, study)
                .iter()
                .all(|state| state.is_finished()),
            "a losing cleanup race must not leave an active ghost"
        );
        assert_eq!(view_of(&destination, study).completed().count(), 1);

        // The race stays retryable. A retry reconstructs every source trial
        // again (the transfer is not incremental), so the first attempt's
        // `committed` is what tells the caller what is already history.
        let retry = super::seed_study_detailed(&prior_storage, prior, &destination, study).unwrap();
        assert_eq!(
            retry,
            TransferReport {
                parsed: 2,
                attempted: 2,
                committed: 2,
                incompatible: 0,
                failed: 0,
            }
        );
    }

    #[test]
    fn a_detailed_abort_keeps_the_original_typed_error_and_counters() {
        let prior_storage = MemStorage::new();
        let prior = prior_with(&prior_storage, "prior", &[(0.4, 0.3)]);
        let destination = FaultStorage::new(FAULT_RESERVE);
        let study = destination
            .create_study(StudyConfig::new("fault-destination"))
            .unwrap();

        let aborted = super::seed_study_detailed(&prior_storage, prior, &destination, study)
            .expect_err("the injected reserve fault aborts");
        assert!(
            matches!(&aborted.error, Error::Storage(message) if message == "injected reserve fault"),
            "{aborted:?}"
        );
        assert!(!aborted.is_retryable());
        assert_eq!(
            aborted.report,
            TransferReport {
                parsed: 1,
                attempted: 1,
                committed: 0,
                incompatible: 0,
                failed: 1,
            }
        );

        // An error before the first trial carries zero counters and folds to
        // itself.
        let missing =
            super::seed_study_detailed(&prior_storage, StudyId::new(999), &destination, study)
                .expect_err("a missing prior study is an error");
        assert_eq!(missing.report, TransferReport::default());
        assert!(matches!(Error::from(missing), Error::NotFound(_)));
    }
}
