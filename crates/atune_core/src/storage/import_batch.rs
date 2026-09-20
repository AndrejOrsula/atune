//! Whole-import staging and the optional atomic-publication capability.
//!
//! Importers build an [`ImportBatch`] completely before submitting it to a
//! backend.  A backend that implements [`AtomicImportStorage`] owns the final
//! publication boundary; the core interpreter below deliberately only
//! translates the batch into existing lifecycle operations.  Backends must
//! call [`apply_import_batch`] from their transaction or from an isolated
//! shadow state, not use it as a claim that a sequence of ordinary calls is
//! atomic by itself.

use crate::attrs::{UserAttrs, validate_user_attr_key};
use crate::error::{Error, Result};
use crate::id::{StudyId, WorkerId};
use crate::pareto::{
    CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints, constraint_scope,
};
use crate::storage::outbox::OutboxKey;
use crate::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest,
    FinalizationIntent, OutboxAdvanceRequest, OutboxPhase, ParamWrite, ReservationOutcome,
    ReserveAndCreateRequest, StateBlob, Storage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage,
};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

const IMPORT_WORKER: WorkerId = WorkerId::new(0);
const IMPORT_HEARTBEAT_MILLIS: u64 = 0;

/// One serializable, fully staged import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportBatch {
    /// Studies in source order.
    pub studies: Vec<ImportStudy>,
    /// Trials in source order. Each trial's [`ImportTrial::study`] indexes
    /// [`studies`](Self::studies).
    pub trials: Vec<ImportTrial>,
}

/// One study staged for import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportStudy {
    /// The complete study configuration.
    pub config: crate::study::StudyConfig,
    /// Portable user-owned study attributes.
    pub user_attrs: UserAttrs,
}

/// One trial staged for import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportTrial {
    /// Source-study index into [`ImportBatch::studies`].
    pub study: usize,
    /// Parameters and their source distributions, in source order.
    pub params: Vec<ParamWrite>,
    /// Accepted intermediate reports, in source order.
    #[serde(with = "json_steps")]
    pub intermediates: Vec<(u64, Vec<f64>)>,
    /// Portable user-owned trial attributes.
    pub user_attrs: UserAttrs,
    /// Optional typed constraint vector.
    #[serde(with = "json_optional_f64_vec")]
    pub constraints: Option<Vec<f64>>,
    /// The source trial's terminal or unfinished state.
    pub outcome: ImportOutcome,
}

/// Terminal state represented by a staged import trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ImportOutcome {
    /// Record final objective values and complete the trial.
    Complete(#[serde(with = "json_f64_vec")] Vec<f64>),
    /// Preserve accepted intermediates and leave a pruned terminal trial.
    Pruned,
    /// Record the failure reason and leave a failed terminal trial.
    Failed(String),
    /// Preserve the trial as paused, without terminal objective values.
    Unfinished,
}

/// Outcome for one staged trial in an [`ImportBatchResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ImportTrialOutcome {
    /// The trial was committed in the destination.
    Committed,
    /// The trial was safely abandoned as an incompatible source record.
    Incompatible {
        /// The parameter or metadata that could not be represented.
        param: String,
        /// The backend's explanation of the incompatibility.
        reason: String,
    },
}

/// Result of one atomic import publication.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportBatchResult {
    /// Destination study ids, in the same order as [`ImportBatch::studies`].
    pub study_ids: Vec<StudyId>,
    /// Per-trial outcomes, in the same order as [`ImportBatch::trials`].
    pub outcomes: Vec<ImportTrialOutcome>,
}

/// Optional storage capability for all-or-none import publication.
pub trait AtomicImportStorage: Send + Sync {
    /// Publishes one completely staged batch at one backend commit point.
    ///
    /// `Incompatible` is a successful, explicit skip. Any other error aborts
    /// the complete batch. A lost response after a backend commit is
    /// ambiguous; implementations must not silently retry the submission.
    ///
    /// # Errors
    ///
    /// Returns a backend error when publication fails. An incompatible trial
    /// is reported in the successful result as an explicit skip.
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult>;
}

/// Applies a staged import through the existing lifecycle capability.
///
/// This is a backend implementation helper, not an atomicity guarantee for a
/// caller that invokes it against ordinary live storage. The caller must hold
/// its transaction or pass an isolated shadow backend. It never calls
/// [`Storage::atomic_import`](Storage::atomic_import), which avoids recursive
/// capability dispatch for shadow implementations.
#[doc(hidden)]
#[allow(
    clippy::too_many_lines,
    reason = "the interpreter preserves the existing ordered importer lifecycle"
)]
pub fn apply_import_batch(storage: &dyn Storage, batch: &ImportBatch) -> Result<ImportBatchResult> {
    validate_batch(batch)?;
    let lifecycle = storage.trial_lifecycle().ok_or_else(|| {
        Error::Unsupported("atomic import requires the trial lifecycle capability".into())
    })?;

    let mut study_ids = Vec::with_capacity(batch.studies.len());
    for study in &batch.studies {
        let id = storage.create_study(study.config.clone())?;
        for (key, value) in &study.user_attrs {
            storage.set_study_user_attr(id, key, value.clone())?;
        }
        study_ids.push(id);
    }

    let mut outcomes = Vec::with_capacity(batch.trials.len());
    for trial in &batch.trials {
        let study = *study_ids.get(trial.study).ok_or_else(|| {
            Error::Conflict(format!(
                "import trial references unknown study index {}",
                trial.study
            ))
        })?;
        outcomes.push(reconstruct_trial(lifecycle, study, trial)?);
    }

    Ok(ImportBatchResult {
        study_ids,
        outcomes,
    })
}

fn validate_batch(batch: &ImportBatch) -> Result<()> {
    for (index, study) in batch.studies.iter().enumerate() {
        study.config.validate()?;
        validate_attrs(&study.user_attrs, &format!("study {index}"))?;
    }

    for (index, trial) in batch.trials.iter().enumerate() {
        let study = batch.studies.get(trial.study).ok_or_else(|| {
            Error::Conflict(format!(
                "import trial {index} references unknown study index {}",
                trial.study
            ))
        })?;
        validate_attrs(&trial.user_attrs, &format!("trial {index}"))?;
        if let Some(constraints) = &trial.constraints
            && u32::try_from(constraints.len()).is_err()
        {
            return Err(Error::OutOfRange {
                param: "constraints".into(),
                detail: "constraint vector has more than u32::MAX dimensions".into(),
            });
        }
        if let ImportOutcome::Complete(values) = &trial.outcome
            && values.len() != study.config.directions().len()
        {
            return Err(Error::Conflict(format!(
                "import trial {index}: study declares {} objective(s), got {}",
                study.config.directions().len(),
                values.len()
            )));
        }
    }
    Ok(())
}

fn validate_attrs(attrs: &UserAttrs, owner: &str) -> Result<()> {
    for key in attrs.keys() {
        validate_user_attr_key(key).map_err(|error| match error {
            Error::Conflict(reason) => Error::Conflict(format!("{owner}: {reason}")),
            other => other,
        })?;
    }
    Ok(())
}

/// Reconstructs one staged trial through the atomic lifecycle capability.
fn reconstruct_trial(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    trial: &ImportTrial,
) -> Result<ImportTrialOutcome> {
    let reservation =
        match lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None)) {
            Ok(ReservationOutcome::Created(reservation)) => reservation,
            Ok(ReservationOutcome::Exhausted) => {
                return Err(Error::Conflict(
                    "unbounded Optuna import reservation was exhausted".into(),
                ));
            }
            Err(Error::Incompatible { param, reason }) => {
                return Ok(ImportTrialOutcome::Incompatible { param, reason });
            }
            Err(error) => return Err(error),
        };

    let claim = ClaimRequest::new(
        ClaimTarget::Reservation(reservation),
        IMPORT_WORKER,
        IMPORT_HEARTBEAT_MILLIS,
    )
    .with_params(trial.params.clone());
    let token = match lifecycle.claim(claim) {
        Ok(token) => token,
        Err(error) => return after_reservation_failure(lifecycle, reservation, error),
    };

    if let Some(values) = &trial.constraints {
        let arity = u32::try_from(values.len()).map_err(|_| Error::OutOfRange {
            param: "constraints".into(),
            detail: "constraint vector has more than u32::MAX dimensions".into(),
        });
        let arity = match arity {
            Ok(arity) => arity,
            Err(error) => return after_claim_failure(lifecycle, token, error),
        };
        let blob = match StateBlob::encode(
            CONSTRAINT_BLOB_KIND,
            CONSTRAINT_BLOB_VERSION,
            &TrialConstraints::new(values.clone()),
        ) {
            Ok(blob) => blob,
            Err(error) => return after_claim_failure(lifecycle, token, error),
        };
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::PutConstraints {
                scope: constraint_scope(study, token.trial_id()),
                blob,
                arity,
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    for (key, value) in &trial.user_attrs {
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::SetUserAttr {
                key: key.clone(),
                value: value.clone(),
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    for (step, values) in &trial.intermediates {
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::Report {
                step: *step,
                values: values.clone(),
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    let outcome = match &trial.outcome {
        ImportOutcome::Unfinished => {
            if let Err(error) =
                lifecycle.fenced_mutate(FencedMutationRequest::new(token, FencedMutation::Pause))
            {
                return after_claim_failure(lifecycle, token, error);
            }
            return Ok(ImportTrialOutcome::Committed);
        }
        ImportOutcome::Complete(values) => TerminalOutcome::Complete(values.clone()),
        ImportOutcome::Pruned => TerminalOutcome::Pruned,
        ImportOutcome::Failed(reason) => TerminalOutcome::Failed(reason.clone()),
    };

    let key = match lifecycle.terminal_with_intent(
        TerminalRequest::new(token, outcome),
        FinalizationIntent::default(),
    ) {
        Ok(key) => key,
        Err(error) => return after_claim_failure(lifecycle, token, error),
    };
    finish_empty_outbox(lifecycle, key)?;
    Ok(ImportTrialOutcome::Committed)
}

/// Abandons a reservation after a claim attempt failed.
fn after_reservation_failure(
    lifecycle: &dyn TrialLifecycleStorage,
    reservation: crate::storage::TrialReservation,
    error: Error,
) -> Result<ImportTrialOutcome> {
    let cleanup = lifecycle.abandon(AbandonRequest::new(
        reservation,
        format!("Optuna import claim failed: {error}"),
    ));
    match cleanup {
        Ok(true) => classify(error),
        Ok(false) => Err(Error::LostRace),
        Err(cleanup) => Err(cleanup_failure(&error, &cleanup)),
    }
}

/// Converts a post-claim failure into a terminal cleanup.
fn after_claim_failure(
    lifecycle: &dyn TrialLifecycleStorage,
    token: crate::storage::TrialOwnerToken,
    error: Error,
) -> Result<ImportTrialOutcome> {
    let cleanup = TerminalRequest::new(
        token,
        TerminalOutcome::Failed(format!("Optuna import aborted: {error}")),
    );
    if let Err(cleanup_error) =
        lifecycle.terminal_with_intent(cleanup, FinalizationIntent::default())
    {
        return Err(cleanup_failure(&error, &cleanup_error));
    }
    classify(error)
}

fn cleanup_failure(original: &Error, cleanup: &Error) -> Error {
    Error::Storage(format!(
        "Optuna import failed ({original}); cleanup failed ({cleanup})"
    ))
}

fn classify(error: Error) -> Result<ImportTrialOutcome> {
    match error {
        Error::Incompatible { param, reason } => {
            Ok(ImportTrialOutcome::Incompatible { param, reason })
        }
        other => Err(other),
    }
}

/// Import has no callbacks or external effects. Advance its empty outbox to
/// `Done`, preserving the existing importer cleanup/recovery semantics.
fn finish_empty_outbox(lifecycle: &dyn TrialLifecycleStorage, key: OutboxKey) -> Result<()> {
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle.advance_outbox(OutboxAdvanceRequest::new(key, phase))?;
    }
    Ok(())
}

// --------------------------------------------------------------------------
// Portable JSON float representation.

#[derive(Debug, Clone, Copy, PartialEq)]
struct JsonF64(f64);

impl Serialize for JsonF64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        if self.0.is_finite() {
            serializer.serialize_f64(self.0)
        } else if self.0.is_nan() {
            serializer.serialize_str("NaN")
        } else if self.0.is_sign_positive() {
            serializer.serialize_str("Infinity")
        } else {
            serializer.serialize_str("-Infinity")
        }
    }
}

impl<'de> Deserialize<'de> for JsonF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> core::result::Result<Self, D::Error> {
        struct AnyFloat;

        impl Visitor<'_> for AnyFloat {
            type Value = JsonF64;

            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                formatter.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(value))
            }

            #[allow(
                clippy::cast_precision_loss,
                reason = "large JSON integers cannot be represented exactly by f64"
            )]
            fn visit_i64<E: de::Error>(self, value: i64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(value as f64))
            }

            #[allow(
                clippy::cast_precision_loss,
                reason = "large JSON integers cannot be represented exactly by f64"
            )]
            fn visit_u64<E: de::Error>(self, value: u64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(value as f64))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> core::result::Result<JsonF64, E> {
                match value {
                    "NaN" => Ok(JsonF64(f64::NAN)),
                    "Infinity" => Ok(JsonF64(f64::INFINITY)),
                    "-Infinity" => Ok(JsonF64(f64::NEG_INFINITY)),
                    other => Err(E::custom(format!("not an import float: {other:?}"))),
                }
            }
        }

        deserializer.deserialize_any(AnyFloat)
    }
}

mod json_f64_vec {
    use super::JsonF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        values: &[f64],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        values
            .iter()
            .copied()
            .map(JsonF64)
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<f64>, D::Error> {
        Ok(Vec::<JsonF64>::deserialize(deserializer)?
            .into_iter()
            .map(|value| value.0)
            .collect())
    }
}

mod json_optional_f64_vec {
    use super::JsonF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[allow(
        clippy::ref_option,
        reason = "serde::with requires the exact field reference type"
    )]
    pub(super) fn serialize<S: Serializer>(
        values: &Option<Vec<f64>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        values
            .as_ref()
            .map(|values| values.iter().copied().map(JsonF64).collect::<Vec<_>>())
            .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<f64>>, D::Error> {
        Ok(Option::<Vec<JsonF64>>::deserialize(deserializer)?
            .map(|values| values.into_iter().map(|value| value.0).collect()))
    }
}

mod json_steps {
    use super::JsonF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        steps: &[(u64, Vec<f64>)],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        steps
            .iter()
            .map(|(step, values)| {
                (
                    *step,
                    values.iter().copied().map(JsonF64).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<(u64, Vec<f64>)>, D::Error> {
        Ok(Vec::<(u64, Vec<JsonF64>)>::deserialize(deserializer)?
            .into_iter()
            .map(|(step, values)| (step, values.into_iter().map(|value| value.0).collect()))
            .collect())
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    clippy::unwrap_used,
    reason = "import DTO tests use exact fixtures"
)]
mod tests {
    use super::*;
    use crate::id::TrialId;
    use crate::space::{Distribution, ParamValue};
    use crate::storage::Storage;
    use crate::study::StudyConfig;
    use crate::trial::TrialState;

    fn batch() -> ImportBatch {
        ImportBatch {
            studies: vec![ImportStudy {
                config: StudyConfig::new("import"),
                user_attrs: UserAttrs::from([(String::from("source"), serde_json::json!(true))]),
            }],
            trials: vec![ImportTrial {
                study: 0,
                params: vec![(
                    String::from("x"),
                    Distribution::float(0.0, 1.0).unwrap(),
                    ParamValue::F64(0.5),
                )],
                intermediates: vec![(2, vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY])],
                user_attrs: UserAttrs::from([(String::from("note"), serde_json::json!("ok"))]),
                constraints: Some(vec![-1.0]),
                outcome: ImportOutcome::Complete(vec![f64::NEG_INFINITY]),
            }],
        }
    }

    #[test]
    fn dto_json_preserves_nonfinite_values() {
        let encoded = serde_json::to_string(&batch()).unwrap();
        assert!(encoded.contains("NaN"));
        assert!(encoded.contains("Infinity"));
        let decoded: ImportBatch = serde_json::from_str(&encoded).unwrap();
        let ImportOutcome::Complete(values) = &decoded.trials[0].outcome else {
            panic!("wrong outcome")
        };
        assert!(values[0].is_infinite() && values[0].is_sign_negative());
        assert!(decoded.trials[0].intermediates[0].1[0].is_nan());
    }

    #[test]
    fn mem_publication_returns_ordered_ids_and_trials() {
        let storage = crate::storage::MemStorage::new();
        let result = storage.import_batch(&batch()).unwrap();
        assert_eq!(result.study_ids, vec![StudyId::new(0)]);
        assert_eq!(result.outcomes, vec![ImportTrialOutcome::Committed]);
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(trial.number.get(), 0);
        assert_eq!(trial.state, TrialState::Complete);
        assert!(trial.values.unwrap()[0].is_infinite());
        assert_eq!(
            storage.study_user_attrs(StudyId::new(0)).unwrap()["source"],
            serde_json::json!(true)
        );
        assert!(
            storage
                .get_state(constraint_scope(StudyId::new(0), TrialId::new(0)))
                .unwrap()
                .is_some()
        );
        assert_eq!(storage.trial_count().unwrap(), 1);
        assert_eq!(
            storage.get_trial(TrialId::new(0)).unwrap().id,
            TrialId::new(0)
        );
    }

    #[test]
    fn late_batch_conflict_leaves_existing_destination_unchanged() {
        let storage = crate::storage::MemStorage::new();
        let mut existing = batch();
        existing.studies[0].config = StudyConfig::new("existing");
        existing.trials[0].intermediates = vec![(1, vec![0.25])];
        existing.trials[0].outcome = ImportOutcome::Complete(vec![0.25]);
        storage.import_batch(&existing).unwrap();
        let before = serde_json::to_string(&storage.get_trial(TrialId::new(0)).unwrap()).unwrap();
        let before_constraints = storage
            .get_state(constraint_scope(StudyId::new(0), TrialId::new(0)))
            .unwrap();
        let before_attrs = storage.study_user_attrs(StudyId::new(0)).unwrap();

        let mut incoming = batch();
        incoming.trials.push(ImportTrial {
            study: 0,
            params: Vec::new(),
            intermediates: Vec::new(),
            user_attrs: UserAttrs::new(),
            constraints: Some(vec![-1.0, 0.0]),
            outcome: ImportOutcome::Complete(vec![2.0]),
        });
        let error = storage.import_batch(&incoming).unwrap_err();
        assert!(matches!(error, Error::Conflict(_)));
        assert_eq!(storage.study_count().unwrap(), 1);
        assert_eq!(storage.trial_count().unwrap(), 1);
        assert_eq!(
            serde_json::to_string(&storage.get_trial(TrialId::new(0)).unwrap()).unwrap(),
            before
        );
        assert_eq!(
            storage.study_config(StudyId::new(0)).unwrap().name(),
            "existing"
        );
        assert_eq!(
            storage
                .get_state(constraint_scope(StudyId::new(0), TrialId::new(0)))
                .unwrap(),
            before_constraints
        );
        assert_eq!(
            storage.study_user_attrs(StudyId::new(0)).unwrap(),
            before_attrs
        );
        assert!(storage.study_config(StudyId::new(1)).is_err());

        // Failed shadow work must not consume destination ids or numbering.
        let result = storage.import_batch(&batch()).unwrap();
        assert_eq!(result.study_ids, vec![StudyId::new(1)]);
        let trial = storage.get_trial(TrialId::new(1)).unwrap();
        assert_eq!(trial.study, StudyId::new(1));
        assert_eq!(trial.number.get(), 0);
    }

    #[test]
    fn mem_import_preserves_raw_duplicate_name_semantics() {
        // Raw MemStorage creation allows duplicate names; uniqueness belongs
        // to the catalog API. Atomic import must not silently tighten that
        // existing backend contract.
        for duplicate_index in [0, 1] {
            let storage = crate::storage::MemStorage::new();
            let existing = storage.create_study(StudyConfig::new("existing")).unwrap();
            storage
                .set_study_user_attr(existing, "retained", serde_json::json!("original"))
                .unwrap();
            let mut incoming = ImportBatch {
                studies: vec![
                    ImportStudy {
                        config: StudyConfig::new("first"),
                        user_attrs: UserAttrs::new(),
                    },
                    ImportStudy {
                        config: StudyConfig::new("second"),
                        user_attrs: UserAttrs::new(),
                    },
                ],
                trials: Vec::new(),
            };
            incoming.studies[duplicate_index].config = StudyConfig::new("existing");
            let result = storage.import_batch(&incoming).unwrap();
            assert_eq!(result.study_ids, vec![StudyId::new(1), StudyId::new(2)]);
            assert_eq!(storage.study_count().unwrap(), 3);
            assert_eq!(storage.trial_count().unwrap(), 0);
            assert_eq!(
                storage.study_user_attrs(existing).unwrap()["retained"],
                serde_json::json!("original")
            );
            assert_eq!(
                storage.create_study(StudyConfig::new("after")).unwrap(),
                StudyId::new(3)
            );
        }
    }

    #[test]
    fn incompatible_trial_is_reported_as_a_safe_skip() {
        let mut batch = batch();
        batch.trials.push(ImportTrial {
            study: 0,
            params: vec![(
                String::from("x"),
                Distribution::int(0, 1).unwrap(),
                ParamValue::I64(1),
            )],
            intermediates: Vec::new(),
            user_attrs: UserAttrs::new(),
            constraints: None,
            outcome: ImportOutcome::Complete(vec![2.0]),
        });
        let storage = crate::storage::MemStorage::new();
        let result = storage.import_batch(&batch).unwrap();
        assert_eq!(result.outcomes.len(), 2);
        assert!(matches!(
            result.outcomes[1],
            ImportTrialOutcome::Incompatible { .. }
        ));
        assert_eq!(storage.trial_count().unwrap(), 2);
        assert_eq!(
            storage.get_trial(TrialId::new(1)).unwrap().state,
            TrialState::Failed
        );
    }
}
