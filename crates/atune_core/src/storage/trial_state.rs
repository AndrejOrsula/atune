//! Typed access to independently keyed trial side-state.
//!
//! The public storage trait deliberately persists opaque [`StateBlob`] values.
//! Core-owned trial resources must be stricter: each resource gets its own
//! key, kind and schema version, and readers reject incompatible data instead
//! of treating it as absent.  Keeping those rules here prevents checkpoint,
//! constraint, retry and replicate-fan call sites from open-coding subtly
//! different serialization policies.

use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::storage::{Scope, StateBlob, Storage};
use serde::Serialize;
use serde::de::DeserializeOwned;

/// The storage contract for one core-owned trial side-resource.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TrialStateSpec {
    kind: &'static str,
    version: u32,
    legacy_shared_scope: bool,
}

impl TrialStateSpec {
    /// Defines one independently keyed resource.
    #[must_use]
    pub(crate) const fn new(kind: &'static str, version: u32, legacy_shared_scope: bool) -> Self {
        Self {
            kind,
            version,
            legacy_shared_scope,
        }
    }

    /// The current canonical key for this resource and trial.
    #[must_use]
    pub(crate) fn scope(self, study: StudyId, trial: TrialId) -> Scope {
        Scope::Named(study, format!("{}.{}", self.kind, trial.get()))
    }

    /// Serializes a value with this resource's exact kind and schema version.
    pub(crate) fn encode<T>(self, value: &T) -> Result<StateBlob>
    where
        T: Serialize + ?Sized,
    {
        StateBlob::encode(self.kind, self.version, value)
    }

    /// Prepares a canonical replacement without treating an incompatible
    /// existing blob as absent.
    ///
    /// The read is deliberately repeated immediately before the owning
    /// lifecycle mutation by callers.  Lifecycle backends also enforce the
    /// same schema check in their transaction, closing the gap between this
    /// convenience preflight and the actual write.
    pub(crate) fn prepare_write<T>(
        self,
        storage: &dyn Storage,
        study: StudyId,
        trial: TrialId,
        value: &T,
    ) -> Result<(Scope, StateBlob)>
    where
        T: Serialize + DeserializeOwned,
    {
        let scope = self.scope(study, trial);
        if let Some(existing) = storage.get_state(scope.clone())? {
            self.decode::<T>(&existing)?;
        }
        Ok((scope, self.encode(value)?))
    }

    /// Validates kind/version before deserializing a resource payload.
    pub(crate) fn decode<T>(self, blob: &StateBlob) -> Result<T>
    where
        T: DeserializeOwned,
    {
        if !blob.is(self.kind, self.version) {
            return Err(Error::Incompatible {
                param: format!("trial state `{}`", self.kind),
                reason: if blob.kind == self.kind {
                    format!(
                        "schema version {} is unsupported; expected {}",
                        blob.version, self.version
                    )
                } else {
                    format!("found state kind `{}`", blob.kind)
                },
            });
        }
        blob.decode()
    }

    /// Reads the canonical key, with an explicit fallback for the historical
    /// collision-prone [`Scope::Trial`] location used by retry/fan v1 data.
    pub(crate) fn read<T>(
        self,
        storage: &dyn Storage,
        study: StudyId,
        trial: TrialId,
    ) -> Result<Option<T>>
    where
        T: DeserializeOwned,
    {
        if let Some(blob) = storage.get_state(self.scope(study, trial))? {
            return self.decode(&blob).map(Some);
        }
        if !self.legacy_shared_scope {
            return Ok(None);
        }
        let Some(blob) = storage.get_state(Scope::Trial(trial))? else {
            return Ok(None);
        };
        if blob.kind == self.kind {
            return self.decode(&blob).map(Some);
        }

        // The old shared slot could contain either of the two known resources.
        // Finding the sibling means this resource was never stored, not that
        // the sibling is corrupt. Any other kind is ambiguous/corrupt and must
        // fail closed rather than being overwritten as though absent.
        if matches!(blob.kind.as_str(), "atune.retry" | "atune.fan") {
            return Ok(None);
        }
        Err(Error::Incompatible {
            param: format!("legacy trial state `{}`", self.kind),
            reason: format!("found unknown state kind `{}`", blob.kind),
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::TrialStateSpec;
    use crate::error::Error;
    use crate::id::{StudyId, TrialId};
    use crate::storage::{MemStorage, Scope, StateBlob, Storage};
    use crate::study::StudyConfig;

    const FAN: TrialStateSpec = TrialStateSpec::new("atune.fan", 1, true);

    #[test]
    fn canonical_kind_and_version_mismatches_are_incompatible() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("typed")).unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        let scope = FAN.scope(study, trial);

        storage
            .put_state(
                scope.clone(),
                StateBlob::new("wrong", 1, serde_json::json!({})),
            )
            .unwrap();
        assert!(matches!(
            FAN.read::<serde_json::Value>(&storage, study, trial),
            Err(Error::Incompatible { .. })
        ));

        storage
            .put_state(scope, StateBlob::new("atune.fan", 2, serde_json::json!({})))
            .unwrap();
        assert!(matches!(
            FAN.read::<serde_json::Value>(&storage, study, trial),
            Err(Error::Incompatible { .. })
        ));
    }

    #[test]
    fn prepare_write_rejects_and_preserves_incompatible_canonical_state() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("prepare-write"))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        let scope = FAN.scope(study, trial);
        let existing = StateBlob::new("atune.fan", 99, serde_json::json!({"future": true}));
        storage.put_state(scope.clone(), existing.clone()).unwrap();

        assert!(matches!(
            FAN.prepare_write(&storage, study, trial, &vec![1_u64]),
            Err(Error::Incompatible { .. })
        ));
        assert_eq!(storage.get_state(scope).unwrap(), Some(existing));
    }

    #[test]
    fn same_header_opaque_state_is_preserved_but_concrete_restore_rejects_payload() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("opaque")).unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        let scope = FAN.scope(study, trial);
        let malformed = StateBlob::new(FAN.kind, FAN.version, serde_json::json!("not-a-fan"));

        storage.put_state(scope.clone(), malformed.clone()).unwrap();
        assert_eq!(storage.get_state(scope.clone()).unwrap(), Some(malformed));
        assert!(matches!(
            FAN.read::<Vec<u64>>(&storage, study, trial),
            Err(Error::Storage(_))
        ));
    }

    #[test]
    fn legacy_shared_v1_is_read_when_the_canonical_key_is_absent() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("legacy")).unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        storage
            .put_state(
                Scope::Trial(trial),
                StateBlob::encode("atune.fan", 1, &vec![1_u64, 2]).unwrap(),
            )
            .unwrap();

        assert_eq!(
            FAN.read::<Vec<u64>>(&storage, study, trial).unwrap(),
            Some(vec![1, 2])
        );
    }

    #[test]
    fn canonical_scope_is_study_and_trial_specific() {
        assert_ne!(
            FAN.scope(StudyId::new(1), TrialId::new(2)),
            FAN.scope(StudyId::new(1), TrialId::new(3))
        );
        assert_ne!(
            FAN.scope(StudyId::new(1), TrialId::new(2)),
            FAN.scope(StudyId::new(2), TrialId::new(2))
        );
    }

    #[test]
    fn unknown_legacy_shared_kind_is_incompatible_not_absent() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("unknown-legacy"))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        storage
            .put_state(
                Scope::Trial(trial),
                StateBlob::new("third-party", 1, serde_json::json!({})),
            )
            .unwrap();

        assert!(matches!(
            FAN.read::<serde_json::Value>(&storage, study, trial),
            Err(Error::Incompatible { .. })
        ));
    }
}
