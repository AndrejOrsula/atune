use super::types::{FencedMutation, TerminalOutcome};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::storage::finalization::FinalizationWriteKind;
use crate::storage::{FinalizationToken, OutboxKey, OutboxRecord, Scope, StateBlob};
use crate::trial::{FrozenTrial, TrialState};
use std::cmp;

/// Plans one lifecycle-owned state replacement from the only facts that can
/// affect its schema decision.
///
/// The planner intentionally compares headers only. State blobs are opaque at
/// this layer, so a same-header replacement (including malformed JSON for an
/// unknown/plugin payload) is valid; concrete core readers own payload
/// decoding. Backends call this while holding their lock/transaction and keep
/// serialization and durable commit mechanics local.
#[doc(hidden)]
pub fn plan_state_replacement(existing: Option<&StateBlob>, replacement: &StateBlob) -> Result<()> {
    if let Some(existing) = existing {
        existing.ensure_schema_compatible(replacement)?;
    }
    Ok(())
}

/// The study whose sampler or scheduler state `scope` holds, if it holds
/// either: the two canonical state slots a lifecycle owner must fence.
pub(crate) fn canonical_state_scope(scope: &Scope) -> Option<StudyId> {
    match scope {
        Scope::Sampler(study) | Scope::Scheduler(study) => Some(*study),
        Scope::Study(_) | Scope::Trial(_) | Scope::Named(_, _) => None,
    }
}

/// Whether `mutation` replaces a study's canonical sampler or scheduler
/// state, which only the study's finalization owner may do.
fn mutation_replaces_canonical_state(mutation: &FencedMutation) -> bool {
    match mutation {
        FencedMutation::PutState { scope, .. } => canonical_state_scope(scope).is_some(),
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => sampler_state.is_some() || scheduler_state.is_some(),
        FencedMutation::WriteParams(_)
        | FencedMutation::Report { .. }
        | FencedMutation::SetUserAttr { .. }
        | FencedMutation::PutConstraints { .. }
        | FencedMutation::Pause => false,
    }
}

pub(crate) fn validate_fenced_access(
    owner: Option<FinalizationToken>,
    mutation: &FencedMutation,
    validate: impl FnOnce(Option<FinalizationToken>, FinalizationWriteKind) -> Result<()>,
) -> Result<()> {
    if let Some(owner) = owner {
        validate(Some(owner), FinalizationWriteKind::Owned)
    } else if mutation_replaces_canonical_state(mutation) {
        validate(None, FinalizationWriteKind::CanonicalStateReplacement)
    } else {
        Ok(())
    }
}

const CHECKPOINT_SCOPE_PREFIX: &str = "atune.checkpoint.";
pub(super) const CONSTRAINT_SCOPE_PREFIX: &str = "atune.constraints.";
const ESTIMATE_SCOPE_PREFIX: &str = "atune.estimate.";
const FAN_SCOPE_PREFIX: &str = "atune.fan.";
const LINEAGE_SCOPE_PREFIX: &str = "atune.lineage.";
const REPLACEMENT_SCOPE_PREFIX: &str = "atune.replacement.";
const RETRY_SCOPE_PREFIX: &str = "atune.retry.";

/// Returns the trial id for one of the core-owned trial-keyed named scopes.
///
/// The recognised names are `atune.<kind>.<trial>` for the checkpoint,
/// constraint, estimate, fan, lineage, replacement and retry side-resources.
/// Only the canonical decimal spelling matches: leading zeroes, signs and
/// suffixes are not silently treated as a trial scope. Every lifecycle
/// backend uses this one parser so that trial-scope ownership agrees across
/// backends; it is not a stable API.
#[doc(hidden)]
#[must_use]
pub fn named_trial_scope_id(name: &str) -> Option<TrialId> {
    [
        CHECKPOINT_SCOPE_PREFIX,
        CONSTRAINT_SCOPE_PREFIX,
        ESTIMATE_SCOPE_PREFIX,
        FAN_SCOPE_PREFIX,
        LINEAGE_SCOPE_PREFIX,
        REPLACEMENT_SCOPE_PREFIX,
        RETRY_SCOPE_PREFIX,
    ]
    .into_iter()
    .find_map(|prefix| {
        let raw = name.strip_prefix(prefix)?.parse::<u64>().ok()?;
        let trial = TrialId::new(raw);
        // Keep the accepted convention canonical: leading zeroes and
        // suffixes are not silently treated as a trial scope.
        (name == format!("{prefix}{}", trial.get())).then_some(trial)
    })
}

/// Returns the sampler and scheduler scopes of `study` whose state a
/// lifecycle write carries, sampler first.
///
/// Every lifecycle backend reads these scopes before it plans a write that
/// replaces optimizer state, so that the backends agree on which state rows
/// the write touches; it is not a stable API.
#[doc(hidden)]
#[must_use]
pub fn state_scopes(
    study: StudyId,
    sampler_state: Option<&StateBlob>,
    scheduler_state: Option<&StateBlob>,
) -> Vec<Scope> {
    let mut scopes = Vec::new();
    if sampler_state.is_some() {
        scopes.push(Scope::Sampler(study));
    }
    if scheduler_state.is_some() {
        scopes.push(Scope::Scheduler(study));
    }
    scopes
}

impl FencedMutation {
    /// The state scopes this mutation reads before it is planned.
    pub(crate) fn lifecycle_scopes(&self, study: StudyId) -> Vec<Scope> {
        match self {
            Self::PutState { scope, .. } | Self::PutConstraints { scope, .. } => {
                vec![scope.clone()]
            }
            Self::PauseWithState {
                sampler_state,
                scheduler_state,
            } => state_scopes(study, sampler_state.as_ref(), scheduler_state.as_ref()),
            Self::WriteParams(_) | Self::Report { .. } | Self::SetUserAttr { .. } | Self::Pause => {
                Vec::new()
            }
        }
    }
}

/// Checks that a stored outbox record agrees with its map key and with the
/// terminal state of its trial.
///
/// `label` prefixes the conflict messages (`"outbox"`, `"sqlite outbox"`) so
/// each backend keeps its own error wording. Shared by every backend that
/// pages outbox records; it is not a stable API.
///
/// # Errors
///
/// [`Error::Conflict`] when `record.key` differs from `expected_key`, or when
/// the record's terminal outcome does not produce `state`.
#[doc(hidden)]
pub fn validate_outbox_terminal(
    label: &str,
    expected_key: OutboxKey,
    record: &OutboxRecord,
    state: TrialState,
) -> Result<()> {
    if record.key != expected_key {
        return Err(Error::Conflict(format!(
            "{label} map key does not match record key for {}:{}",
            expected_key.trial_id(),
            expected_key.epoch()
        )));
    }
    let outcome_state = match &record.terminal {
        TerminalOutcome::Complete(_) => TrialState::Complete,
        TerminalOutcome::Pruned(_) => TrialState::Pruned,
        TerminalOutcome::Failed(_) => TrialState::Failed,
    };
    if outcome_state != state {
        return Err(Error::Conflict(format!(
            "{label} {}:{} terminal outcome disagrees with trial state",
            record.key.trial_id(),
            record.key.epoch()
        )));
    }
    Ok(())
}

/// Checks that an outbox record agrees with its trial in state and in the
/// objective values its terminal outcome carries.
///
/// A complete outcome and a pruned outcome with values must carry the trial's
/// values (IEEE equality, so `-0.0` matches `0.0` as a backend may store it,
/// and every NaN matches every NaN). A pruned outcome without values keeps
/// whatever the trial holds, and
/// a failed outcome carries no values.
///
/// # Errors
///
/// [`Error::Conflict`] when the state or the carried values disagree.
pub(crate) fn validate_outbox_trial(record: &OutboxRecord, trial: &FrozenTrial) -> Result<()> {
    validate_outbox_terminal("outbox", record.key, record, trial.state)?;
    let carried = match &record.terminal {
        TerminalOutcome::Complete(values) => Some(values.as_slice()),
        TerminalOutcome::Pruned(values) => values.as_deref(),
        TerminalOutcome::Failed(_) => None,
    };
    let agrees = carried.is_none_or(|carried| {
        trial.values.as_deref().is_some_and(|stored| {
            stored.len() == carried.len()
                && stored.iter().zip(carried).all(|(a, b)| {
                    a.partial_cmp(b) == Some(cmp::Ordering::Equal) || (a.is_nan() && b.is_nan())
                })
        })
    });
    if agrees {
        return Ok(());
    }
    Err(Error::Conflict(format!(
        "outbox {}:{} terminal values disagree with trial values",
        record.key.trial_id(),
        record.key.epoch()
    )))
}

#[cfg(test)]
mod shared_invariant_tests {
    use super::{FencedMutation, TerminalOutcome};
    use crate::error::Error;
    use crate::id::{TrialId, WorkerId};
    use crate::storage::{FinalizationIntent, OutboxKey, OutboxPhase, OutboxRecord, StateBlob};
    use crate::trial::TrialState;

    fn blob() -> StateBlob {
        StateBlob::new("canonical", 1, serde_json::json!({}))
    }

    #[test]
    fn a_pause_carrying_either_canonical_state_replaces_it() {
        for (sampler_state, scheduler_state) in [(Some(blob()), None), (None, Some(blob()))] {
            let pause = FencedMutation::PauseWithState {
                sampler_state,
                scheduler_state,
            };
            assert!(
                super::mutation_replaces_canonical_state(&pause),
                "{pause:?}"
            );
        }
    }

    #[test]
    fn a_pause_carrying_no_state_leaves_canonical_state_alone() {
        let pause = FencedMutation::PauseWithState {
            sampler_state: None,
            scheduler_state: None,
        };
        assert!(!super::mutation_replaces_canonical_state(&pause));
        assert!(!super::mutation_replaces_canonical_state(
            &FencedMutation::Pause
        ));
    }

    #[test]
    fn named_trial_scope_id_accepts_every_canonical_kind() {
        for kind in [
            "checkpoint",
            "constraints",
            "estimate",
            "fan",
            "lineage",
            "replacement",
            "retry",
        ] {
            for raw in [0, 7, u64::MAX] {
                assert_eq!(
                    super::named_trial_scope_id(&format!("atune.{kind}.{raw}")),
                    Some(TrialId::new(raw)),
                    "atune.{kind}.{raw}"
                );
            }
        }
    }

    #[test]
    fn named_trial_scope_id_rejects_non_canonical_names() {
        for name in [
            "",
            "atune.fan.",
            "atune.fan",
            "atune.fan7",
            "atune.fan.07",
            "atune.fan.00",
            "atune.fan.+7",
            "atune.fan.-7",
            "atune.fan. 7",
            "atune.fan.7 ",
            "atune.fan.7.1",
            "atune.fan.7x",
            "atune.fan.18446744073709551616",
            "atune.checkpoints.7",
            "atune.constraint.7",
            "atune.unknown.7",
            "Atune.fan.7",
            "x.atune.fan.7",
        ] {
            assert_eq!(super::named_trial_scope_id(name), None, "{name:?}");
        }
    }

    fn record(key: OutboxKey, terminal: TerminalOutcome) -> OutboxRecord {
        OutboxRecord {
            key,
            terminal,
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::new(),
            completed_effects: Vec::new(),
        }
    }

    #[test]
    fn validate_outbox_terminal_accepts_agreeing_record() {
        let key = OutboxKey::new(TrialId::new(4), WorkerId::new(2), 3);
        for (terminal, state) in [
            (TerminalOutcome::Complete(vec![1.0]), TrialState::Complete),
            (TerminalOutcome::Pruned(None), TrialState::Pruned),
            (TerminalOutcome::Failed("boom".into()), TrialState::Failed),
        ] {
            super::validate_outbox_terminal("outbox", key, &record(key, terminal), state).unwrap();
        }
    }

    #[test]
    fn validate_outbox_terminal_rejects_key_mismatch_with_label() {
        let key = OutboxKey::new(TrialId::new(4), WorkerId::new(2), 3);
        let other = OutboxKey::new(TrialId::new(4), WorkerId::new(2), 5);
        let err = super::validate_outbox_terminal(
            "sqlite outbox",
            key,
            &record(other, TerminalOutcome::Pruned(None)),
            TrialState::Pruned,
        )
        .unwrap_err();
        let Error::Conflict(message) = err else {
            panic!("expected a conflict, got {err:?}");
        };
        assert_eq!(
            message,
            format!(
                "sqlite outbox map key does not match record key for {}:3",
                TrialId::new(4)
            )
        );
    }

    #[test]
    fn validate_outbox_terminal_rejects_state_disagreement_with_label() {
        let key = OutboxKey::new(TrialId::new(4), WorkerId::new(2), 3);
        for (terminal, state) in [
            (TerminalOutcome::Complete(vec![1.0]), TrialState::Pruned),
            (TerminalOutcome::Pruned(None), TrialState::Failed),
            (TerminalOutcome::Failed("boom".into()), TrialState::Complete),
            (TerminalOutcome::Pruned(None), TrialState::Running),
        ] {
            let err = super::validate_outbox_terminal("outbox", key, &record(key, terminal), state)
                .unwrap_err();
            let Error::Conflict(message) = err else {
                panic!("expected a conflict, got {err:?}");
            };
            assert_eq!(
                message,
                format!(
                    "outbox {}:3 terminal outcome disagrees with trial state",
                    TrialId::new(4)
                )
            );
        }
    }
}
