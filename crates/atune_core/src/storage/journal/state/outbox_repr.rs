//! Journal-only outbox encoding. Shared lifecycle serde remains legacy-compatible.
use crate::storage::journal::record::SafeF64;
use crate::storage::{
    FinalizationIntent, OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord, TerminalOutcome,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Serialize, Deserialize)]
#[serde(remote = "OutboxRecord")]
struct RecordDef {
    key: OutboxKey,
    #[serde(with = "terminal")]
    terminal: TerminalOutcome,
    phase: OutboxPhase,
    intent: FinalizationIntent,
    completed_effects: Vec<OutboxEffectKey>,
}

#[derive(Serialize)]
struct RecordRef<'record>(#[serde(with = "RecordDef")] &'record OutboxRecord);

#[derive(Deserialize)]
struct Record(#[serde(with = "RecordDef")] OutboxRecord);

pub(super) fn serialize<S: Serializer>(
    records: &[OutboxRecord],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(records.iter().map(RecordRef))
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<OutboxRecord>, D::Error> {
    Vec::<Record>::deserialize(deserializer)
        .map(|records| records.into_iter().map(|record| record.0).collect())
}

mod terminal {
    use super::{Deserialize, Deserializer, SafeF64, Serialize, Serializer, TerminalOutcome};

    // Existing arms keep exactly the shared v7 encoding. Only v8 emits
    // PrunedValues; floats follow the journal's non-finite grammar.
    #[derive(Serialize, Deserialize)]
    enum Repr {
        Complete(Vec<f64>),
        Pruned,
        Failed(String),
        PrunedValues(Vec<SafeF64>),
    }

    pub(super) fn serialize<S: Serializer>(
        outcome: &TerminalOutcome,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match outcome {
            TerminalOutcome::Complete(values) => Repr::Complete(values.clone()),
            TerminalOutcome::Pruned(None) => Repr::Pruned,
            TerminalOutcome::Pruned(Some(values)) => Repr::PrunedValues(SafeF64::wrap_all(values)),
            TerminalOutcome::Failed(reason) => Repr::Failed(reason.clone()),
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<TerminalOutcome, D::Error> {
        Ok(match Repr::deserialize(deserializer)? {
            Repr::Complete(values) => TerminalOutcome::Complete(values),
            Repr::Pruned => TerminalOutcome::Pruned(None),
            Repr::PrunedValues(values) => {
                TerminalOutcome::Pruned(Some(SafeF64::unwrap_all(&values)))
            }
            Repr::Failed(reason) => TerminalOutcome::Failed(reason),
        })
    }
}
