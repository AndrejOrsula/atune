use crate::common;
use atune::storage::{OutboxRecord, SnapshotConsistency};

/// Formats one pending outbox record for text/UI renderers. Effect ids are
/// stable acknowledgement keys, not operations to execute.
pub(crate) fn pending_finalization_text(record: &OutboxRecord) -> String {
    let completed = if record.completed_effects.is_empty() {
        "none".to_owned()
    } else {
        record
            .completed_effects
            .iter()
            .map(|key| key.effect_id().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "trial {} · worker {} · epoch {} · phase {:?} · completed effects: {completed}",
        record.key.trial_id().get(),
        record.key.worker().get(),
        record.key.epoch(),
        record.phase,
    )
}

/// Returns the exceptional observer state that a read surface must expose.
/// Atomic observations with no pending finalization are intentionally silent,
/// preserving the established output for the normal path.
pub(crate) fn observer_status_lines(
    consistency: SnapshotConsistency,
    pending: &[OutboxRecord],
) -> Vec<String> {
    let mut lines = Vec::new();
    if consistency == SnapshotConsistency::BestEffort {
        lines.push("snapshot consistency: BestEffort (may span concurrent writes)".to_owned());
    }
    lines.extend(
        pending
            .iter()
            .filter(|record| !record.phase.is_done())
            .map(|record| {
                format!(
                    "pending finalization: {}",
                    pending_finalization_text(record)
                )
            }),
    );
    lines
}

/// Formats exceptional observer state for a human-readable terminal stream.
pub(crate) fn observer_status_text(
    consistency: SnapshotConsistency,
    pending: &[OutboxRecord],
) -> String {
    use core::fmt::Write as _;
    let mut output = String::new();
    for line in observer_status_lines(consistency, pending) {
        let _ = writeln!(output, "observer: {line}");
    }
    output
}

/// Emits exceptional observer state on stderr, leaving machine-readable
/// stdout and exported files unchanged.
pub(crate) fn emit_observer_status(consistency: SnapshotConsistency, pending: &[OutboxRecord]) {
    for line in observer_status_lines(consistency, pending) {
        common::write_stderr_line(&format!("atune observer: {line}"));
    }
}
