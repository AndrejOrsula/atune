use serde::{Deserialize, Serialize};

/// Scheduler behavior that the scripted CLI can reconstruct exactly in a new
/// process.
///
/// The marker is deliberately narrow. `Unsupported` covers pruning, stateful,
/// custom, and legacy-ambiguous schedulers; the CLI must never substitute a
/// [`crate::scheduler::NopScheduler`] for any of those cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ScriptedSchedulerCapability {
    /// The scheduler is exactly [`crate::scheduler::NopScheduler`].
    Nop,
    /// The scheduler cannot be reconstructed by scripted `ask`/`tell`.
    Unsupported,
}
