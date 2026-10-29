/// Why a run is paused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseReason {
    /// The user pressed Pause (or stepped manually).
    User,
    /// The page was hidden; the run waits for an explicit Resume.
    Hidden,
}

/// Where a run is in its lifecycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// Created, no trial run yet.
    Ready,
    /// Advancing one trial per tick.
    Running,
    /// Stopped between transactions.
    Paused(PauseReason),
    /// The trial budget is spent.
    Done,
    /// A suggestion, evaluation, or study write failed; the run stopped.
    Failed(String),
}

impl Status {
    /// A short, stable identifier (`ready`, `running`, `paused`, `done`,
    /// `failed`).
    #[must_use]
    pub const fn slug(&self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Running => "running",
            Self::Paused(_) => "paused",
            Self::Done => "done",
            Self::Failed(_) => "failed",
        }
    }
}
