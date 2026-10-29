use crate::id::TrialNumber;

/// One trial on a single-objective study's best-so-far (incumbent) curve
/// ([`crate::study::StudyView::incumbent_curve`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IncumbentPoint {
    /// The trial's number.
    pub number: TrialNumber,
    /// The trial's own objective value.
    pub value: f64,
    /// The incumbent's objective value once this trial is counted.
    pub best: f64,
}
