use crate::id::TrialNumber;

/// One trial on a single-objective study's best-so-far (incumbent) curve
/// ([`crate::study::StudyView::incumbent_curve`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IncumbentPoint {
    /// The trial's number.
    pub number: TrialNumber,
    /// The trial's objective value.
    pub value: f64,
    /// The incumbent value after counting this trial.
    pub best: f64,
}
