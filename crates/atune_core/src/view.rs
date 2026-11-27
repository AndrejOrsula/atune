//! The read snapshot available to samplers and schedulers, [`StudyView`].
//!
//! This crate-private module lets the sampler and scheduler seams refer to the
//! view without depending on `study`. It depends on domain modules
//! (`error`, `id`, `pareto`, `space`, `trial`, and `direction`), and on
//! `storage` only for [`Cursor`]. The public paths remain
//! `study::{StudyView, IncumbentPoint}`.
//!
//! [`Cursor`]: crate::storage::Cursor

mod incumbent_point;
mod study_view;
#[cfg(test)]
#[path = "view/tests.rs"]
mod tests;
mod trials;
pub use incumbent_point::IncumbentPoint;
pub use study_view::StudyView;
