//! The read snapshot samplers and schedulers see, [`StudyView`].
//!
//! A crate-private module rather than part of `study`, so the sampler and
//! scheduler seams can name the view without importing the module that drives
//! them: it depends on the domain modules (`error`, `id`, `pareto`,
//! `space`, `trial`, `direction`) and on `storage` only for [`Cursor`], and not
//! on `study`. The public paths are unchanged: `study::{StudyView,
//! IncumbentPoint}` re-export them.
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
