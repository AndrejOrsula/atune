//! Pure chart geometry: data → normalized coordinates, no window, no GPU.
//!
//! Every function here is a pure function of a [`StudyView`](atune_core::study::StudyView)
//! (or the small derived inputs the app precomputes) that returns coordinates in
//! a normalized `[0, 1]` plot box with **y pointing up**. The eframe app maps
//! that box onto a screen [`egui::Rect`]; keeping the two apart is exactly what
//! makes the charts unit-testable with no window and no GPU — the same split
//! `atune report` uses for its inline-SVG geometry and `atune top` uses for its
//! `render_into`.
//!
//! The submodules are one per view, in priority order: [`history`], [`bands`]
//! (the unique multi-seed view), [`parallel`], [`importance`], [`pareto`],
//! [`lineage`] (the unique PBT tree) and [`slice`] — plus [`growth`], the
//! open-search-space bounds-over-time strip.

pub(crate) mod bands;
pub(crate) mod growth;
pub(crate) mod history;
pub(crate) mod importance;
pub(crate) mod lineage;
pub(crate) mod parallel;
pub(crate) mod pareto;
mod shared;
pub(crate) mod slice;

// Keep the point and app-used normalization helpers at their original paths.
pub(crate) use shared::{P, index_fraction, norm};
