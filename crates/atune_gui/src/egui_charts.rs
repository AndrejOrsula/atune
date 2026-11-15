//! The egui renderer of a [`StudyObservation`]: the viewer's own history and
//! Pareto charts, painted from the observation's data.
//!
//! [`StudyObservation`] is the renderer-neutral seam: its owner builds and
//! updates it from `atune_core` snapshots and reads it through `atune_core`
//! types, and its own API names no egui type. Painting it is this extension
//! trait, an opt-in capability the owner imports where it draws.

use crate::app;
use crate::observation::StudyObservation;

/// Paints a [`StudyObservation`] with the viewer's egui charts. Each chart's
/// geometry is derived on its first paint and kept until an
/// [`update`](StudyObservation::update) moves what it plots.
pub trait EguiChartsExt {
    /// Paints the optimization-history chart (objective values and the
    /// best-so-far curve against trial number) into `rect`.
    fn paint_history(&self, ui: &egui::Ui, rect: egui::Rect);

    /// Paints the Pareto chart (every trial's two objective values, with the
    /// non-dominated front highlighted) into `rect`. A study without exactly
    /// two objectives shows a note instead.
    fn paint_pareto(&self, ui: &egui::Ui, rect: egui::Rect);
}

impl EguiChartsExt for StudyObservation {
    fn paint_history(&self, ui: &egui::Ui, rect: egui::Rect) {
        let (data, derived) = self.charted();
        app::paint_history(ui, rect, data, derived);
    }

    fn paint_pareto(&self, ui: &egui::Ui, rect: egui::Rect) {
        let (data, derived) = self.charted();
        app::paint_pareto(ui, rect, data, derived);
    }
}
