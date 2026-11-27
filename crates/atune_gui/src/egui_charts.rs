//! Paint a [`StudyObservation`] with the viewer's history and Pareto charts.
//!
//! The owner builds and updates [`StudyObservation`] from `atune_core`
//! snapshots. Its API uses `atune_core` types and exposes no egui types. Import
//! this extension trait where the charts are drawn.

use crate::app;
use crate::observation::StudyObservation;
use egui::Ui;

/// Paints a [`StudyObservation`] with the viewer's egui charts. Each chart's
/// geometry is derived on first paint and kept until
/// [`update`](StudyObservation::update) changes what it plots.
pub trait EguiChartsExt {
    /// Paints the optimization-history chart (objective values and the
    /// best-so-far curve against trial number) into `rect`.
    fn paint_history(&self, ui: &Ui, rect: egui::Rect);

    /// Paints the Pareto chart (every trial's two objective values, with the
    /// non-dominated front highlighted) into `rect`. A study without exactly
    /// two objectives shows a note instead.
    fn paint_pareto(&self, ui: &Ui, rect: egui::Rect);
}

impl EguiChartsExt for StudyObservation {
    fn paint_history(&self, ui: &Ui, rect: egui::Rect) {
        let (data, derived) = self.charted();
        app::paint_history(ui, rect, data, derived);
    }

    fn paint_pareto(&self, ui: &Ui, rect: egui::Rect) {
        let (data, derived) = self.charted();
        app::paint_pareto(ui, rect, data, derived);
    }
}
