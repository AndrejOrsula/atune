//! Public read-only observation API for the study viewer.

use crate::app;
use crate::data;

/// A read-only observation of one study in the viewer's display model.
///
/// The seam other crates use to show a study they own without handing the
/// viewer any mutable optimizer state: build it from a hydrated
/// [`StudySnapshot`](atune_core::study::StudySnapshot), rebuild it whenever the
/// owner takes a new snapshot, and paint it with the viewer's own charts.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyObservation {
    data: data::StudyData,
}

impl StudyObservation {
    /// Builds the display model from one snapshot. `name` labels the study and
    /// `source` describes where the observation came from.
    ///
    /// # Errors
    ///
    /// An importance computation failure.
    pub fn try_new(
        name: impl Into<String>,
        source: impl Into<String>,
        snapshot: &atune_core::study::StudySnapshot,
    ) -> atune::Result<Self> {
        Ok(Self {
            data: data::StudyData::try_new(name.into(), source.into(), snapshot)?,
        })
    }

    /// The observed trials.
    #[must_use]
    pub fn view(&self) -> &atune_core::study::StudyView {
        &self.data.view
    }

    /// Paints the optimization-history chart (objective values and the
    /// best-so-far curve against trial number) into `rect`.
    pub fn paint_history(&self, ui: &egui::Ui, rect: egui::Rect) {
        app::paint_history(ui, rect, &self.data);
    }

    /// Paints the Pareto chart (every trial's two objective values, with the
    /// non-dominated front highlighted) into `rect`. A study without exactly
    /// two objectives shows a note instead.
    pub fn paint_pareto(&self, ui: &egui::Ui, rect: egui::Rect) {
        app::paint_pareto(ui, rect, &self.data);
    }
}
