//! Public read-only observation API for the study viewer.

use crate::app;
use crate::data;
use crate::derived::Derived;

/// A read-only observation of one study in the viewer's display model.
///
/// The seam other crates use to show a study they own without handing the
/// viewer any mutable optimizer state: build it from a hydrated
/// [`StudySnapshot`](atune_core::study::StudySnapshot), rebuild it whenever the
/// owner takes a new snapshot, and paint it with the viewer's own charts. Each
/// chart's geometry is derived on its first paint and kept for the
/// observation's life, so repainting an unchanged observation derives nothing.
///
/// Two observations are equal when they observe equal studies; the kept
/// geometry is not part of an observation's value, and a clone starts without
/// it.
#[derive(Debug)]
pub struct StudyObservation {
    data: data::StudyData,
    derived: Derived,
}

impl StudyObservation {
    /// Builds the display model from one snapshot. `name` labels the study and
    /// `source` describes where the observation came from.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        source: impl Into<String>,
        snapshot: &atune_core::study::StudySnapshot,
    ) -> Self {
        Self {
            data: data::StudyData::observed(name.into(), source.into(), snapshot),
            derived: Derived::default(),
        }
    }

    /// The observed trials.
    #[must_use]
    pub fn view(&self) -> &atune_core::study::StudyView {
        &self.data.view
    }

    /// Paints the optimization-history chart (objective values and the
    /// best-so-far curve against trial number) into `rect`.
    pub fn paint_history(&self, ui: &egui::Ui, rect: egui::Rect) {
        app::paint_history(ui, rect, &self.data, &self.derived);
    }

    /// Paints the Pareto chart (every trial's two objective values, with the
    /// non-dominated front highlighted) into `rect`. A study without exactly
    /// two objectives shows a note instead.
    pub fn paint_pareto(&self, ui: &egui::Ui, rect: egui::Rect) {
        app::paint_pareto(ui, rect, &self.data, &self.derived);
    }
}

impl Clone for StudyObservation {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            derived: Derived::default(),
        }
    }
}

impl PartialEq for StudyObservation {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "system"))]
mod tests {
    use super::StudyObservation;
    use crate::data::StudyData;
    use crate::data::test_support::copy_fixture;
    use atune_core::id::StudyId;
    use atune_core::storage::{JournalStorage, Storage};
    use atune_core::study::StudyReader;
    use std::sync::Arc;

    /// An observation carries the view its charts paint and none of the
    /// analysis the viewer's other views read, which its owner would otherwise
    /// recompute on every snapshot.
    #[test]
    fn an_observation_skips_the_analysis_it_never_paints() {
        let fixture = copy_fixture("single.atj");
        let storage = Arc::new(
            JournalStorage::try_new_read_only(fixture.path()).expect("open copied fixture"),
        );
        let reader =
            StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, StudyId::new(0))
                .expect("hydrate copied canonical fixture");
        let snapshot = reader.snapshot();
        let loaded = StudyData::try_new("s".to_owned(), "f".to_owned(), snapshot)
            .expect("the viewer's own model");
        assert!(!loaded.importances.is_empty() && !loaded.findings.is_empty());

        let observation = StudyObservation::new("s", "f", snapshot);
        assert!(observation.data.importances.is_empty());
        assert!(observation.data.findings.is_empty());
        assert_eq!(observation.view(), &loaded.view);
        assert_eq!(observation.data.consistency, loaded.consistency);
        assert_eq!(observation.data.policies, loaded.policies);
        assert_eq!(observation.clone(), observation);
    }
}
