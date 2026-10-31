//! Chart geometry derived from one study, built on its first paint and kept.
//!
//! A [`StudyData`] never changes once built, so nothing a view draws from it
//! needs deriving again on the next frame. One [`Derived`] serves exactly
//! one `StudyData`: its owner builds the two together and never mutates the
//! data afterwards — the viewer keeps one per loaded study,
//! [`StudyObservation`](crate::StudyObservation) one per snapshot.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::data::StudyData;
use crate::geometry::{growth, history, lineage, parallel, pareto, slice};

/// Each view's geometry for one [`StudyData`], built on first use.
#[derive(Debug, Default)]
pub(crate) struct Derived {
    parameters: OnceLock<Vec<String>>,
    fanned: OnceLock<Vec<u64>>,
    history: OnceLock<Option<History>>,
    pareto: OnceLock<pareto::ParetoGeometry>,
    parallel: OnceLock<parallel::ParallelCoords>,
    lineage: OnceLock<lineage::LineageTree>,
    slices: Mutex<BTreeMap<String, Arc<Option<slice::SliceGeometry>>>>,
    bounds: Mutex<BTreeMap<String, Arc<Option<growth::BoundsGeometry>>>>,
}

/// The history view's geometry and the number of points it was built from.
#[derive(Debug)]
pub(crate) struct History {
    /// Completed trials on the chart.
    pub points: usize,
    /// Their markers and best-so-far line.
    pub geometry: history::HistoryGeometry,
}

impl Derived {
    /// [`StudyData::parameter_names`].
    pub(crate) fn parameter_names(&self, data: &StudyData) -> &[String] {
        self.parameters.get_or_init(|| data.parameter_names())
    }

    /// [`StudyData::fanned_trials`].
    pub(crate) fn fanned_trials(&self, data: &StudyData) -> &[u64] {
        self.fanned.get_or_init(|| data.fanned_trials())
    }

    /// The history view's geometry; `None` before any trial completed.
    pub(crate) fn history(&self, data: &StudyData) -> Option<&History> {
        self.history
            .get_or_init(|| {
                let points = history::history(&data.view);
                (!points.is_empty()).then(|| History {
                    points: points.len(),
                    geometry: history::history_geometry(&points),
                })
            })
            .as_ref()
    }

    /// The Pareto view's geometry.
    pub(crate) fn pareto(&self, data: &StudyData) -> &pareto::ParetoGeometry {
        self.pareto
            .get_or_init(|| pareto::pareto_geometry(&data.view))
    }

    /// The parallel-coordinates view's axes and lines for objective 0.
    pub(crate) fn parallel(&self, data: &StudyData) -> &parallel::ParallelCoords {
        self.parallel
            .get_or_init(|| parallel::parallel_coords(&data.view, 0))
    }

    /// The lineage view's tree.
    pub(crate) fn lineage(&self, data: &StudyData) -> &lineage::LineageTree {
        self.lineage
            .get_or_init(|| lineage::lineage_tree(&atune_core::study::fork_lineage(&data.view)))
    }

    /// The slice view's geometry for `param` against objective 0; `None` when
    /// no completed trial set it.
    pub(crate) fn slice(&self, data: &StudyData, param: &str) -> Arc<Option<slice::SliceGeometry>> {
        memo(&self.slices, param, || {
            let points = slice::slice_points(&data.view, param, 0);
            (!points.is_empty()).then(|| slice::slice_geometry(&points))
        })
    }

    /// The bounds-over-time view's geometry for `param`; `None` when no
    /// finished trial recorded a numeric range for it.
    pub(crate) fn bounds(
        &self,
        data: &StudyData,
        param: &str,
    ) -> Arc<Option<growth::BoundsGeometry>> {
        memo(&self.bounds, param, || {
            let series = growth::bounds_series(&data.view, param);
            (!series.is_empty()).then(|| growth::bounds_geometry(&series))
        })
    }
}

/// The value cached under `key`, built by `build` the first time. A poisoned
/// lock still holds only complete entries, so it is read through.
fn memo<T>(
    cache: &Mutex<BTreeMap<String, Arc<T>>>,
    key: &str,
    build: impl FnOnce() -> T,
) -> Arc<T> {
    let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(value) = cache.get(key) {
        return Arc::clone(value);
    }
    let value = Arc::new(build());
    cache.insert(key.to_owned(), Arc::clone(&value));
    value
}

#[cfg(test)]
mod tests {
    use super::Derived;
    use crate::demo;
    use crate::geometry::{growth, history, lineage, parallel, pareto, slice};
    use std::sync::Arc;

    /// Every view reads the same geometry on every frame, built once and equal
    /// to what the geometry functions return for the study's view.
    #[test]
    fn each_view_builds_its_geometry_once() {
        for data in demo::demo_studies() {
            let derived = Derived::default();
            let view = &data.view;

            let names = derived.parameter_names(&data);
            assert!(std::ptr::eq(names, derived.parameter_names(&data)));
            assert_eq!(names, data.parameter_names().as_slice());
            let fanned = derived.fanned_trials(&data);
            assert!(std::ptr::eq(fanned, derived.fanned_trials(&data)));
            assert_eq!(fanned, data.fanned_trials().as_slice());

            let points = history::history(view);
            match derived.history(&data) {
                Some(cached) => {
                    assert!(std::ptr::eq(cached, derived.history(&data).unwrap()));
                    assert_eq!(cached.points, points.len());
                    assert_eq!(cached.geometry, history::history_geometry(&points));
                }
                None => assert!(points.is_empty()),
            }
            let front = derived.pareto(&data);
            assert!(std::ptr::eq(front, derived.pareto(&data)));
            assert_eq!(*front, pareto::pareto_geometry(view));
            let coords = derived.parallel(&data);
            assert!(std::ptr::eq(coords, derived.parallel(&data)));
            assert_eq!(*coords, parallel::parallel_coords(view, 0));
            let tree = derived.lineage(&data);
            assert!(std::ptr::eq(tree, derived.lineage(&data)));
            assert_eq!(
                *tree,
                lineage::lineage_tree(&atune_core::study::fork_lineage(view))
            );

            for param in names.iter().map(String::as_str).chain(["absent"]) {
                let cut = derived.slice(&data, param);
                assert!(Arc::ptr_eq(&cut, &derived.slice(&data, param)));
                let points = slice::slice_points(view, param, 0);
                let expected = (!points.is_empty()).then(|| slice::slice_geometry(&points));
                assert_eq!(*cut, expected, "slice of {param}");

                let strip = derived.bounds(&data, param);
                assert!(Arc::ptr_eq(&strip, &derived.bounds(&data, param)));
                let series = growth::bounds_series(view, param);
                let expected = (!series.is_empty()).then(|| growth::bounds_geometry(&series));
                assert_eq!(*strip, expected, "bounds of {param}");
            }
        }
    }
}
