//! Chart geometry derived from one study, built on its first paint and kept.
//!
//! Nothing a view draws from an unchanged [`StudyData`] needs deriving again on
//! the next frame. A poisoned cache is bypassed: its geometry is rebuilt
//! on every use and never read through. One [`Derived`] serves exactly one
//! `StudyData`: its owner builds the two together, and whenever it changes the
//! data it calls [`Derived::forget`] — the viewer keeps one per loaded study and
//! never changes it, [`StudyObservation`](crate::StudyObservation) one per
//! observed study, kept across the snapshots it folds in.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::data::StudyData;
use crate::geometry::growth::BoundsGeometry;
use crate::geometry::history::HistoryGeometry;
use crate::geometry::lineage::LineageTree;
use crate::geometry::parallel::ParallelCoords;
use crate::geometry::pareto::ParetoGeometry;
use crate::geometry::slice::SliceGeometry;
use crate::geometry::{growth, history, lineage, parallel, pareto, slice};
use atune_core::study;
use core::mem;

/// Each view's geometry for one [`StudyData`], built on first use.
#[derive(Debug, Default)]
pub(crate) struct Derived {
    parameters: OnceLock<Vec<String>>,
    fanned: OnceLock<Vec<u64>>,
    history: OnceLock<Option<History>>,
    pareto: OnceLock<ParetoGeometry>,
    parallel: OnceLock<ParallelCoords>,
    lineage: OnceLock<LineageTree>,
    slices: Mutex<BTreeMap<String, Arc<Option<SliceGeometry>>>>,
    bounds: Mutex<BTreeMap<String, Arc<Option<BoundsGeometry>>>>,
}

/// The history view's geometry and the number of points it was built from.
#[derive(Debug)]
pub(crate) struct History {
    /// Completed trials on the chart.
    pub points: usize,
    /// Their markers and best-so-far line.
    pub geometry: HistoryGeometry,
}

impl Derived {
    /// Forgets what a change of its [`StudyData`] made stale: every view's
    /// geometry, except the history and Pareto charts' while `charts` is
    /// false (no charted value moved).
    pub(crate) fn forget(&mut self, charts: bool) {
        let kept = mem::take(self);
        if !charts {
            self.history = kept.history;
            self.pareto = kept.pareto;
        }
    }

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
    pub(crate) fn pareto(&self, data: &StudyData) -> &ParetoGeometry {
        self.pareto
            .get_or_init(|| pareto::pareto_geometry(&data.view))
    }

    /// The parallel-coordinates view's axes and lines for objective 0.
    pub(crate) fn parallel(&self, data: &StudyData) -> &ParallelCoords {
        self.parallel
            .get_or_init(|| parallel::parallel_coords(&data.view, 0))
    }

    /// The lineage view's tree.
    pub(crate) fn lineage(&self, data: &StudyData) -> &LineageTree {
        self.lineage
            .get_or_init(|| lineage::lineage_tree(&study::fork_lineage(&data.view)))
    }

    /// The slice view's geometry for `param` against objective 0; `None` when
    /// no completed trial set it.
    pub(crate) fn slice(&self, data: &StudyData, param: &str) -> Arc<Option<SliceGeometry>> {
        memo(&self.slices, param, || {
            let points = slice::slice_points(&data.view, param, 0);
            (!points.is_empty()).then(|| slice::slice_geometry(&points))
        })
    }

    /// The bounds-over-time view's geometry for `param`; `None` when no
    /// finished trial recorded a numeric range for it.
    pub(crate) fn bounds(&self, data: &StudyData, param: &str) -> Arc<Option<BoundsGeometry>> {
        memo(&self.bounds, param, || {
            let series = growth::bounds_series(&data.view, param);
            (!series.is_empty()).then(|| growth::bounds_geometry(&series))
        })
    }
}

/// The value cached under `key`, built by `build` the first time. A poisoned
/// cache is neither read nor updated: every call then builds afresh.
fn memo<T>(
    cache: &Mutex<BTreeMap<String, Arc<T>>>,
    key: &str,
    build: impl FnOnce() -> T,
) -> Arc<T> {
    let Some(mut cache) = cache.lock().ok() else {
        return Arc::new(build());
    };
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
    use crate::data::StudyData;
    use crate::demo;
    use crate::geometry::{growth, history, lineage, parallel, pareto, slice};
    use atune_core::study;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use std::{ptr, thread};

    /// Every view reads the same geometry on every frame, built once and equal
    /// to what the geometry functions return for the study's view.
    #[test]
    fn each_view_builds_its_geometry_once() {
        for data in demo::demo_studies() {
            let derived = Derived::default();
            let view = &data.view;

            let names = derived.parameter_names(&data);
            assert!(ptr::eq(names, derived.parameter_names(&data)));
            assert_eq!(names, data.parameter_names().as_slice());
            let fanned = derived.fanned_trials(&data);
            assert!(ptr::eq(fanned, derived.fanned_trials(&data)));
            assert_eq!(fanned, data.fanned_trials().as_slice());

            let points = history::history(view);
            match derived.history(&data) {
                Some(cached) => {
                    assert!(ptr::eq(cached, derived.history(&data).unwrap()));
                    assert_eq!(cached.points, points.len());
                    assert_eq!(cached.geometry, history::history_geometry(&points));
                }
                None => assert_eq!(points.len(), 0),
            }
            let front = derived.pareto(&data);
            assert!(ptr::eq(front, derived.pareto(&data)));
            assert_eq!(*front, pareto::pareto_geometry(view));
            let coords = derived.parallel(&data);
            assert!(ptr::eq(coords, derived.parallel(&data)));
            assert_eq!(*coords, parallel::parallel_coords(view, 0));
            let tree = derived.lineage(&data);
            assert!(ptr::eq(tree, derived.lineage(&data)));
            assert_eq!(*tree, lineage::lineage_tree(&study::fork_lineage(view)));

            let params_to_check = names.iter().map(String::as_str).chain(["absent"]);
            for param in params_to_check {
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

    /// Forgetting drops every view's geometry, or every view's but the
    /// history and Pareto charts' when no charted value moved.
    #[test]
    fn forgetting_drops_what_a_change_made_stale() {
        let studies = demo::demo_studies();
        let [single, double, _] = studies.as_slice() else {
            panic!("the demo has three studies");
        };
        let charted = |derived: &Derived, data: &StudyData| {
            (
                derived
                    .history(data)
                    .map(|history| history.geometry.clone()),
                derived.pareto(data).clone(),
            )
        };
        let fresh = |data: &StudyData| charted(&Derived::default(), data);
        assert_ne!(fresh(double), fresh(single));
        assert_ne!(double.parameter_names(), single.parameter_names());
        for charts in [false, true] {
            let mut derived = Derived::default();
            charted(&derived, double);
            derived.parameter_names(double);
            derived.forget(charts);

            assert_eq!(derived.parameter_names(single), single.parameter_names());
            let expected = if charts { fresh(single) } else { fresh(double) };
            assert_eq!(charted(&derived, single), expected, "charts {charts}");
        }
    }

    /// Poison disables the cache, including reads of entries completed
    /// before it.
    #[test]
    fn a_poisoned_memo_builds_without_reading_or_updating_the_cache() {
        let cache = Mutex::new(BTreeMap::new());
        let original = super::memo(&cache, "key", || 1_u8);
        thread::scope(|scope| {
            let cache = &cache;
            let poisoner = scope.spawn(move || {
                let _guard = cache.lock().unwrap();
                panic!("injected memo poison");
            });
            assert!(poisoner.join().is_err(), "the poisoner panics");
        });

        let first = super::memo(&cache, "key", || 2_u8);
        let second = super::memo(&cache, "key", || 3_u8);

        assert_eq!(*original, 1, "the healthy cache built the first value");
        assert_eq!(*first, 2, "the old entry must not be read through poison");
        assert_eq!(*second, 3, "the fallback must not cache its result");
        assert!(cache.is_poisoned(), "poison must not be cleared");
    }
}
