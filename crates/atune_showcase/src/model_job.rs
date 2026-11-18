//! Deterministic model jobs shared by the sliced canvas and browser worker.

use crate::belief::{Belief, ModelMap, Prediction};
use crate::heatmap::Field;
use core::fmt::Debug;

/// The run generation, completed trial count, and map a model describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelKey {
    /// Run generation.
    pub generation: u64,
    /// Number of completed trials.
    pub completed: usize,
    /// Model map being sampled.
    pub map: ModelMap,
}

/// A completed raster, before the canvas shades and uploads it.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRaster {
    /// Number of fitted training points.
    pub points: usize,
    /// Square raster side length.
    pub size: usize,
    /// Samples in [`Field::row`] order.
    pub values: Vec<f64>,
}

/// The map resolution used by both execution paths.
#[must_use]
pub const fn size(points: usize) -> usize {
    if points > 128 { 48 } else { 64 }
}

/// Fits training pairs and samples every row, retaining the model for hover.
/// Returns `None` when the pairs cannot train a model or the size is zero.
#[must_use]
pub fn fit(
    map: ModelMap,
    size: usize,
    inputs: &[Vec<f64>],
    targets: &[f64],
) -> Option<(Belief, ModelRaster)> {
    if size == 0 {
        return None;
    }
    let belief = Belief::new_with_training_data(inputs, targets)?;
    let values: Vec<f64> = (0..size)
        .flat_map(|row| Field::row(size, row, |unit| belief.sample(map, unit)))
        .collect();
    let raster = ModelRaster {
        points: belief.points(),
        size,
        values,
    };
    Some((belief, raster))
}

/// The exact posterior mean and standard deviation for a hover query.
#[must_use]
pub fn hover(belief: &Belief, unit: [f64; 2]) -> Prediction {
    belief.predict(unit)
}

/// Work accepted by an optional model service.
#[derive(Debug)]
pub enum ModelRequest {
    /// Fit a model and sample its map.
    Fit {
        /// State being sampled.
        key: ModelKey,
        /// Unit-square training points in trial order.
        inputs: Vec<Vec<f64>>,
        /// Completed objective values in the same order.
        targets: Vec<f64>,
    },
    /// Read the model retained by the service.
    Hover {
        /// Model being read.
        key: ModelKey,
        /// Exact unit-square pointer position.
        unit: [f64; 2],
    },
}

impl ModelRequest {
    /// A fit of `targets` at the unit-square points `flat` lists as `x, y`
    /// pairs, or `None` unless `flat` holds one finite point per target.
    #[must_use]
    pub fn fit_from_flat(key: ModelKey, flat: &[f64], targets: Vec<f64>) -> Option<Self> {
        if flat.len() != targets.len() * 2 || flat.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let (points, _) = flat.as_chunks::<2>();
        let inputs: Vec<Vec<f64>> = points.iter().map(|point| point.to_vec()).collect();
        Some(Self::Fit {
            key,
            inputs,
            targets,
        })
    }
}

/// A service result, tagged so stale models and pointer readings are ignored.
#[derive(Debug)]
pub enum ModelReply {
    /// Finished map, or no model when too few points or fitting failed.
    Fit {
        /// State sampled.
        key: ModelKey,
        /// Unshaded samples and fitted point count.
        raster: Option<ModelRaster>,
    },
    /// Exact hover reading, or `None` if the service no longer owns this key.
    Hover {
        /// Model read.
        key: ModelKey,
        /// Position read.
        unit: [f64; 2],
        /// Mean and standard deviation.
        prediction: Option<Prediction>,
    },
}

/// Optional off-thread executor. Errors permanently select the inline path.
/// Implementations wake the canvas when a reply or failure arrives.
pub trait ModelService: Debug {
    /// Sends one request. An error means the service is unavailable.
    ///
    /// # Errors
    /// Returns an error if the service cannot accept work.
    fn request(&mut self, request: ModelRequest) -> Result<(), String>;

    /// Drains available replies without blocking.
    ///
    /// # Errors
    /// Returns an error if the service has failed.
    fn poll(&mut self) -> Result<Vec<ModelReply>, String>;
}

#[cfg(test)]
mod tests {
    use super::{ModelKey, ModelRequest};
    use crate::belief::ModelMap;

    const KEY: ModelKey = ModelKey {
        generation: 3,
        completed: 2,
        map: ModelMap::Mean,
    };

    /// Flat coordinates pair up into one unit-square point per target.
    #[test]
    fn a_fit_pairs_flat_coordinates_into_points() {
        let request = ModelRequest::fit_from_flat(KEY, &[0.1, 0.2, 0.3, 0.4], vec![1.0, 2.0]);
        let Some(ModelRequest::Fit {
            key,
            inputs,
            targets,
        }) = request
        else {
            panic!("expected a fit request, got {request:?}");
        };
        assert_eq!(key, KEY);
        assert_eq!(inputs, [vec![0.1, 0.2], vec![0.3, 0.4]]);
        assert_eq!(targets, [1.0, 2.0]);
    }

    /// A fit whose coordinates do not give each target exactly one point, or
    /// that holds a non-finite coordinate, is refused.
    #[test]
    fn a_malformed_fit_is_refused() {
        for (flat, targets) in [
            (vec![0.1, 0.2, 0.3], vec![1.0, 2.0]),
            (vec![0.1, 0.2, 0.3, 0.4], vec![1.0]),
            (vec![0.1, f64::NAN], vec![1.0]),
            (vec![f64::INFINITY, 0.2], vec![1.0]),
        ] {
            assert!(
                ModelRequest::fit_from_flat(KEY, &flat, targets.clone()).is_none(),
                "{flat:?} for {targets:?}"
            );
        }
    }
}
