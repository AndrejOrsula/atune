//! Deterministic model jobs shared by the sliced canvas and browser worker.

use crate::belief::{Belief, ModelMap, Prediction};
use crate::heatmap::Field;
use core::fmt;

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
    let values = (0..size)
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
pub trait ModelService: fmt::Debug {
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
