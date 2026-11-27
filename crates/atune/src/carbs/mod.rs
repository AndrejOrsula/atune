//! CARBS (Fetterman et al. 2023) is a cost-aware Bayesian optimization sampler.
//! The `carbs` feature enables it and implies `gp`. It seeks strong performance
//! at low cost, measured by a declared objective.
//!
//! # Objective contract
//!
//! A study must declare exactly two objectives: performance in either direction
//! and cost to minimize. Performance defaults to objective 0 and cost to
//! objective 1; [`Carbs::with_cost_objective`] selects another cost index. Cost
//! is the reported objective value, not elapsed wall time. Invalid layouts
//! return [`Error::Sampler`].
//!
//! <a id="the-cost-convention-cost-is-a-declared-objective"></a>
//!
//! # Model and search
//!
//! CARBS always fits a performance GP. Cost-aware mode also fits a log-cost GP
//! and a per-cost Pareto baseline. Disable cost-aware mode with
//! [`Carbs::with_cost_aware`] to use the best-performance trials as search
//! origins. Candidates near the frontier are scored by expected improvement.
//!
//! <a id="where-it-lives-and-why"></a>
//! <a id="the-three-gaussian-processes-following-carbspymodelpy"></a>
//! <a id="the-acquisition"></a>
//!
//! # Supported data and spaces
//!
//! CARBS fits completed trials with finite performance, finite positive cost,
//! and encodable values for every modeled axis. It does not filter trials by
//! constraint feasibility. Float and integer axes are modeled; categorical and
//! boolean axes are sampled independently. A declared space without a float or
//! integer axis returns [`Error::Sampler`]. In define-by-run studies, parameters
//! are sampled independently until a relative space is available. The reference
//! implementation's success-probability GP and cost-quantile clamp are not
//! implemented.
//!
//! <a id="v1-scope"></a>
//!
//! # Determinism
//!
//! CARBS rebuilds its model from completed history for each decision. Fixed-seed
//! single-worker runs are reproducible; parallel runs are replayable.
//!
//! [`Error::Sampler`]: crate::Error::Sampler

mod acquisition;
mod sampler;

pub use acquisition::expected_improvement;
pub use sampler::{
    COST_INDEX, Carbs, DEFAULT_CANDIDATES_PER_ORIGIN, DEFAULT_SEARCH_RADIUS,
    MAX_CANDIDATES_PER_ORIGIN, MAX_TRAIN, MIN_WARMUP, PERF_INDEX, log_cost,
};
