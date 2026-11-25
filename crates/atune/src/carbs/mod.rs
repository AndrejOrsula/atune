//! CARBS (Fetterman et al. 2023), a cost-aware Bayesian optimization sampler,
//! enabled by `carbs` (which implies `gp`). It searches a performance/cost
//! Pareto frontier.
//!
//! # Objective contract
//!
//! A study must declare exactly two objectives: performance in either direction
//! and cost in `Minimize` direction. By default, performance is objective 0
//! and cost objective 1; [`Carbs::with_cost_objective`] selects another cost
//! index. Cost is the objective's reported value, not elapsed wall time. Invalid
//! objective layouts return [`Error::Sampler`].
//!
//! <a id="the-cost-convention-cost-is-a-declared-objective"></a>
//!
//! # Model and search
//!
//! The performance GP is always fit. Cost-aware mode also fits a log-cost GP
//! and a per-cost Pareto-baseline GP. [`with_cost_aware(false)`](Carbs::with_cost_aware) disables
//! both and uses the best-performance trials as acquisition origins. Candidates
//! are sampled in Gaussian balls around the frontier and scored by expected
//! improvement.
//!
//! <a id="where-it-lives-and-why"></a>
//! <a id="the-three-gaussian-processes-following-carbspymodelpy"></a>
//! <a id="the-acquisition"></a>
//!
//! # Supported data and spaces
//!
//! Training uses completed trials with finite performance, finite positive cost,
//! and encodable values for every modeled axis. Constraint feasibility is not a
//! training filter. CARBS models float and integer axes and draws categorical
//! and boolean axes independently. A declared space with no float or integer axis
//! returns [`Error::Sampler`]. A define-by-run study has no declared relative
//! axes, so its parameters use independent draws. The reference's success-
//! probability GP and cost-quantile clamp are not implemented.
//!
//! <a id="v1-scope"></a>
//!
//! # Determinism
//!
//! CARBS recomputes its model from completed history for each decision. Fixed-
//! seed single-worker runs are reproducible; parallel runs are replayable.
//!
//! [`Error::Sampler`]: crate::Error::Sampler

mod acquisition;
mod sampler;

pub use acquisition::expected_improvement;
pub use sampler::{
    COST_INDEX, Carbs, DEFAULT_CANDIDATES_PER_ORIGIN, DEFAULT_SEARCH_RADIUS,
    MAX_CANDIDATES_PER_ORIGIN, MAX_TRAIN, MIN_WARMUP, PERF_INDEX, log_cost,
};
