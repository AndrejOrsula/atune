//! Tree-structured Parzen Estimator sampling — the first learning sampler.
//!
//! TPE is the workhorse of modern black-box optimization and the sampler most
//! worth getting right. Unlike [`Random`](crate::sampler::Random) and
//! [`Grid`](crate::sampler::Grid) it **learns from history**: it fits two
//! density models over the parameters seen so far — `l(x)` over the trials that
//! did well, `g(x)` over the rest — and proposes the point that most improves
//! the ratio `l(x) / g(x)`.
//!
//! The whole algorithm is **in-house**. The reference clones under
//! `references/` (Optuna, the `tpe` crate, `rust-optimizer`) informed the
//! design; none of their code is used.
//!
//! # What this implementation does, and where it matches Optuna
//!
//! Six modelling settings are on by default, promoted together after paired
//! benchmark-suite runs showed the combination losing no problem to the
//! earlier default: the multivariate kernel, discrete kernels, log scoring,
//! the linear split, Optuna bandwidths, and sharpening. Each builder taking `false` restores its earlier behavior,
//! and all six together reproduce the earlier default's seeded output bit
//! for bit:
//!
//! ```
//! use atune_core::sampler::Tpe;
//!
//! let legacy = Tpe::new()
//!     .with_multivariate(false)
//!     .with_discrete_kernels(false)
//!     .with_log_scoring(false)
//!     .with_linear_split(false)
//!     .with_optuna_bandwidth(false)
//!     .with_sharpening(false);
//! assert!(!legacy.multivariate() && !legacy.sharpening());
//! ```
//!
//! | Ingredient | Default here | With the setting off | Optuna |
//! |---|---|---|---|
//! | startup | first `n_startup_trials` (default 10) are uniform random | — | same default |
//! | split quantile | [`with_linear_split`](Tpe::with_linear_split): `min(ceil(0.1·n), 25)` | `n_good = ceil(gamma·√n)`, `gamma = 0.25` | `TPESampler`'s default is the linear one; `hyperopt_default_gamma`, `min(ceil(0.25·√n), 25)`, is the sub-linear one with a cap |
//! | numeric density | adaptive truncated-Gaussian mixture + broad prior at 0.5 | — | same (adaptive Parzen) |
//! | numeric bandwidth | [`with_optuna_bandwidth`](Tpe::with_optuna_bandwidth): gaps among each estimator's observations, floor `width / min(100, n + 2)` per estimator | larger neighbour gap (prior mean included), floor `1/n` shared by `l` and `g` | Optuna's magic clip without endpoints |
//! | categorical density | weighted counts + uniform prior mass | — | same |
//! | recency weighting | old trials ramped from `1/n` to `1`, newest 25 flat | — | Optuna `default_weights` |
//! | candidates | `n_ei_candidates` (default 24) drawn from `l`, argmax of `log l − log g` | — | same default |
//! | multivariate | [`with_multivariate`](Tpe::with_multivariate): one mixture of product kernels per group | joint split, product of per-parameter marginals, joint candidate score | Optuna `multivariate=True` |
//! | sharpening | [`with_sharpening`](Tpe::with_sharpening), with the multivariate kernel: twice the candidates, half from a sharpened `l′`, scored by `log l′ − log g′` after 30 observations | none | none (atune's own) |
//! | integer, stepped and categorical kernels | [`with_discrete_kernels`](Tpe::with_discrete_kernels): grid-cell masses and Aitchison–Aitken kernels | snapped continuous kernel, weighted counts | Optuna's discrete truncated normal and categorical kernel |
//! | scoring arithmetic | [`with_log_scoring`](Tpe::with_log_scoring): `logsumexp`, no floor | linear mixture sum, floored before the logarithm | Optuna scores in log space |
//! | group decomposition | parameters partitioned by which trials recorded them | — | Optuna `group=True` |
//! | pending awareness | **constant liar**: running trials imputed with the worst objective | ignored | Optuna `constant_liar=True` |
//! | constraints | off; opt-in [`with_constraints`](Tpe::with_constraints): feasible trials first, then violating trials by [`compare_violations`](crate::pareto::compare_violations). Representable totals keep their existing order; finite-input overflow uses exact sums; `total_violation` may still return `+∞` | — | Optuna `constraints_func` |
//! | MOTPE split | off (multi-objective studies sample uniformly); opt-in [`with_hssp`](Tpe::with_hssp): nondomination rank fronts, HSSP at the partial front, uniform good-set component weights | — | Optuna 5 multi-objective TPE |
//!
//! ## The two splits
//!
//! The default linear-capped split, `min(ceil(0.1·n), 25)`, is
//! `TPESampler`'s own default. [`with_linear_split(false)`](Tpe::with_linear_split)
//! selects the sub-linear `ceil(gamma·√n)`, which keeps the "good" set small
//! and sharply focused as the study grows, so `l(x)` tracks the current best
//! region rather than diluting across a linearly-growing quantile; it was
//! atune's earlier default, and [`with_gamma`](Tpe::with_gamma) sets its
//! factor. It is Optuna's `hyperopt_default_gamma`, `min(ceil(0.25·√n), 25)`,
//! without the cap: the two agree while `ceil(gamma·√n) ≤ 25`, up to 10,000
//! ranked observations at the default `gamma`. The cap is left out because
//! the `false` builders restore the earlier default bit for bit.
//!
//! ## Group decomposition, precisely
//!
//! Two parameters are placed in the **same group** exactly when the set of
//! visible (`Complete`/`Pruned`) trials that recorded one is identical to the
//! set that recorded the other. Each group is modelled jointly (a shared
//! good/bad split over the trials that carry the whole group, then one
//! mixture of product kernels, or with the multivariate kernel off a Parzen
//! estimator per parameter); different groups are independent. A parameter
//! that no visible trial has recorded, or whose group has fewer than
//! `n_startup_trials` completed observations, falls back to a **uniform draw**,
//! bit-for-bit the one [`Random`](crate::sampler::Random) would make. For a
//! study with a declared [`SpaceSchema`](crate::space::SpaceSchema) — where
//! every trial records every parameter — this is a single group, i.e. ordinary
//! multivariate TPE.
//!
//! # Optuna kernels
//!
//! Three of the default settings bring the estimators close to Optuna's
//! (`optuna/samplers/_tpe/parzen_estimator.py`,
//! `probability_distributions.py`). Turning one off changes seeded output to
//! the earlier default behavior of that ingredient.
//!
//! - [`with_multivariate`](Tpe::with_multivariate) models each group with
//!   **one** mixture whose components are products of per-dimension kernels
//!   (Falkner et al., 2018, *BOHB*; Optuna `multivariate=True`), instead of a
//!   product of per-parameter mixtures. A candidate then scores well only
//!   where a single good trial sits close in every coordinate, so the search
//!   follows correlated valleys.
//! - [`with_discrete_kernels`](Tpe::with_discrete_kernels) models an integer
//!   or stepped parameter by the Gaussian's mass on each grid cell (Optuna's
//!   discrete truncated normal) instead of a continuous density snapped
//!   afterwards, and a categorical one by Aitchison–Aitken kernels
//!   (Aitchison and Aitken, 1976) with Optuna's smoothing
//!   `prior_weight / n_kernels` instead of plain weighted counts.
//! - [`with_log_scoring`](Tpe::with_log_scoring) evaluates every mixture as a
//!   `logsumexp` with no floor, so `log l(x) − log g(x)` stays finite and
//!   ordered where the linear sum underflows to the density floor.
//!
//! They compose, and they keep the per-trial seeding and the constant liar:
//! the candidate RNG and the gathered observations are the same in every
//! combination.
//!
//! # Pending awareness (the constant liar), wired through the loop
//!
//! [`StudyView::running`](crate::study::StudyView::running) exposes the trials
//! other workers have in flight. TPE imputes each of them with the **worst
//! objective observed so far** and folds them into the split as if they were
//! completed. Because the worst value lands them in the "bad" set `g(x)`, the
//! acquisition is *repelled* from regions already being explored, so N parallel
//! workers spread out instead of piling onto the same optimum. This is the
//! specific machinery the `rust-optimizer` crate built and never plumbed into
//! its loop; here it runs on every relative and independent decision, and a
//! test with real running trials in the view proves it moves the sample.
//!
//! The worst-value liar (rather than the running mean) is deliberate: it is the
//! conservative choice — it never makes an in-flight region look *attractive*,
//! only unattractive — which is exactly the repulsion a parallel sweep wants.
//!
//! # Constraints, when asked to read them
//!
//! By default TPE models the objective alone, so a region that scores well
//! but violates its constraints attracts the search as strongly as any other.
//! [`with_constraints(true)`](Tpe::with_constraints) makes the split
//! feasibility-first: trials whose recorded constraints
//! ([`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints),
//! **`≤ 0` satisfied**) all hold are ordered by objective ahead of every
//! violating trial, and violating trials are ordered by
//! [`total_violation`](crate::pareto::total_violation). The good set `l(x)` is
//! therefore drawn from feasible trials while any exist, and from the least
//! violating ones otherwise. A trial that recorded no constraints counts as
//! feasible, so a study that records none samples exactly as before. Pending
//! trials take the worst observed violation along with the worst objective.
//! The setting opts the sampler into
//! [`reads_constraints`](crate::sampler::Sampler::reads_constraints), which is what makes the
//! study attach constraint values to its ask-time view.
//!
//! # State is data, not object innards
//!
//! TPE keeps **no hidden mutable state**. Every decision is recomputed from the
//! [`StudyView`](crate::study::StudyView) it is handed, which is itself a fold
//! of storage. [`state`](crate::sampler::Sampler::state) therefore returns `None`, and
//! [`reseed`](crate::sampler::Sampler::reseed) is a no-op: the candidate RNG is keyed on
//! [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed), exactly
//! as the stateless samplers are. The consequence is the property that
//! matters: a study torn down and reopened (through
//! [`JournalStorage`](crate::storage::JournalStorage), say) **continues
//! identically**, because the reopened study replays the same history into the
//! same view and TPE draws the same conclusion. Nothing to persist means
//! nothing to desynchronize across processes.
//!
//! # Determinism
//!
//! TPE is **history-dependent**, so it does *not* get trial-number determinism
//! under parallelism: which trials
//! have completed — and therefore what `l` and `g` look like — depends on
//! completion order, which is thread scheduling. What it does promise:
//!
//! - **single-worker determinism** — one worker, a fixed seed, an empty
//!   template queue: the whole trace is reproducible, because each trial's
//!   candidates are seeded from its number and the history it sees is fixed;
//! - **replayability** — a parallel run's journal replays to exactly the study
//!   that ran, and parallelism cannot corrupt TPE's "state" because it has
//!   none.
//!
//! Both are asserted by this module's tests.
// Design provenance:
// the determinism contract — `docs/concepts/determinism.md`.

mod config;
mod joint;
pub(crate) mod math;
mod model;
mod motpe;
mod observe;
mod parzen;

pub use config::Tpe;
