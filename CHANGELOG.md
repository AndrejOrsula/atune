# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) — which
before 1.0 means that a **minor** bump may break any API.

<!-- --8<-- [start:body] -->

## \[Unreleased\]

### Added

- **TPE parity settings**: `Tpe` gains opt-in `with_multivariate`
  (one mixture of product kernels), `with_discrete_kernels` (grid-cell masses
  and Aitchison–Aitken categorical kernels), `with_log_scoring` (log-space
  mixtures), and `with_hssp` (Optuna 5's multi-objective split with
  hypervolume subset selection). Each is off by default, so seeded output is
  unchanged; Python `Tpe` takes them as keywords.

- **Exact hypervolume and subset selection**: `pareto::hypervolume_wfg` (WFG,
  any number of objectives, bit-identical to `hypervolume` up to three) and
  `pareto::hssp` (greedy hypervolume subset selection with the exact 2-D case).

- **Benchmark problems and TPE scale arm**: ZDT3, ZDT4, ZDT6, DTLZ1 and
  DTLZ3–DTLZ7 join the multi-objective suite (`MoProblem::suite`) with exact or
  refined distance to the true front; `atune-overhead --sampler tpe` times
  TPE per ask.

- **CMA-ES modes**: opt-in `Cmaes::with_active` (negative weights),
  `with_separable` (sep-CMA-ES), `with_margin` (CMA-ES with Margin for integer
  and stepped axes), and `with_warm_start` (WS-CMA-ES from source trials),
  aligned with the `cmaes` package and Optuna; Python `CmaEs` takes
  `use_separable_cma`, `with_margin`, `active` and `source_trials`.

- **Scrambled QMC and NSGA-III**: `Qmc::with_scramble(seed)` and
  `Qmc::halton()` (default unscrambled Sobol output unchanged), and a new
  `Nsga3` sampler with Das–Dennis reference-point niching. Python `Qmc` takes
  `qmc_type`, `scramble` and `seed`; `atune.samplers.Nsga3` is new.

- **Conditional PED-ANOVA**: `PedAnova::with_conditional` scores parameters
  that only some trials record (Optuna 5's default evaluator); off by default.
  Python `Study.param_importance(conditional=True)`.

- **GP-EI model depth**: opt-in `GpEi::with_ard` (per-axis
  lengthscales under Optuna's prior), `with_constraints` (log EI plus
  per-constraint feasibility GPs), `with_pending_points` (kriging believer on
  running trials), `with_mixed_space` (Hamming kernel and discrete search) and
  `with_multi_objective` (log EHVI); off by default, so seeded output is
  unchanged. Python `GpEi` takes them as keywords.

- **Cost-aware auto routing**: `auto_sampler_with` and
  `AutoSamplerSettings::with_gp_cost_budget` route to GP only while a
  deterministic per-ask cost estimate fits the budget, then to TPE; the default
  routing is unchanged. Python `Auto` takes `gp_cost_budget`.

- **PB2 model fixes and Python `Pb2`**: the trial-level `Pb2` scheduler gains
  six opt-in settings, off by default so seeded output is unchanged:
  estimated observation noise, interval-counted GP time, per-interval segment
  observations including roots, start fitness as a GP input, sibling
  diversity, and a trust region. `atune.schedulers.Pb2` binds the scheduler
  with all of its keywords.

- **Python resource budgets**: `create_study(resource_unit=...)` stores what a
  reported step counts (`"steps"`, the environment-step default, `"episodes"`,
  `"walltime"`, or a custom name), `Study.resource_unit` reads it back, and a
  reopen refuses a conflicting unit. `Study.optimize(max_resource=...)` is a
  per-call cooperative budget on the fork-aware fidelity charge the resource
  ledger totals, so a population run can be capped in environment transitions.

- **Storage overhead benchmarks**: `atune-overhead` compares sequential Random
  ask/suggest/tell on memory, journal, and SQLite with pinned Optuna 5.0.0 and
  rustuna 0.1.1 Python references. Versioned JSON records median/IQR, wall
  time, storage counts, and environment identity; smoke tests cover cleanup.

- **Python in-run population controllers**: `atune.pb2.InRunPopulation` and
  `atune.pb2.Ipbt`, with numeric distribution dicts, seeded Rust decisions,
  host action/lineage dicts, lossless `StateBlob` snapshot bytes and restore.
  The wheel enables `pb2`; GP decisions release the GIL. Generated `pb2.pyi`
  describes constructors, settings and methods. Learners and checkpoints stay
  with the host; the trial-level `Pb2` scheduler remains unbound.

- **IPBT controller** (`pb2`): `atune::pb2::Ipbt` coordinates fixed population
  slots with initial/restart oversampling, smoothed and slow-progress
  stagnation tests, archived winners, shrink-and-perturb weight actions,
  doubled training intervals, restart-level Bayesian proposals, deterministic
  reports, and versioned snapshot/restore. Defaults follow IPBT revision
  `827b7c7`; module documentation records paper/code differences and the Rust
  GP/search approximations. The host owns checkpoints; the trial-level adapter
  waits for fixed population slots.

- **Restarts and recipes for population training**: schedulers may return
  `Decision::Restart` with `RestartMode::Fresh` (the donor's configuration,
  no checkpoint) or `RestartMode::ShrinkPerturb` (the donor's checkpoint, to be
  shrunk and perturbed by the objective); `Pbt` and `Pb2` restart only when
  given `with_restart`. Fork and restart children record an `atune.lineage`
  provenance blob with their fork step and restart seed, read through
  `TrialCtx::restart` or the `ATUNE_RESTART_*` subprocess variables, and shown
  as restart edges by `Study::lineage`. `Study::recipe`, Python
  `Study.recipe`, and `atune recipe` export a leaf's root-to-leaf schedule as
  versioned `atune.recipe` JSON. The fidelity budget no longer charges a fork
  child again for the steps it inherited.

- **Final-stage estimands and a resource ledger for population training**:
  beside `Study::reevaluate`, `Study::evaluate_checkpoints` evaluates each
  top-k trial's latest checkpoint without training and `Study::replay_recipes`
  retrains its recipe, both under the test seeds and returning a
  `FinalReport`. The objective reads `TrialCtx::evaluation` and
  `TrialCtx::recipe` (a subprocess reads `ATUNE_EVALUATE` plus
  `ATUNE_CHECKPOINT` or `ATUNE_RECIPE`); replicates persist in a version-1
  `atune.estimate` record reused only for the same seeds and source, leaving
  trial values and test fans untouched. `Study::resource_ledger` reports each
  trial's trained, lineage, and age resource and its stored evaluation
  replicates. Python gains `Study.evaluate_checkpoints`,
  `Study.replay_recipes`, `Study.resource_ledger`, `Trial.evaluation`,
  `Trial.recipe`, `Trial.restart`, and `Pbt(restart=, shrink=, noise=)`.

- **Python surface**: named finite constraints and constraint-aware TPE;
  `directions=`; lazy recognition of an already-imported `optuna.TrialPruned`;
  seedless `GpEi`, `Auto`, and `Carbs` factories; declared `search_space=` for
  joint GP/population proposals; immutable `create_trial`
  history, `Study.add_trial(s)`, and `MaxTrialsCallback`. NumPy is optional
  through `atune[dataframe]`. The migration example exercises these paths and
  the guide puts atune's raising `report` in its first mapping table.

- **Optuna 5.0.0 interoperability**: UTC-aware journal timestamps, canonical
  system constraints in journal/RDB exports, named constraints and rustuna 0.1.1
  string-attr journal imports. Discard operations keep trials visible and
  are reported; empty parameter names and inconsistent constraint schemas are
  explicitly refused. A hashed Python lock and fail-closed CI round trips cover
  constrained multi-objective exports and NSGA-II/TPE continuation.

- **The study model.** Studies, trials and the ask/tell loop, with budgets,
  bounded retries, typed failure records, and thread-parallel optimisation.
  Multi-objective studies with Pareto fronts, hypervolume and constraints.

- **Search spaces**, three ways into one engine: `#[derive(Space)]` on a
  configuration struct, a TOML `[space]` overlay for a program that already reads
  TOML, and define-by-run `suggest_*` calls inside the objective. Parameters are
  keyed by name and carry a typed value model.

- **Open search spaces**: a range declared `open` (any of the three spellings
  above, `suggest_open_f64`/`suggest_open_float` in code, or
  `around(c, times=n)` for a centre with no hard bounds) grows during the study
  when the best trials crowd its edge — bounded by an explicit limit, an
  expansion cap, a failure veto with rollback, and the zero line; every decision
  is a study event, every trial records the range it was actually drawn from,
  and samplers that cannot follow a moving bound are refused at `create`.

- **Samplers**: random, grid, quasi-random (Sobol), TPE, DEHB, NSGA-II, and —
  behind cargo features — CMA-ES, Gaussian-process expected improvement (in the
  log domain), and a cost-aware sampler. A rule-based picker chooses among them
  when asked to.

- **Schedulers** that pause, resume and fork rather than only prune: median,
  ASHA, Hyperband, Wilcoxon and a patience decorator, plus population-based
  training, PB2 and a freeze-thaw scheduler. PBT and PB2 also take a whole
  synchronized population in one batched report and decide every member from
  one snapshot; a malformed batch is refused before any member is decided.

- **In-run populations** (`pb2` feature): `pb2::InRunPopulation` decides PBT or
  PB2 exploits for members that share one training process — replay, lanes, or
  a world model — without storage, with feasibility as a constraint, lineage as
  the exported schedule, and snapshot/restore. PB2 proposals stay in a trust
  region around the donor by default. `TvGp::fit_noisy` estimates observation
  noise alongside the forgetting rate.

- **The multi-seed protocol**: several tune seeds per trial with paired common
  random numbers, per-seed results retained, a choice of aggregate including the
  interquartile mean, a disjoint test-seed set, and a final re-evaluation stage
  that reports the tune-versus-test gap.

- **An in-loop tuner** that adapts hyperparameters between updates of a single
  training run, cheap enough for a real-time loop. Each round's callback gets
  its own seeded random stream, derived from the tuner's persisted seed and the
  round number.

- **Storage**: in-memory, an append-only journal (format version 5, with a
  documented compatibility rule and a committed golden), SQLite, and a storage
  server that remote workers share over TCP. A conformance suite that any
  out-of-tree backend can be held to.

- **Optuna interoperability**: journal import and export, and an RDB export, so
  an existing Optuna dashboard keeps working.

- **A command-line tool** (`atune`) with thirteen subcommands, which tunes any
  program that takes its settings as arguments or environment variables and
  prints a number.

- **A study doctor** (`atune doctor`, behind the `diagnose` feature as a
  library): findings that likely cost you budget — crowded bounds, scale
  mismatches, inert parameters, a stopped open-space side and which brake
  stopped it — each with evidence and a paste-ready fix.

- **A Python package** built with PyO3 and maturin, shipped as `abi3-py310`
  wheels with a type stub.

- **A study viewer** (`atune_gui`), native and in the browser, with per-seed band
  curves and a population-based-training lineage tree among its views.

- **A live browser demo** (`atune_showcase`) on the documentation site: seeded
  runs of every sampler under every scheduler on four standard functions.

- **Determinism as a tested contract**: identical results across thread counts,
  and identical results across the Rust and Python surfaces, compared as raw
  `f64` bits by a cross-language parity gate.

- **Hyperparameter importance** (PED-ANOVA), closed-form and deterministic.

- **A documentation site** whose reference pages are generated from the code and
  whose every program listing is a real file that CI runs.

- **A spacedeck executor** (`SpacedeckExecutor`) that runs each trial's program
  on a host spacedeck places, with the same parameter handshake, prune exit and
  objective parsing as a local subprocess.

- **Run controls and refinements for RL loops**: a cooperative stop handle and
  an optional target value, both checked before every ask; constraint-aware
  TPE; rung-synchronous multi-seed fans whose replicates keep their own
  checkpoints; a final-step horizon and an opt-in seeded tie policy for PBT
  and PB2; held-out re-evaluation that ranks feasibility first and reuses a
  matching stored test set; and exclusive-owner failover. Python takes
  `Pbt(horizon=, tie_break=)` and `fan_sync_steps=`/`target_value=` on
  `create_study` and `load_study`; `atune run` takes `--target-value`.

<!-- --8<-- [end:body] -->
