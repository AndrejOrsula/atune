# Prior art

Most atune capabilities exist elsewhere. This table compares selected features
and links to source locations; it does not rank tools.

## How the table was built

The comparison uses the versions shown below. Features and names can change
between releases, so follow the links to check current behavior.

| Tool | Version or source snapshot |
|---|---|
| [Optuna](https://github.com/optuna/optuna) | `5.0.0.dev` |
| [Syne Tune](https://github.com/syne-tune/syne-tune) | `0.15.0` |
| [SMAC3](https://github.com/automl/SMAC3) | `2.4.0` |
| [`optimizer`](https://crates.io/crates/optimizer) (Rust) | `1.0.1` |
| [rustuna](https://github.com/optuna/rustuna) (Rust) | [`aa68144`](https://github.com/optuna/rustuna/tree/aa681448f722407915b1fb979bb79fbee818296d) |
| atune | This repository's source |

**"none found" describes this comparison.** A capability may use another name
or appear in a plugin or example. The rustuna column links to a source commit;
it describes that snapshot, not every rustuna release.

Optuna's matrix version is a `.dev` snapshot; [Benchmarks](benchmarks.md) uses
released 4.9.0 for a separate measurement.

## The matrix

| Capability | Optuna 5.0.0.dev | Syne Tune 0.15.0 | SMAC3 2.4.0 | `optimizer` 1.0.1 | rustuna `aa68144` | atune |
|---|---|---|---|---|---|---|
| Core in a compiled language | Python package | Python package | Python package | Rust crate | [Rust crates](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/Cargo.toml) | Rust crate |
| Space as a declarative object, separate from the objective | `optuna.distributions` (per parameter) | `syne_tune.config_space` | `ConfigSpace` | `Parameter` trait | [`Distribution`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/distribution.rs#L8) (per parameter) | `SpaceSchema`, space DSL strings |
| Space derived from the program's own config type | none found | none found | none found | `#[derive(Categorical)]` (enum choices only) | none found (no proc-macro crate among the [workspace members](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/Cargo.toml)) | `#[derive(Space)]` |
| Suggest a parameter inside the objective (define-by-run) | `Trial.suggest_float` | none found | none found | `Trial::suggest_param` | [`Trial::suggest_float`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/trial.rs#L153) | `TrialCtx::suggest_f64` |
| Successive halving / Hyperband | `SuccessiveHalvingPruner`, `HyperbandPruner` | `AsynchronousSuccessiveHalving` | `smac.intensifier.hyperband` | `pruner/successive_halving.rs` | none found ([`trial.rs`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/trial.rs#L305-L306): "does not currently provide pruner support") | `AshaPruner`, `HyperbandPruner` |
| Pause, resume and fork a running trial | none found | `PopulationBasedTraining` | none found | none found | none found (no scheduler module in [`rustuna_core`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/lib.rs)) | `Pbt`, `FreezeThaw` |
| DEHB | none found | none found in the package (named in its docs) | none found | none found | none found ([`rustuna_sampler`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_sampler/src/lib.rs) has `nsgaii`, `qmc`, `tpe`) | `Dehb` |
| Several seeds per configuration, aggregated | none found | none found | `n_seeds` (multi-fidelity facade) | none found | none found (no seed protocol on [`Study`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/study.rs#L67)) | `SeedProtocol` |
| A held-out seed set used only after the search | none found | none found | none found | none found | none found (no seed protocol on [`Study`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/study.rs#L67)) | `SeedProtocol::with_test_seeds` |
| Append-only journal storage | `JournalStorage` | none found | none found | `JournalStorage` | [`JournalStorage`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_storage/src/journal/storage.rs#L34) | `JournalStorage` (append-only between online compactions) |
| Ask/tell from a shell, for a program in any language | `optuna ask`, `optuna tell` | none found | none found | none found | none found (library [`Study::ask`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/study.rs#L142) and [`Study::tell`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/study.rs#L277); no binary target, no `[project.scripts]` in [`pyproject.toml`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_pyo3/pyproject.toml)) | `atune ask`, `atune tell` |
| Hyperparameter importance | `PedAnovaImportanceEvaluator` | none found | none found | `optimizer::fanova` | [`PedAnovaImportanceEvaluator`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_importance/src/ped_anova.rs#L69) | `param_importances` |
| Multi-objective optimisation | `NSGAIISampler` | `optimizer/schedulers/multiobjective` | `smac.multi_objective` | `multi_objective.rs` | [`NsgaiiSampler`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_sampler/src/nsgaii.rs#L60) | `Nsga2` |
| Tuning inside a single training run | none found | none found | none found | none found | none found (no such API on [`Study`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/study.rs#L67)) | `OnlineTuner` |
| Declared bounds that grow during the study | none found | none found | none found | none found | none found ([`Distribution`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_core/src/distribution.rs#L8) bounds are fixed `low`/`high`) | `Open`, `suggest_open_f64` |
| Core builds for a browser target | none found | none found | none found | none found | [`rustuna_js`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_js/build.sh): `wasm32-unknown-unknown`, `wasm-bindgen --target web`; [CI job](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/.github/workflows/checks_js.yml) on pull requests touching `rustuna_js/` or `rustuna_core/src/` | `wasm32-unknown-unknown`, checked on every change |

## What is not in the table, and why

The table covers general-purpose optimisers with comparable scope and available
source. It omits:

- **Ray Tune** is the most significant absence: atune's scheduler/searcher
  interface follows its separation. No local checkout was available, so its
  cells remain unchecked and omitted.
- **Ax/BoTorch, nevergrad, hyperopt, Vizier, NePS, HEBO** cover parts of the
  field—acquisition functions, gradient-free algorithms, service architecture,
  or prior-guided multi-fidelity—rather than the framework scope here.
- **goptuna** is an Optuna port in Go, but mostly restates its capability set.
  **rustuna**, also an Optuna reimplementation, is included because its Rust
  core and chosen Optuna subset (including no pruners) make a distinct column.
- **Managed services** (Weights & Biases sweeps, Katib, Determined) are not
  libraries and differ in operating model.

## What atune took from which

Sources of atune's design:

- **Optuna** supplies the storage contract: race-safe trial numbering, immutable
  finished trials, storage-coordinated workers, and an append-only journal with
  periodic snapshots. Its relative/independent sampling split supports
  model-based sampling over define-by-run spaces. atune
  reads and writes its journal format ([Optuna interop](../howto/optuna-interop.md)).
- **Ray Tune** supplies the separate scheduler and searcher objects, and
  schedulers that pause, resume and mutate trials rather than only stop them.
- **SMAC3**, through ConfigSpace, supplies a serialisable search-space object
  separate from the objective, shaping atune's `SpaceSchema` and DSL. atune
  deliberately keeps conditionals as define-by-run control flow instead of
  adopting schema-level *conditionals* ([search spaces](../concepts/search-spaces.md)).
- **Syne Tune** informed the choice of schedulers.
- **`optimizer`** is the Rust framework atune's interfaces were designed
  against. Its parameters are construction-ordered, not name-keyed, and its
  per-parameter sampler API cannot express joint sampling or return errors.
- **kurobako**, Optuna's benchmarking tool, runs the [benchmarks](benchmarks.md).

## Where to go next

| If you want to | Go to |
|---|---|
| What atune does that is unusual, stated as capability | [Why atune](why-atune.md) |
| Measurements against Optuna, with reproduction commands | [Benchmarks](benchmarks.md) |
| Why the RL-oriented features exist | [RL evidence](rl-evidence.md) |
| To move an existing Optuna study across | [Optuna interop](../howto/optuna-interop.md) |
| The capabilities themselves, in one list | [Catalog](../reference/catalog.md) |
