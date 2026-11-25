# Prior art

Most of atune's capabilities predate it. This page records **where each lives**
in comparable tools.

This is a citation table, not a scoreboard or recommendation: relevance depends
on what you are tuning. Each cell names the symbol, module or facility that
provides that capability and serves as its evidence.

## How the table was built

Every cell outside the rustuna column was checked on **2026-07-30** against a
local checkout of the tool's own source, by reading the file that defines the
symbol named in the cell. The version is whatever that checkout reports about
itself:

| Tool | Version checked | Where the version came from |
|---|---|---|
| [Optuna](https://github.com/optuna/optuna) | `5.0.0.dev` | `optuna/version.py` in a checkout of the development branch |
| [Syne Tune](https://github.com/syne-tune/syne-tune) | `0.15.0` | the `syne_tune/version` file |
| [SMAC3](https://github.com/automl/SMAC3) | `2.4.0` | `smac/__init__.py` |
| [`optimizer`](https://crates.io/crates/optimizer) (Rust) | `1.0.1` | its `Cargo.toml` |
| [rustuna](https://github.com/optuna/rustuna) (Rust) | commit `aa68144`, untagged | `git rev-parse` in the checkout; see below |
| atune | `0.1.0`, unreleased | this repository |

**"none found" describes the search, not the tool.** The capability was not
located in that version's source under the names searched; it may exist through
a plugin, example, or another name. Use the edit link to suggest one.

The *declared bounds that grow during the study* row was checked on
**2026-08-25** against the same four checkouts. SMAC3's commented-out
`smac/main/old/` trust-region experiment moves a local *subspace* inside the
declared box; it does not expand the bounds.

The rustuna column was checked on **2026-10-11** against commit
`aa681448f722407915b1fb979bb79fbee818296d` on rustuna's `main` branch, committed
2026-10-05, and every cell in it links the file at that commit. The commit is
not a release: `git tag --contains aa68144` prints nothing. At that commit the
workspace [`Cargo.toml`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/Cargo.toml) declares `0.1.0-dev` and the Python
package's [`pyproject.toml`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_pyo3/pyproject.toml) declares
`0.2.0.dev`. The `python-v0.1.1` tag, whose `pyproject.toml` declares `0.1.1`,
sits on the separate `release-python-v0.1.1` branch, which left `main` at
`d7ac17c`; `aa68144` is ten commits past that point on `main` and does not
descend from the tag. So the column describes `main` shortly after the 0.1.1
Python release, not the release itself.

Optuna's matrix version is a `.dev` snapshot; [Benchmarks](benchmarks.md) uses
released 4.9.0 for a separate measurement.

## The matrix

| Capability | Optuna 5.0.0.dev | Syne Tune 0.15.0 | SMAC3 2.4.0 | `optimizer` 1.0.1 | rustuna `aa68144` | atune 0.1.0 |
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
| Core builds for a browser target | none found | none found | none found | none found | [`rustuna_js`](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/rustuna_js/build.sh): `wasm32-unknown-unknown`, `wasm-bindgen --target web`; [CI job](https://github.com/optuna/rustuna/blob/aa681448f722407915b1fb979bb79fbee818296d/.github/workflows/checks_js.yml) on pull requests touching `rustuna_js/` or `rustuna_core/src/` | `wasm32-unknown-unknown`, gated on every change |

## What is not in the table, and why

Selection rule: comparable-scope, general-purpose optimisers with source
checkouts available for citation. Relevant tools without a checkout are absent:

- **Ray Tune** is the most significant absence: atune's scheduler/searcher seam
  follows its separation. No local checkout was available, so its cells remain
  unchecked and omitted.
- **Ax/BoTorch, nevergrad, hyperopt, Vizier, NePS, HEBO** each cover part of the
  surface — acquisition functions, gradient-free algorithm zoos, service
  architecture, prior-guided multi-fidelity — rather than the whole framework
  shape this table is about.
- **goptuna** is an Optuna port in Go, but mostly restates its capability set.
  **rustuna**, also an Optuna reimplementation, is included because its Rust
  core and chosen Optuna subset (including no pruners) make a distinct column.
- **Managed services** (Weights & Biases sweeps, Katib, Determined) are not
  libraries; comparing them would cover operating models, not capabilities.

## What atune took from which

Attribution, since the table above does not carry it:

- **Optuna** supplies the storage contract atune's backends implement: race-safe
  trial numbering, immutable finished trials, storage-coordinated workers and
  an append-only journal with periodic snapshots. Its relative/independent
  sampling split supports model-based sampling over define-by-run spaces. atune
  reads and writes its journal format ([Optuna interop](../howto/optuna-interop.md)).
- **Ray Tune** supplies the separate scheduler and searcher objects, and
  schedulers that pause, resume and mutate trials rather than only stop them.
- **SMAC3**, through ConfigSpace, supplies a serialisable search-space object
  separate from the objective, shaping atune's `SpaceSchema` and DSL. atune
  deliberately keeps conditionals as define-by-run control flow instead of
  adopting schema-level *conditionals* ([search spaces](../concepts/search-spaces.md)).
- **Syne Tune**'s scheduler zoo guided which schedulers to implement.
- **`optimizer`** is the Rust framework atune's seams were designed against. Its
  lessons include construction-order rather than name-keyed parameters and a
  per-parameter sampler API that cannot express joint sampling or return errors.
- **kurobako**, Optuna's benchmark harness, drives [Benchmarks](benchmarks.md).

## Where to go next

| If you want to | Go to |
|---|---|
| What atune does that is unusual, stated as capability | [Why atune](why-atune.md) |
| Measurements against Optuna, with reproduction commands | [Benchmarks](benchmarks.md) |
| Why the RL-oriented features exist | [RL evidence](rl-evidence.md) |
| To move an existing Optuna study across | [Optuna interop](../howto/optuna-interop.md) |
| The capabilities themselves, in one list | [Catalog](../reference/catalog.md) |
