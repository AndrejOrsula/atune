# Feature reference

Enable optional algorithms and storage backends on the `atune` dependency.
It also exposes the two features from `atune_core`.

```toml
[dependencies]
atune = { version = "0.1", features = ["cmaes", "sqlite"] }
```

<!-- Begin auto-generated features -->

## `atune`

`crates/atune/Cargo.toml` defines 13 features and the `default` set.

`default = ["system"]` enables these crate features by default: `system`.

### `system` (on by default)

Forwards `atune_core`'s OS facilities. Disable for wasm-compatible builds.

Enables `atune_core/system`, `dep:same-file`, `dep:tempfile`, `dep:rustix`, `dep:exacl`, `dep:windows-permissions`.

### `conformance`

Exports the storage conformance suite (see `atune_core`).

Enables `atune_core/conformance`.

### `gp`

Gaussian-process expected-improvement sampler with stable analytic logEI (Ament et al. 2023). Uses `faer`; PB2 and CARBS build on this feature.

Enables `dep:faer`, `dep:rand`, `dep:rand_chacha`, `dep:serde`.

### `pb2`

Population-Based Bandit (PB2), a time-varying GP-UCB scheduler that emits `Decision::Fork`. Implies `gp` and adds no dependencies.

Enables `gp`.

### `carbs`

Cost-Aware pareto-Regional Bayesian Search (CARBS), a sampler for performance and cost objectives. Implies `gp` and adds no dependencies.

Enables `gp`.

### `cmaes`

Covariance Matrix Adaptation Evolution Strategy (CMA-ES) sampler, using `faer` for covariance eigendecomposition.

Enables `dep:faer`, `dep:rand`, `dep:rand_chacha`, `dep:serde`.

### `sqlite`

`SqliteStorage` using bundled SQLite. Builds require a C compiler, not a system SQLite library. Implies `system` for filesystem and clock access.

Enables `system`, `dep:rusqlite`, `dep:serde`, `dep:serde_json`.

### `importance`

Deterministic PED-ANOVA hyperparameter importance over completed trials.

Enables no other features or dependencies.

### `diagnose`

Enables `atune doctor` findings for open search spaces. Implies `importance` for the inert-parameter finding; JSON output supports CI checks.

Enables `importance`, `dep:serde`.

### `async`

Reserved for a future async ask/tell adapter; currently a no-op.

Enables no other features or dependencies.

### `optuna-compat`

Imports and exports Optuna journal files. RDB-SQLite export is provided by the separate `optuna-rdb` feature. Uses `serde_json` for round-tripping floats.

Enables `dep:serde_json`.

### `remote`

Newline-delimited JSON TCP storage client and `atune serve`. Disabled by default; wasm builds can compile it, but TCP is unavailable at runtime there.

Enables `dep:serde`, `dep:serde_json`.

### `optuna-rdb`

Exports Optuna RDB-SQLite databases with the schema mirrored from Optuna 5.0.0. Implies `optuna-compat` and `sqlite`; journal export remains separate.

Enables `optuna-compat`, `sqlite`.

## `atune_core`

`crates/atune_core/Cargo.toml` defines 2 features and the `default` set.

`default = ["system"]` enables these crate features by default: `system`.

### `system` (on by default)

Enables OS facilities: the system clock, parallel `optimize`, and journal storage. Disabling it keeps the crate compatible with `wasm32-unknown-unknown`.

Enables `dep:rustix`.

### `conformance`

Exports the storage conformance suite so other crates and out-of-tree storage backends can run it against their own implementations.

Enables no other features or dependencies.

<!-- End auto-generated features -->
