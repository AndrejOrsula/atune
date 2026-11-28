# Environment variables

`atune run` starts your program once per trial. It passes the trial identity
and requested parameters in the environment, then reads the objective from the
last line of standard output.

A child can receive `ATUNE_CHECKPOINT` for a fork, shrink-and-perturb restart,
resume or checkpoint evaluation. Only restart children get `ATUNE_RESTART_*`.
`ATUNE_EVALUATE` and `ATUNE_RECIPE` apply when the final-stage estimand evaluates
a top-ranked trial.

<!-- Begin auto-generated environment -->

atune documents **18** environment variables. It also uses 74 internal variables for tests and tools. `crates/atune_dev/env_public.toml` lists both groups; an unlisted variable stops the build.

The first 14 are set on each trial's child process. Scripts can read them without an atune library.

### `ATUNE_STUDY`

Declared as `ENV_STUDY` in `crates/atune_core/src/exec/environment.rs`; set by atune on a trial's child process.

The child's study name.

### `ATUNE_TRIAL`

Declared as `ENV_TRIAL` in `crates/atune_core/src/exec/environment.rs`; set by atune on a trial's child process.

The child's storage-global trial id.

### `ATUNE_TRIAL_WORKER`

Declared as `ENV_TRIAL_WORKER` in `crates/atune_core/src/exec/environment.rs`; set by atune on a trial's child process.

The child's lifecycle owner id.

Together with `ENV_TRIAL_EPOCH`, this lets a child continue only the exact operation handed to it. Storage revalidates both values on every mutation; a trial id alone is not an ownership capability.

### `ATUNE_TRIAL_EPOCH`

Declared as `ENV_TRIAL_EPOCH` in `crates/atune_core/src/exec/environment.rs`; set by atune on a trial's child process.

The child's lifecycle ownership epoch.

A reclaim advances this value, so a delayed child cannot report or finish work after a successor has taken ownership.

### `ATUNE_TRIAL_NUMBER`

Declared as `ENV_TRIAL_NUMBER` in `crates/atune_core/src/exec/environment.rs`; set by atune on a trial's child process.

The child's per-study trial number.

### `ATUNE_SEED`

Declared as `ENV_SEED` in `crates/atune_core/src/exec/environment.rs`; set by atune on a trial's child process.

The child's per-trial objective seed.

### `ATUNE_CHECKPOINT`

Declared as `ENV_CHECKPOINT` in `crates/atune_core/src/exec/environment.rs`; set by atune on a trial's child process.

Checkpoint reference for the child to restore.

Set for a fork or `ShrinkPerturb` restart when its donor has a checkpoint, or for a resumed trial when it has a checkpoint ([population-based training](../howto/population-based-training.md)). A fork or restart gets its donor's latest reference; a resumed trial gets its own latest reference. The value is a run-directory path, artifact id, or another reference the child can restore from, such as oniro's `run_training_resume`. atune passes the reference without reading its contents. `Fresh` restarts and ordinary trials do not receive this variable.

### `ATUNE_RESTART_MODE`

Declared as `ENV_RESTART_MODE` in `crates/atune_core/src/exec/environment.rs`.

Restart child's mode: `fresh` or `shrink_perturb`.

Set only for the first run of a [restart](../howto/population-based-training.md) child, beside `ENV_RESTART_SEED`. A `fresh` child has no `ENV_CHECKPOINT` and re-initializes from scratch; a `shrink_perturb` child loads `ENV_CHECKPOINT`, then shrinks the weights by `ENV_RESTART_SHRINK` and adds noise of scale `ENV_RESTART_NOISE`. Absent for every other trial, plain forks and resumes included.

### `ATUNE_RESTART_SEED`

Declared as `ENV_RESTART_SEED` in `crates/atune_core/src/exec/environment.rs`.

Seed for a restart child's re-initialization or perturbation noise.

Set with `ENV_RESTART_MODE`; derived from the study seed and the child's trial number, so it is reproducible.

### `ATUNE_RESTART_SHRINK`

Declared as `ENV_RESTART_SHRINK` in `crates/atune_core/src/exec/environment.rs`.

Shrink factor for a shrink-and-perturb child, in `(0, 1]`.

Set only when `ENV_RESTART_MODE` is `shrink_perturb`.

### `ATUNE_RESTART_NOISE`

Declared as `ENV_RESTART_NOISE` in `crates/atune_core/src/exec/environment.rs`.

Noise scale for a shrink-and-perturb child; finite and non-negative.

Set only when `ENV_RESTART_MODE` is `shrink_perturb`.

### `ATUNE_EVALUATE`

Declared as `ENV_EVALUATE` in `crates/atune_core/src/exec/environment.rs`.

Final-stage estimand computed by a held-out evaluation: `checkpoint` or `recipe`.

Set only during `Study::evaluate_checkpoints`, where the child loads `ENV_CHECKPOINT` (the trial's latest checkpoint) and evaluates it without training, and `Study::replay_recipes`, where it trains afresh following `ENV_RECIPE`. Absent for live trials and for a `reevaluate` replay.

### `ATUNE_RECIPE`

Declared as `ENV_RECIPE` in `crates/atune_core/src/exec/environment.rs`.

Recipe for a recipe-replay evaluation, as single-line `atune.recipe` version-1 JSON.

Set only when `ENV_EVALUATE` is `recipe`; the bytes are those the estimate record stores as its source.

### `ATUNE_PARAM_` (a prefix)

Declared as `DEFAULT_PARAM_PREFIX` in `crates/atune_core/src/exec/environment.rs`.

The default prefix for exported parameter environment variables.

With `crate::exec::Subprocess::export_params` a parameter `lr` is set as `ATUNE_PARAM_lr`. The prefix is non-empty by default so a parameter cannot silently clobber an inherited variable such as `PATH`.

### `SPACEDECK_CLI`

Declared as `ENV_SPACEDECK_CLI` in `crates/atune_core/src/exec/environment.rs`; read by atune in `crates/atune_core/src/exec/spacedeck.rs`.

Names the `spacedeck` executable `crate::exec::SpacedeckExecutor` invokes, when the default — `spacedeck` on `PATH` — is not the one to use. Read once, when the executor is built; `crate::exec::SpacedeckExecutor::cli_path` overrides it.

### `ATUNE_JOURNAL`

Set by atune in `crates/atune_cli/src/run.rs`; read by atune in `crates/atune_cli/src/common.rs`.

Default study path for `atune ask` and `atune tell` when `--study` is omitted. `atune run` passes it to each trial child. Read commands require `--study`. Defined in `crates/atune_cli/src/common.rs`.

### `ATUNE_SAMPLER`

Declared as `ENV_SAMPLER` in `crates/atune_cli/src/common.rs`; set by atune in `crates/atune_cli/src/run.rs`.

Sampler identity inherited by a scripted child of `atune run`.

### `RUST_LOG`

Declared as `ENV_LOG_FILTER` in `crates/atune_cli/src/lib.rs`.

The diagnostics filter of the `atune` binary, in `tracing-subscriber`'s `EnvFilter` directive syntax (for example `RUST_LOG=atune=debug`).

Unset or unparsable, the CLI emits no diagnostics. Set, it writes structured diagnostics to stderr only, so stdout protocols — the value `atune ask` prints, `--format json` — stay unchanged.

<!-- End auto-generated environment -->
