# Write a sampler

A sampler chooses trial parameters through the same public trait as built-ins.

[`examples/rust/custom_sampler.rs`](https://github.com/AndrejOrsula/atune/blob/main/examples/rust/custom_sampler.rs)
implements stratified uniform search and checks it over 64 trials. CI runs it
with `cargo dev run-examples`; run it locally with
`cargo run -p atune --example custom_sampler`.

!!! note "One tab, not two — implementing the trait is a Rust exercise"
    The Python bindings expose sampler handles built in Rust, not a route from
    Python classes to the trait. Implement the sampler in Rust, then use it from
    either language; this example has no Python implementation.

## What the trait asks for

The trait has nine methods: four required and five with defaults suited to
stateless samplers:

| Method | Required | What it does |
|---|---|---|
| `infer_relative_space` | yes | Names the joint space to sample at once. Usually this is the study's declared schema. Define-by-run studies infer it from history and may fail. An empty schema means *sample everything independently*. |
| `sample_relative` | yes | Draws the whole space at once, so the sampler can model correlations between parameters. Must bind every parameter in the space and nothing else. |
| `sample_independent` | yes | Draws one parameter the relative space did not cover: the fallback for define-by-run code that suggests a name nobody has seen. |
| `reseed` | yes | Reseeds *auxiliary* randomness across workers. Per-trial seeds arrive through the trial. A stateless sampler can leave the body empty. The study loop currently does not call this method, so do not rely on it for per-trial seeding. |
| `after_trial` | no | Called once a trial reaches a terminal state. History-dependent samplers can update their model here. An error does not fail the trial. |
| `state` | no | Returns persistable state, or `None`. The framework writes state to storage so another process can resume the study. |
| `snapshots_space` | no | Returns whether the sampler snapshots the space at construction, as `Grid` does. Keep the default `false` unless it enumerates a fixed set. Studies with an [open search space](../concepts/search-spaces.md#open-search-spaces) reject snapshotting samplers and samplers with `state() == Some`, since a fixed-box model cannot follow a growing bound. |
| `reads_constraints` | no | Whether the sampler reads `FrozenTrial::constraints` from views. Synced views omit these typed values by default. Returning `true` attaches constraints to each completed or pruned trial, with one state read per newly synced trial. `after_trial` always receives the finishing trial's constraints. `Nsga2` uses this path. |
| `restore_state` | no | Called **once**, before any sampling, when a study is created or resumed. |

The object-safe trait is `Send + Sync`; workers share one `Arc<dyn Sampler>`.
Protect interior mutability with a lock.

The example imports trait types from `atune_core` for a core plugin, or `Study`,
`StudyView`, and built-ins from `atune` for a facade plugin. Sampling and tests
use `seed_for_name`, `Assignment`, and `TrialMeta`.

## The implementation

`Stratified` splits each parameter's support into `k` equal strata and jitters
trial *n* within stratum *n* mod *k*.

{{ code_block("custom_sampler", section="sampler") }}

Keep these three rules for reproducible sampling:

1. **Derive determinism, never store it.** `sampler_seed` derives from the study
   seed and trial number. Mix it with the parameter name via `seed_for_name` so a
   draw is independent of worker, iteration order, and other parameters. To
   correlate across trials, read recorded values from the study view; that makes
   the sampler history-dependent.
1. **Do not draw sequentially.** A shared per-trial stream makes values change
   when parameters are added, removed, or reordered. Per-name derivation avoids
   that drift.
1. **Sample the unit interval, not the parameter.** Return an `f64` in `[0, 1)`;
   `Distribution::from_unit` handles scaling, snapping, rounding, and categories.

## Registering it

Pass your implementation as `Arc<dyn Sampler>` to the study builder:

{{ code_block("custom_sampler", section="register") }}

## Proving it

{{ code_block("custom_sampler", section="check") }}

Test promised properties from stored results.

## Say which determinism grade you are

Document your sampler's determinism grade:

| Grade | The promise | Yours if |
|---|---|---|
| **Stateless** | The assignment for trial *n* is a pure function of `(study seed, n, space)`. A 16-worker study evaluates exactly the configuration set a 1-worker study does. | You read only the trial's metadata and the space. `Stratified`, `Random`, `Grid` and `Qmc` are here. |
| **History-dependent** | Single worker, fixed seed: reproducible. Several workers: *replayable* — the recorded history explains every draw, but a rerun may differ because which trials had finished when you were asked is thread scheduling. | You read the study view. `Tpe`, `GpEi` and `Carbs` are here. |
| **Stateful** | The same as history-dependent, plus: a study torn down and resumed must reproduce, bit for bit, what a never-closed study would have sampled next. | You carry something that cannot be recomputed from history. `Dehb`, `Nsga2`, `Nsga3` and `Cmaes` are here. |

See [Determinism](../concepts/determinism.md) for the full contract and how each
grade behaves under parallelism.

## If you keep state

Do not keep it where the framework cannot see it. Return it from `state` as a
typed, versioned blob and take it back in `restore_state`; the framework persists
it under the study's sampler scope and hands it back on resume. The two must
round-trip **exactly**, and a blob whose version you no longer understand is an
error to report, not a struct to guess at.
Call `StateBlob::ensure_schema` before decoding: it refuses a blob from another
sampler, or at a version you do not migrate, as
[`Error::Incompatible`](../reference/errors.md#errorincompatible), the variant
every built-in restore uses for persisted state it cannot read.


## Where your sampler is allowed to live

For dependency and feature choices that keep a plugin usable in wasm builds, see
[Publish a plugin crate](publishing-a-plugin-crate.md).

## Errors, and what they mean to the loop

Sampling is fallible so exhaustion need not panic and take down the study.
Return [`Error::Sampler`](../reference/errors.md#errorsampler) for a failure to draw,
[`Error::SpaceExhausted`](../reference/errors.md#errorspaceexhausted) when an
exhaustive sampler has handed out every configuration — a normal end to a study,
not a fault — and
[`Error::InvalidSpace`](../reference/errors.md#errorinvalidspace) from your
*constructor* for a configuration that can never work, so it fails where the user
wrote it rather than inside a worker thread.

## Where to go next

| If you want to | Go to |
|---|---|
| Understand the sampler interface | [Samplers and schedulers](../concepts/samplers-and-schedulers.md) |
| Decide a running trial's *fate* instead of its parameters | [Write a scheduler](scheduler.md) |
| Read the trait, method by method | [Rust API](../api/rust.md) |
