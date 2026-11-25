# Why atune

When a `model.fit()` trial takes hours, tuner overhead is noise. atune targets
the cases where that changes: native or millisecond-scale training loops,
in-loop tuning, or deployment as one binary.

This page describes capabilities, not superiority. Comparisons and citations
live on [Benchmarks](benchmarks.md) and [Prior art](prior-art.md).

Every capability below is implemented and test-gated; atune is not yet released
([Install](../tutorial/install.md)).

## The unusual things

### The core is compiled, and it runs where Python cannot

Studies, trials, spaces, four plugin seams and stateless samplers live in a
small-dependency Rust crate that compiles to `wasm32-unknown-unknown`. CI's
`wasm` job runs
`cargo check -p atune_core --target wasm32-unknown-unknown --no-default-features`
on every change, so anything that reaches for a clock, a file or a thread inside
the core fails the build. Everything that needs an operating system lives behind
a cargo feature.

The objective runs as a function in the user's process, without a subprocess or
hot-path interpreter; trials use real threads, not a global lock.

### Determinism is a contract, not a best effort

With a stateless sampler, fixed space, empty template queue and no retries,
trial *n*'s parameters depend only on the study seed and *n*. Thread count then
changes only elapsed time. [Determinism](../concepts/determinism.md) states the
contract and its limits.

Tests assert equal parameter sequences on 1 and 4 threads. A **cross-language
parity gate** also runs seven Rust/Python examples and compares trial numbers,
parameters and objective values as raw `f64` bits.

### Search spaces come from a type, or from a file

Three ways to declare a space, one engine underneath:

- **`#[derive(Space)]`** on a plain configuration struct — ranges, log scales,
  steps and choices as attributes, checked at compile time.
- **A space DSL** — `name = "uniform(0, 1)"`-style strings parsed by
  `parse_schema`, so a program can keep its space beside its own configuration
  (for example a `[space]` table it reads from TOML) and hand the pairs to
  atune; atune itself loads no file. The grammar is on the
  [space DSL reference](../reference/space-dsl.md).
- **Define-by-run** — `trial.suggest_f64("lr", …)` inside the objective, for
  spaces whose shape depends on earlier draws.

Parameters are keyed by **name** and carry a typed value model rather than being
collapsed into one numeric union, which is what lets a study be resumed and
correlated across processes.

### A wrong range can fix itself while the study runs

An `open` declaration lets a range grow during the study when its best trials
crowd an edge. The [search-space guide](../concepts/search-spaces.md#open-search-spaces)
documents its limits, replay behavior and sampler compatibility.

### The reinforcement-learning protocol is part of the study

The study can own a multi-seed evaluation protocol. The
[protocol](../howto/multi-seed-rl-protocol.md) is the recipe;
[RL evidence](rl-evidence.md) explains why.

### Schedulers pause, fork and mutate — they do not only prune

The [catalog](../reference/catalog.md) lists the schedulers;
[Prune and schedule](../howto/prune-and-schedule.md) covers when to use them.

### A tuner small enough to live inside the training loop

{{ api("atune::OnlineTuner") }} adapts hyperparameters *between updates of a single run* instead of
across trials. It is a different shape of tuning from a study, and it is in the
same library; whether a particular loop meets its latency budget depends on the
objective and deployment, not on an unmeasured promise here.

### One core, three surfaces, and a way out

The Rust library, the Python package and the `atune` binary are three front ends
over the same core, and none of them is the "real" one. The CLI tunes a program
that reads environment variables and prints a number, in any language, with no
bindings at all. The [Optuna interop guide](../howto/optuna-interop.md) covers
moving studies between atune and Optuna.

## What atune is not

Stated as plainly as the capabilities, because a tool that claims no boundary
usually has one anyway:

- **Not a numerical-optimisation library.** Gradient-based and local
  optimisation belong elsewhere; atune implements the algorithms
  hyperparameter search needs and no more.
- **Not a cluster manager.** Distribution is mediated by shared storage and
  worker processes. There is no scheduler daemon, and launching onto a cluster
  is somebody else's adapter.
- **Not a neural-architecture-search framework.** Categorical parameters and
  define-by-run branching cover simple architecture choices; supernets and
  weight sharing are out of scope.
- **Not an experiment tracker.** There is a study viewer, not a metrics
  platform; exporters are the integration point.
- **Not an AutoML pipeline system.** No feature engineering, no model-selection
  graphs.

## Where to go next

| If you want to | Go to |
|---|---|
| The evidence behind the RL choices | [RL evidence](rl-evidence.md) |
| Which tool has which capability, with citations | [Prior art](prior-art.md) |
| Measurements, with the command that reproduces each | [Benchmarks](benchmarks.md) |
| To start using it | [Install](../tutorial/install.md) |
| To understand the vocabulary first | [Studies and trials](../concepts/study-and-trial.md) |
| To plug in your own sampler | [Extending](../extending/sampler.md) |
