# Write an objective or an executor

The sampler seam decides *what* a trial tries and the scheduler seam decides *what
happens to it*. This one decides **how it gets evaluated**: on a thread in this
process, in a child process, or somewhere neither of those describes — a job
queue, a cluster scheduler, a rig with hardware in the loop.

There is one sentence to take away before the detail. **An executor is not a new
loop; it is an `Objective`.** The subprocess executor that ships with atune is an
ordinary implementation of the trait, and its `run` method is a thin wrapper over
the study's own `optimize_with`. That is why it inherits parallelism, retries,
budgets and resume rather than reimplementing them, and it is the shape to copy.

## The objective seam

`Objective` has one method: given a trial context, return an `Outcome` — one value
per direction the study declared, so a single-objective study simply has one. It
is `Send + Sync`, because trials may run on several threads, and there is a
blanket implementation for any matching closure, which is how most objectives are
written — the `Ok(…into())` below is an `f64` becoming a one-value `Outcome`:

{{ code_block("rastrigin", section="study") }}

Two entry points take it. `optimize` is bound by a function trait so a closure
needs no type annotation; `optimize_with` takes `&dyn Objective` and is the one to
use for a hand-written implementation, a boxed trait object, or an objective
chosen at run time.

## What the context hands you

| Through the context | For |
|---|---|
| `suggest_*` | Asking for a parameter by name and distribution — the define-by-run path. Resolved through a five-step priority chain: replay, enqueued, single-valued, the sampler's joint draw, then an independent draw. |
| `suggest_declared`, `suggest_open_*` | The study-owned spellings: `suggest_declared` draws a parameter whose range the study already declared (no range restated at the call site), and `suggest_open_f64`/`suggest_open_int` declare a growing range in place ([open search spaces](../concepts/search-spaces.md#open-search-spaces)). On a parameter governed by an open policy, a caller-ranged `suggest_f64` is **refused** — one range, one home. |
| `report`, `should_stop` | Publishing an intermediate value at a `step`, and receiving the scheduler's decision back — or asking for it without reporting. |
| Seeds | The objective's own randomness, and one stream per replicate of a multi-seed fan. |
| Checkpoints | Reading the reference a forked or resumed trial inherited, and recording one for whatever inherits from this trial. A *reference*, never bytes. |
| Constraints | Recording constraint values alongside the objective, for a constrained study. |
| Budget and identity | The trial's number, its ids, and what remains of the study's budget. |

The chain matters when you write an objective that suggests conditionally: a
relative draw is used only when it was made under **exactly** the distribution you
ask for, and otherwise the independent path answers, keyed on the parameter's name
and distribution. [Search spaces](../concepts/search-spaces.md) is the full story.

For determinism, take every random number from the seeds the context hands you.
Ambient entropy cannot be saved by anything else in the system, and a
process-global generator that nothing seeds is not reproducible in one language,
let alone two.

## Errors are how you reach the other terminal states

An objective does not set a trial's state; the error it returns does.

| Return | The trial becomes |
|---|---|
| `Ok(outcome)` | complete, with those values |
| [`Error::TrialPruned`](../reference/errors.md#errortrialpruned) | pruned, keeping its last intermediate value |
| [`Error::TrialPaused`](../reference/errors.md#errortrialpaused) | paused, keeping its checkpoint reference |
| any other error | failed, with the message kept in the record |
| a Rust panic | is not caught around the objective. In a sequential run it unwinds through the driver; with threaded workers the worker join reports `Error::Storage`. It does not become a failed trial, which may remain `Running` until stale-lease failover. |

Study lifecycle observers run after the associated event is committed. If an
observer panics, the panic propagates to its caller; the committed event is not
rolled back.

The Python binding has a separate boundary: an exception from a Python objective
is recorded as a failed trial, while an exception from a Python application
callback skips the remaining callbacks for that trial. The run continues, then
re-raises the first Python exception after the run; the callback error does not
change the already committed trial state.

The first two are **sentinels, not faults**: `report` returns them, and letting `?`
propagate is the idiomatic path rather than a shortcut — the study listing below
carries the `ctx.report(step, &values)?` call, applied to this curve:

{{ code_block("pruning", section="objective") }}

{{ code_block("pruning", section="study") }}

## The three ways to drive a trial

| Route | Use it when | What you take on |
|---|---|---|
| A closure or an `impl Objective` | The evaluation can happen in this process | Nothing. The loop does the rest. |
| The subprocess executor | The thing to evaluate is a program | A command template and a result convention |
| `ask` / `tell` by hand | The driver has to stay in charge — a submission script, a queue consumer, a notebook | Your own parallelism, retries and panic handling |

`ask` and `tell` are not a lower-tier API: `optimize` is "a convenience loop over
ask/tell and nothing more". `ask` still checks the budget, still has storage assign
the contiguous trial number, still derives the sampler seed and still persists the
joint sample as one batch write, so a hand-rolled loop keeps every determinism
property. What it does *not* keep is what the loop layered on top — the thread
fan-out and retry policy. A panic from an objective propagates through the
driver; a hand-written loop must choose its own panic boundary.

`tell` has three siblings — `tell_pruned`, `tell_failed` and `tell_paused` — which
are how a hand-rolled driver reaches the states an `Objective` reaches by returning
an error.

There is also a shell-level form of the same handshake: `atune ask` prints a
sampled value and `atune tell` records the result, with the study file as the only
thing between them.
[Tune any program](../howto/tune-any-program.md) is that story end to end, as a
transcript the test suite executes.

## The subprocess executor, and what it asks of a program

The shipped executor spawns a child per trial, feeds it the sampled parameters, and
reads a result back. It lives behind the `system` feature, because spawning a child
is operating-system code that `wasm32` does not have.

Substitution is **argv-level and shell-free**: a program and its argument templates
are handed to the process API as an explicit argument vector, so there is no
`/bin/sh -c`, no word splitting, no glob expansion, and no shell-metacharacter
surface. A sampled value of `; rm -rf /` is one literal argument.

The contract the child honours has two halves:

| Half | Contract |
|---|---|
| **Output** | The objective is the **last non-empty line** of standard output: a bare number, or JSON with a `value` or `values` field. A line beginning with `{` is parsed as JSON; malformed JSON returns an error instead of being treated as a number. The same line may carry a checkpoint reference and a step. |
| **Exit status** | `0` completes the trial with the parsed value; `42` (configurable) prunes it; anything else, or a fatal signal, fails it with stderr kept in the record. A `0` exit whose output carries no readable objective is a clean failure — a program that succeeded and printed garbage is a bug in the program, recorded as a failed trial, never a crash in the tuner. |

Each child receives its trial id, trial number and objective seed in the
environment. `ATUNE_STUDY` is set when the executor's study-driving `run` method
launches it; an executor used as a plain `Objective` has no study id to pass.
Keys in the reserved exported-parameter namespace are removed from the
inherited environment, and an extra variable in that namespace is dropped with
a `reserved_env_dropped` tracing warning.
Forked or resumed trials also receive a checkpoint reference. Optionally every
sampled parameter is exported for programs that read their configuration from
the environment. Variable names are on the
[environment reference](../reference/environment.md); the handshake is the
subject of [Tune any program](../howto/tune-any-program.md).

The executor does **not** sandbox the child. A subprocess trial runs with the same
privileges, environment and filesystem access as the process that launched it, and
the trust boundary is the one the user already accepted by naming the program.

## Writing your own executor

Implement `Objective`, and inside `evaluate` do whatever getting a number costs
you: submit a job and block on it, post to a queue and await a reply, drive a rig.
You get the study loop's parallelism for free by setting the study's parallelism —
your `evaluate` is simply called on several threads, so keep it `Send + Sync` and
keep any shared client behind a lock or a pool.

Two things not to do. Do not sample parameters yourself and hand them in: suggest
them through the context, so trial *n* gets the sampler's decision for *n* and
nothing else — that is exactly what the subprocess executor does, iterating the
declared schema in order and injecting nothing. And do not spawn your own trial
loop when an `Objective` will do; reach for `ask`/`tell` only when the driver
genuinely cannot be called by atune.

## Where to go next

| If you want to | Go to |
|---|---|
| Tune a program from the shell instead | [Tune any program](../howto/tune-any-program.md) |
| Run each trial on a remote host through spacedeck | [Run trials through spacedeck](../howto/spacedeck-executor.md) |
| Report intermediates and have them acted on | [Prune and schedule](../howto/prune-and-schedule.md) |
| Write a resumable objective for a population | [Population-based training](../howto/population-based-training.md) |
| Understand what a trial is, and its states | [Studies and trials](../concepts/study-and-trial.md) |
| Keep the reproducibility promise in your objective | [Determinism](../concepts/determinism.md) |
| Read the trait, method by method | [Rust API](../api/rust.md) |
