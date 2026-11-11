# Search spaces

A **search space** lists each parameter and the values it may take. A sampler
is only as good as its space: a bound that excludes the answer or a scale that
hides it is the most common cause of a bad result. This page names each concept,
then its Rust and Python spellings.

## The four kinds of parameter

There are exactly four, and they do not collapse into each other. A boolean is
not an integer that happens to be 0 or 1, and a category is not a small integer
— keeping them distinct is what lets a sampler treat each one correctly.

| Kind | What it holds | Rust | Python |
|---|---|---|---|
| Float | A real number in `[low, high]` | `suggest_f64(name, low..=high, scale)` | `suggest_float(name, low, high, log=…, step=…)` |
| Integer | A whole number in `[low, high]` | `suggest_int(name, low..=high, scale)` | `suggest_int(name, low, high, log=…, step=…)` |
| Categorical | One of a fixed, ordered list of labels | `suggest_cat(name, &choices)` | `suggest_categorical(name, choices)` |
| Boolean | `true` or `false` | `suggest_bool(name)` | `suggest_bool(name)` |

Here are three of them in one objective, taken from a real example — a float
width, an integer depth and a float learning rate:

{{ code_block("multiobjective", section="objective") }}

A categorical parameter stores the **index** of the chosen label, not the label
itself, and the labels live once in the space — so a trial's record does not carry
a copy of the vocabulary. What it does carry is the distribution it was drawn
from, and the recorded choice list is compared *element by element* against the
one you offer next time. Editing that list at all — renaming a label as much as
adding or removing one — is therefore a different parameter as far as an existing
study is concerned, and it is refused rather than reinterpreted.

## Scale

Every numeric parameter is drawn on one of two scales, and picking the wrong one
is the single most common way to waste a budget.

- **Linear** — uniform in the value. Correct for a width, a batch size, a
  number of layers.
- **Logarithmic** — uniform in the logarithm of the value. Correct for anything
  whose *ratio* matters rather than whose difference does: a learning rate, a
  regularisation coefficient, a discount's complement. On a linear scale, half
  of a range from `1e-5` to `1e-1` sits above `0.05`, and a learning-rate search
  spends half its budget there for no reason.

Rust names the scale explicitly (`Scale::Linear`, `Scale::Log`); Python takes
`log=True`. Two rules follow from what a logarithm is:

- **A logarithmic parameter needs a strictly positive lower bound.** Zero is not
  in the domain, and asking for it is rejected rather than clamped.
- **A parameter cannot be both logarithmic and stepped.** A grid in the value
  and a uniform draw in its logarithm describe different distributions, so
  combining them is refused.

## Steps, and where the top of a stepped range goes

A step turns a continuous range into a grid, anchored at `low`. There is one
behaviour worth knowing before it surprises you: **the upper bound is snapped
down onto the grid**. A float parameter over `0.0..=11.0` with step `3.0` holds
the points 0, 3, 6, 9 — and records its high as 9, not 11, because 11 is not a
point the parameter can take. Anything else would leave the space claiming a
value it can never produce.

## Two ways to write a space, and a third for configuration files

**Define-by-run** is the default and is what every example on this site uses.
There is no separate declaration: the first `suggest_*` call for a name *is* the
declaration. It creates that parameter's distribution, samples it, and records
both on the trial; a second call for the same name inside the same trial replays
the stored value rather than drawing again.

The consequence people like is that a space can depend on the trial. The
consequence people forget is that a space defined this way is only known
retrospectively — the study infers what the parameters were from what has been
suggested so far.

**A declared space** is the other way. In Python, `create_study(search_space=…)`
declares fixed distributions up front; in Rust, a struct with
one field per parameter and a `#[derive(Space)]` on it produces the space, the
decoding from an assignment and the encoding back, with the bounds written as
[attributes](../reference/space-dsl.md#the-derivespace-attributes) next to the
fields they belong to. When a study is given a declared space up front, the
sampler works from the exact space rather than from an inference over history.

**A string form** exists for spaces that come from configuration rather than from
code — a command-line flag, or a string your program reads from its own
configuration file (atune ships no file loader). One line of text per parameter, which is
what the CLI's [`--param`](../reference/cli.md#atune-run) flag and
[Tune any program](../howto/tune-any-program.md) take; its
[grammar](../reference/space-dsl.md#the-string-dsl) is generated from the parser
that implements it, so what is written down and what is accepted cannot drift
apart.

All three routes lower to the same distributions; the choice is only where the
space is written.

## Conditional parameters

atune has no `enabled_if`. A parameter is not declared active only when another
parameter takes a particular value, and neither the derive attributes nor the
string form has a spelling for it.

What works instead is define-by-run: put the branch in the objective, and simply
do not call `suggest_*` for the arm you did not take. A trial that never
suggested `momentum` has no `momentum`, and the study accepts that a trial's
parameters are a subset of what other trials suggested. This is less expressive
than a declared conditional space — a sampler cannot reason about a branch it
only learns about after the fact — and it is the honest state of things today.

## When a space is wrong

Every route is validated by the same distribution constructors, and the error
says where to look:

- **The space itself is malformed** — a bound that cannot be satisfied, a name
  used twice, a scale that contradicts a bound. That is
  [`Error::InvalidSpace`](../reference/errors.md#errorinvalidspace), and its
  message names the parameter and what is wrong with it.
- **A value does not fit the space** it is checked against:
  [`Error::OutOfRange`](../reference/errors.md#erroroutofrange), naming the
  parameter. The space is fine; something handed it a value it cannot hold.
- **A parameter contradicts what the study already recorded** under that name:
  [`Error::Incompatible`](../reference/errors.md#errorincompatible). Numeric
  bounds and step may drift between trials; the kind, log flag, and categorical
  choice list are frozen under a name.

A malformed `#[space(...)]` attribute is
[a compile error](../reference/space-dsl.md#what-is-a-compile-error) instead.

## Reading a boundary finding

A valid range can still be too tight.
[`atune doctor`](../reference/cli.md#atune-doctor) reads a study's completed
trials and reports this as a **boundary finding**, its most common one: the
good trials keep landing at one edge of a declared range, which usually means
the edge was guessed too tight rather than that the true optimum sits exactly
on it.

The finding names the crowded side (`.rule.side`: `"Low"` or `"High"`) and a *pressure*: the
fraction of the top trials in that side's outer band, on the parameter's own
scale. A pressure of at least one half is reported; in a single-objective study
the best trial must also sit in the band. Widen a plain range yourself (bound
drift is allowed, see [above](#when-a-space-is-wrong)); a range
[declared open](#open-search-spaces) widens itself. [Read a
doctor report](../howto/read-a-doctor-report.md) walks through a full example
and the other findings alongside it.

## Open search spaces

The boundary finding above has a standing answer: declare, up front, that a
bound is a guess. An **open** range starts at its seed exactly as a plain
range would, and may *grow* while the study runs — whenever the best trials
crowd one of its edges, that bound steps outward (doubling the span on a
linear scale, the ratio on a logarithmic one), until a brake says stop: an
explicit `limit`, an expansion cap, a run of failures in the newly added
region (which rolls the growth back), the zero line for a linear range,
float or integer, seeded on one side of it, or the edge of what the type can
represent.

The declaration rides any of the existing spellings — `uniform(0, 10,
open=up, limit=..=200)` in the DSL, the same keywords in a `#[space(...)]`
attribute, the `Open` builder in Rust, `suggest_open_float` in Python — and
`around(c, times=n)` declares "centered on `c`, no idea how far" without
picking hard bounds at all. The [DSL
reference](../reference/space-dsl.md#growing-declarations) has the full grammar.

Three properties are worth carrying in your head, because they are what make
an open space safe to hand to an overnight run:

- **The seed is stated once.** A policy is fixed when it is first declared;
  a resume or a second worker passing a different seed, side or limit is
  refused, exactly as any other contradiction with the stored study.
- **Every trial keeps the range it was actually drawn from.** Growth never
  rewrites history: a trial's record names its own bounds, so an analysis
  months later can tell which trials saw the wider world.
- **Every decision is observable.** A bound move or a brake is a study
  event; `atune run` prints one line per decision as it happens, and
  `atune doctor` explains after the fact why a side stopped.

An open space refuses the fixed-box and snapshot samplers listed under
[Samplers and schedulers](samplers-and-schedulers.md). It also refuses every
multi-objective study, whatever the sampler: growth replay orders candidate
trials by a single objective, which is undefined for multiple objectives. That
holds even though `Nsga2`, `Nsga3`, `Tpe`'s HSSP mode and `GpEi`'s LogEHVI
acquisition all rank fronts.
One honest caveat: a bound only grows when the *best*
trials crowd it, and a pure `Random` sampler rarely concentrates its best
trials anywhere — under `Random` an open declaration is mostly dormant, and
a learning sampler such as `Tpe` is what makes it earn its keep. Under
several workers an open study is replayable rather than pre-determined; the
[determinism contract](determinism.md#where-determinism-stops) states
exactly what that means.

## Where to go next

| If you want to | Go to |
|---|---|
| Write your first one | [Your first study](../tutorial/first-study.md) |
| See who draws from the space | [Samplers and schedulers](samplers-and-schedulers.md) |
| Give a space to a program from the shell | [Tune any program](../howto/tune-any-program.md) |
| Read the string form's grammar | [Search-space DSL](../reference/space-dsl.md#the-string-dsl) |
| See an open range find a moved optimum | the paired `open_range` example (`examples/rust`, `examples/python`) |
| Read the derive's attribute grammar | [`#[derive(Space)]` attributes](../reference/space-dsl.md#the-attribute-grammar) |
| Look up an error you hit | [Error reference](../reference/errors.md) |
| Find out which of your ranges are too tight | [Read a doctor report](../howto/read-a-doctor-report.md) |
