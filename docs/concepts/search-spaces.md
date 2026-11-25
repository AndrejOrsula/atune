# Search spaces

A **search space** defines the values a sampler may assign to each parameter.
Use bounds that contain plausible solutions and choose a scale that matches how
you compare values.

## The four kinds of parameter

| Kind | Values | Rust | Python |
|---|---|---|---|
| Float | Real number in `[low, high]` | `suggest_f64(name, low..=high, scale)` | `suggest_float(name, low, high, log=…, step=…)` |
| Integer | Whole number in `[low, high]` | `suggest_int(name, low..=high, scale)` | `suggest_int(name, low, high, log=…, step=…)` |
| Categorical | One label from an ordered list | `suggest_cat(name, &choices)` | `suggest_categorical(name, choices)` |
| Boolean | `true` or `false` | `suggest_bool(name)` | `suggest_bool(name)` |

Example objective using float and integer parameters:

{{ code_block("multiobjective", section="objective") }}

Categorical values are stored as indices; the ordered label list is part of the
distribution. A later suggestion with the same name must use the same labels in
the same order. Changing the list is an incompatible space.

## Scale

- **Linear** samples uniformly in the value. Use it when equal differences
  matter, such as width or batch size.
- **Logarithmic** samples uniformly in the logarithm. Use it when ratios matter,
  such as learning rates or regularisation coefficients.

Rust uses `Scale::Linear` or `Scale::Log`; Python uses `log=True`. Log ranges
need a positive lower bound. Logarithmic and stepped ranges cannot be combined.

## Steps, and where the top of a stepped range goes

A step creates a grid anchored at `low`; the high bound snaps down to the last
grid point. For example, `0.0..=11.0` with step `3.0` contains `0, 3, 6, 9`,
so its effective high is `9`.

## Two ways to write a space, and a third for configuration files

**Define-by-run** declares a parameter on its first `suggest_*` call. Repeating
that call in the same trial returns the stored value. This supports branches,
but the full space is inferred from observed trials.

**Declared spaces** provide distributions up front. Python accepts
`create_study(search_space=…)`; Rust can derive a `Space` from a struct with
field attributes. The sampler sees the declared space before trials run.

**The string DSL** describes parameters for CLI or program configuration. Atune
does not load arbitrary configuration files itself. The CLI's
[`--param`](../reference/cli.md#atune-run) and
[Tune any program](../howto/tune-any-program.md) use this form; see the
[grammar](../reference/space-dsl.md#the-string-dsl).

All three forms use the same distributions and validation.

## Conditional parameters

There is no `enabled_if` declaration. With define-by-run, branch in the
objective and omit suggestions for inactive parameters. A trial's parameters
may therefore be a subset of those in other trials. Because the sampler learns
the branch from history, this gives it less information than a declared
conditional space.

## When a space is wrong

- Invalid bounds, duplicate names or contradictory options produce
  [`Error::InvalidSpace`](../reference/errors.md#errorinvalidspace).
- A sampled or supplied value outside a valid distribution produces
  [`Error::OutOfRange`](../reference/errors.md#erroroutofrange).
- Reusing a name with a different kind, log setting or categorical labels
  produces [`Error::Incompatible`](../reference/errors.md#errorincompatible).
  Numeric bounds and steps may vary between trials.
- Invalid `#[space(...)]` attributes fail at compile time; invalid values
  returned by its constructors are errors at runtime. See the
  [derive reference](../reference/space-dsl.md#what-is-a-compile-error).

## Reading a boundary finding

A valid range can still be too narrow. [`atune doctor`](../reference/cli.md#atune-doctor)
reports a **boundary finding** when top trials crowd one edge. The finding gives
the side and pressure: the fraction of top trials in the outer band, measured on
the parameter's scale. Pressure of at least one half is reported; for a
single-objective study, the best trial must also be in that band. Widen a plain
range yourself or use an [open range](#open-search-spaces).
[Read a doctor report](../howto/read-a-doctor-report.md) explains the output.

## Open search spaces

An **open** range starts with seed bounds and can expand when top trials crowd
an edge. Expansion follows the scale (linear span or logarithmic ratio) and
stops at an explicit `limit`, an expansion cap, repeated failures in the new
region, zero for a linear range, or the representable numeric boundary. Failed
expansion can roll back the growth.

Open policies can be declared with the DSL, `#[space(...)]`, Rust's `Open`
builder, or Python's `suggest_open_float`. `around(c, times=n)` and
`around(c, plus=n)` start from a centre without requiring hard bounds; see the
[DSL reference](../reference/space-dsl.md#growing-declarations).

The policy is fixed on first declaration: later workers and resumed handles
must use the same seed, side and limit. Each trial records the range it used;
growth events and brakes are visible to `atune run` and `atune doctor`.

Open spaces require a single objective because replay ranks candidate trials by
one value. `Grid`, `Cmaes`, `Dehb`, `Nsga2` and `Nsga3` cannot follow changing
bounds and are refused for open spaces. Under multiple workers, growth is
replayable rather than predetermined; see the
[determinism contract](determinism.md#where-determinism-stops). Random search
may not concentrate top trials at an edge, so open bounds can remain unchanged.

## Where to go next

| If you want to | Go to |
|---|---|
| Write your first one | [Your first study](../tutorial/first-study.md) |
| See who draws from the space | [Samplers and schedulers](samplers-and-schedulers.md) |
| Write a Rust space as a struct | [Space derive](../reference/space-dsl.md#the-attribute-grammar) |
| Write a space in configuration text | [String DSL](../reference/space-dsl.md#the-string-dsl) |
| Set ranges on the command line | [CLI](../reference/cli.md#atune-run) |
| Learn when to use each sampler | [Samplers and schedulers](samplers-and-schedulers.md) |
