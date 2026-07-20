# atune_bench

The **sampler-quality gate**: a self-contained benchmark oracle plus a
kurobako solver adapter. Internal tooling (`publish = false`), not part of the
public API.

It has two faces over one shared engine (the `harness` module, which drives the
real `atune_core` samplers at the sampler seam — nothing here re-implements a
sampler):

## 1. The self-contained oracle (runs in the normal test gate)

A set of standard problems (`sphere`, `shifted_sphere`, `rastrigin`, `ackley`,
`branin`) run against each built-in sampler (`Random`, Sobol/`Qmc`, `Tpe`) for a
fixed budget and seed, producing best-value curves. This is what runs *in this
repository*, because kurobako is not installed here.

- **`cargo test -p atune_bench`** — the regression gate: determinism
  (byte-identical repeats), the quality **ordering** that must always hold, and
  a pinned TPE baseline. It is a normal test, so the release gate and the
  nightly job both run it.
- **`cargo run -p atune_bench --bin atune-bench -- [budget] [seeds]`** — prints
  the curves and the gap-to-optimum table for a human to read.

The quality ordering it enforces (measured margins at budget 120, mean of 8
seeds, in parentheses):

| Claim | Where | Margin asserted |
|---|---|---|
| TPE beats Random | sphere-2D, shifted-sphere-2D, Branin | ≥ 0.05 (measured ~0.30 / 0.34 / 0.29) |
| Sobol beats Random | sphere-2D, shifted-sphere-2D | ≥ 0.05 / 0.03 (measured ~0.30 / 0.25) |
| TPE beats Sobol | shifted-sphere-2D, Branin | > 0 (measured ~0.08 / 0.25) |

The claims are **scoped to where they are genuinely true**. Sobol's
low-discrepancy advantage is a coverage property that weakens with dimension:
it loses to Random on the 5-D sphere and is only marginal on Branin, so the gate
does not assert it there. Asserting a false ordering would reproduce the failure mode this oracle is
designed to catch.

### Regenerating the pinned baseline

The TPE baseline curve lives in `tests/goldens/tpe_baseline.json`. It is pinned
with a one-directional relative tolerance (5% + 1e-6): the test fails if TPE
becomes *worse* than the baseline, never if it improves. Regenerate it
deliberately — never automatically — after an intentional change to TPE:

```console
ATUNE_BENCH_BLESS=1 cargo test -p atune_bench --test regression
```

Review the diff; that file is the record of the sampler's quality.

## 2. The kurobako solver adapter (`atune-solver`)

`atune-solver` speaks [kurobako](https://github.com/optuna/kurobako)'s
newline-delimited JSON *solver* protocol on stdin/stdout, so Optuna's kurobako
benchmark harness can drive atune as a solver on a machine that has kurobako:

```console
kurobako solver command atune-solver --sampler tpe
```

`--sampler` accepts `random`, `sobol` (alias `qmc`) or `tpe` (default `tpe`).
kurobako `ask` becomes an atune sampler suggestion, kurobako `tell` becomes an
atune observation; the parameter domain is translated through atune's transform
layer (`CONTINUOUS`/`DISCRETE`/`CATEGORICAL`, `UNIFORM`/`LOG_UNIFORM`). See the
`kurobako` module docs for the exact message flow and translation table.

kurobako is not installed in this repository's CI, so this face is guarded by
protocol-shape and end-to-end message-cycle tests (`--test solver_cli` drives
the actual binary), and by a best-effort nightly CI step that installs kurobako
and runs it if it can.
