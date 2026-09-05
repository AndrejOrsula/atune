# Captured kurobako wire traffic

Real messages sent **by kurobako to `atune-solver`**, byte-verbatim, captured on
**2026-07-25** from **kurobako 0.2.10** (`kurobako_problems=0.1.14`) on Linux.

They exist because — *a doc about another
repository decays silently*. Nothing in this repository keeps the `kurobako`
module's description of kurobako's wire format true; CI has no kurobako binary,
and the adapter went its whole life without meeting one. These files are the
protocol as it actually arrived, pinned so a future change to the mirror types
has to face the real bytes. `tests/kurobako_wire.rs` replays them through the
real binary.

| File | Problem | What it pins |
|---|---|---|
| `uniform.jsonl` | `sigopt` Ackley(dim=2) | `CONTINUOUS` + `UNIFORM`, and the create/ask/tell/drop flow |
| `ln.jsonl` | the same, through kurobako's `ln` wrapper | `CONTINUOUS` + `LOG_UNIFORM` — the same session with the domain log-transformed |
| `discrete.jsonl` | `sigopt` Sphere(dim=3), all three dims integral | `DISCRETE`, i.e. the half-open `[low, high)` range |

`uniform.jsonl` and `ln.jsonl` are a **pair**: kurobako's `ln` wrapper converts a
`UNIFORM [a, b]` domain into `LOG_UNIFORM [eᵃ, eᵇ]` and evaluates `f(ln x)`, so
with the same `random_seed` the two sessions carry **byte-identical objective
values** (compare their `TELL_CALL` lines — they are equal line for line) while
the suggested parameters differ by exactly `exp`. That makes the pair a proof
that this adapter's log handling is the exact inverse of kurobako's, which is
what `the_log_uniform_domain_is_the_exp_of_the_uniform_one` asserts.

Only the **inbound** direction is stored. The solver's replies are deliberately
*not* pinned: they are TPE's output, and pinning them here would turn every
intentional sampler change into a failure in a file about kurobako. The
sampler's own behaviour is pinned by `tests/goldens/tpe_baseline.json`.

## Reproducing

Verified end to end on 2026-07-25: with these commands each file above is
reproduced **byte-identically**.

```console
$ cargo build --release -p atune_bench --bin atune-solver

$ cat > tee-solver.sh <<'EOF'
#!/bin/sh
# Records the solver's stdin (what kurobako sends) next to the session.
exec stdbuf -i0 -o0 tee -a "$LOG.jsonl" | stdbuf -i0 -o0 "$ATUNE_SOLVER" "$@"
EOF
$ chmod +x tee-solver.sh
# The target directory is configurable (`CARGO_TARGET_DIR`,
# `.cargo/config.toml`), so ask cargo rather than assuming `./target`.
$ export ATUNE_SOLVER="$(cargo metadata --format-version 1 --no-deps \
    | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')/release/atune-solver"

# The `--` is required: without it kurobako parses `--sampler tpe` as its own.
$ SOLVER=$(kurobako solver --name atune-tpe command -- "$PWD/tee-solver.sh" --sampler tpe)
$ ACKLEY=$(kurobako problem sigopt --dim 2 ackley)
$ LN_ACKLEY=$(kurobako problem ln "$ACKLEY")
# `--int=` with the `=` is required: `--int 0 1 2 sphere` lets the multi-value
# flag swallow the `sphere` subcommand.
$ SPHERE=$(kurobako problem sigopt --dim 3 --int=0 --int=1 --int=2 sphere)

$ kurobako studies --solvers "$SOLVER" --problems "$ACKLEY"    --budget 6 --repeats 1 --seed 3 > s_uniform.json
$ kurobako studies --solvers "$SOLVER" --problems "$LN_ACKLEY" --budget 6 --repeats 1 --seed 3 > s_ln.json
$ kurobako studies --solvers "$SOLVER" --problems "$SPHERE"    --budget 8 --repeats 1 --seed 3 > s_discrete.json

# `LOG` has to be set on `kurobako run` — that is the process that spawns the
# solver — not on the `studies` side of a pipeline.
$ LOG=uniform  kurobako run --quiet < s_uniform.json  > /dev/null
$ LOG=ln       kurobako run --quiet < s_ln.json       > /dev/null
$ LOG=discrete kurobako run --quiet < s_discrete.json > /dev/null
```

`--seed 3` is what makes the capture reproducible: kurobako derives each study's
`random_seed` (here `15502951449190938183`, the same in all three files) from it,
and the whole session — including the objective values, which depend on the
points *this solver* suggested — follows from that seed.

## Not captured here

Three of the translation table's five rows are above. The two that are not —
plus two whole capability classes outside the table — and why none could be:

- **`CATEGORICAL`.** No kurobako *built-in* problem has a categorical domain
  without a multi-gigabyte dataset download (`nasbench`, `hpobench`), so the
  categorical row of the translation table is covered by the in-tree protocol
  tests only.

- **`DISCRETE` + `LOG_UNIFORM`.** No built-in *emits* this pair. The obvious
  candidate is the `ln` wrapper that produced `ln.jsonl`, but it only converts
  **continuous** variables: wrapping the all-integer sphere used for
  `discrete.jsonl` —

  ```console
  $ kurobako problem ln "$(kurobako problem sigopt --dim 3 --int=0 --int=1 --int=2 sphere)"
  ```

  still transmits `DISCRETE` + `UNIFORM` (checked against kurobako 0.2.10 on
  2026-07-25). The adapter implements the row because the wire format allows it
  — `Range::Discrete` and `LOG_UNIFORM` are independent fields, so a third-party
  problem can pair them — but it is covered by the in-tree tests only, exactly
  like `CATEGORICAL`.

- **Multi-objective.** kurobako refuses to start the study, which is the point:
  `Error: Incapable (cause; assertion failed: incapables=[MultiObjective])` on
  `kurobako problem zdt 1`, because the solver spec does not advertise the
  capability.

- **Concurrency, conditionals, multi-step (pruning) problems.** Untried live.
