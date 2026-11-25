## Tune a program that knows nothing about atune

Run `atune run` to sample parameters, pass them to a program, and read its
objective from the last non-empty stdout line. The command below tunes
`thermostat.sh` without an atune library integration.

### The program

The program accepts `--kp` and `--ki`, requires POSIX shell and `awk`, and prints
mean squared error against a 21 degree target; lower is better.

```sh
--8<-- "examples/cli/tune_a_script.in/thermostat.sh"
```

The program contract:

- **A number on the last non-empty line of standard output** — the objective. A
  bare number, or a JSON object carrying a `value` field. Anything else the
  program prints is ignored, so its own logging costs nothing.
- **An exit status.** `0` means the number is real; `42`, by default, means
  "prune this trial, there is no number"; any other non-zero status records the
  trial as failed and keeps its standard error in the study.

### One command

```console
$ atune run --study thermostat.atj --trials 12 --seed 7 --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `thermostat` (new), 12 trials on 1 worker(s), sampler tpe
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

Command inputs:

- **`--param 'name=spec'`**, once per knob. `uniform(0.05, 1.0)` is a linear
  float range; `loguniform(1e-4, 1e-1)` spreads its draws evenly across the
  *orders of magnitude* between its bounds, which is what a gain, a learning rate
  or a tolerance wants. `int(1, 9)`, `choice(fast, small)`, `bool`, and a bare
  `0.001` for a value that should be recorded but not tuned, are the rest of the
  base notation — and any range may end in the growth suffix
  (`uniform(0, 10, open=up, limit=..=200)`), declaring a bound that grows
  while the study runs; the
  [DSL reference](https://andrejorsula.github.io/atune/latest/reference/space-dsl/)
  has the grammar.
- **Everything after `--`** is the command line to run, with `{kp}` and `{ki}`
  standing in for the sampled values. Substitution is argv-level: each rendered
  value becomes one element of the child's argument vector, never a fragment of a
  shell command line, so a sampled value can never be re-read as a command.
- **`--study thermostat.atj`** is a *file*, created here because it did not
  exist. It holds the search space, every trial and every result. Nothing else is
  running: there is no server, no database and no daemon.
- **`--seed 7`** fixes the study's seed, which is the whole of the study's
  randomness. The twelve trials above are not a sample of what atune might do —
  they are what it does, every time, on this space and this seed.

TPE starts with ten random trials before using its model. Here the best trial is
trial #7; only two later trials use model-guided proposals. With `--sampler random`, all
twelve are random, so only the first ten match.

```console
$ atune best --study thermostat.atj
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

### When a distribution is misspelled

Atune parses the search space before spawning a child. An invalid spec stops the
run immediately:

```console
$ atune run --study typo.atj --trials 12 --param 'kp=float:0..1' -- ./thermostat.sh --kp={kp}
? 1
atune: invalid search space: parameter `kp`: invalid search space: unrecognized distribution `float:0..1`: expected a call such as `uniform(0, 1)`, the keyword `bool`, or a fixed number such as `0.001`

```

### Four workers, one answer

`--parallel K` runs K children at once. Stateless `random` and `qmc` derive each
trial from the study seed and trial number, so parallelism changes runtime, not
results. One worker:

```console
$ atune run --study one-worker.atj --trials 12 --seed 7 --sampler random --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `one-worker` (new), 12 trials on 1 worker(s), sampler random
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

Four workers produce the same trials and winner; this transcript checks that claim:

```console
$ atune run --study four-workers.atj --trials 12 --seed 7 --sampler random --parallel 4 \
>   --param 'kp=uniform(0.05, 1.0)' --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `four-workers` (new), 12 trials on 4 worker(s), sampler random
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

TPE proposes from completed trials, so parallel completion order can change its
history and results. `[..]` marks values that vary by run order:

```console
$ atune run --study hunted.atj --trials 12 --seed 7 --parallel 4 --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `hunted` (new), 12 trials on 4 worker(s), sampler tpe
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #[..]: f = [..]
  ki = [..]
  kp = [..]

```

### Model-based samplers

Use `--sampler` to choose proposals. `tpe`, `random`, `qmc`, and `grid` are
other choices; `gp` and `cmaes` build objective models for continuous parameters:

- **`gp`** fits a Gaussian process to the finished trials and proposes the
  point with the best expected improvement. Like `tpe`, it starts with ten
  independent draws.
- **`cmaes`** adapts a multivariate normal search distribution, generation by
  generation, after one independent draw. It keeps that distribution in the
  study file, so a resumed run continues it rather than starting over.

Their floating-point models can vary the winner; `[..]` marks unpinned values:

```console
$ atune run --study gp.atj --trials 12 --seed 7 --sampler gp --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `gp` (new), 12 trials on 1 worker(s), sampler gp
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #[..]: f = [..]
  ki = [..]
  kp = [..]

$ atune run --study cmaes.atj --trials 12 --seed 7 --sampler cmaes --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `cmaes` (new), 12 trials on 1 worker(s), sampler cmaes
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #[..]: f = [..]
  ki = [..]
  kp = [..]

```

`atune run` reads only each child's final value; it does not act on intermediate
reports. A child can prune itself with exit status `42`.
