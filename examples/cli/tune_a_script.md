## Tune a program with `atune run`

`atune run` starts your program once per trial, passes it the parameters to try,
and reads the score it prints. The program does not need to know about atune.

### The program

`thermostat.sh` simulates a room heated by a controller with two gains, `--kp`
and `--ki`, and prints the mean squared temperature error over four hours.
Lower is better. It needs a POSIX shell and `awk`.

```sh
--8<-- "examples/cli/thermostat.sh"
```

atune reads two things from each run:

- **The score**: the last non-empty line of standard output, either a number or
  a JSON object with a `value` field. Everything printed before it is ignored.
- **The exit status**: `0` records the score, `42` marks the trial as pruned,
  and any other status marks it as failed and keeps its standard error.

### Run a study

```console
$ atune run --study thermostat.atj --trials 12 --seed 7 --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `thermostat` (new), 12 trials on 1 worker(s), sampler tpe
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

- `--study thermostat.atj` is the file that stores the search space and every
  trial. atune creates it if it does not exist and continues it if it does.
- `--param 'name=spec'` declares one parameter. `uniform(0.05, 1.0)` samples
  evenly between the bounds; `loguniform(1e-4, 1e-1)` samples evenly across
  orders of magnitude, which suits gains and learning rates. `int(1, 9)`,
  `choice(fast, small)` and `bool` are also available; the
  [search-space reference](https://andrejorsula.github.io/atune/latest/reference/space-dsl/)
  lists them all.
- Everything after `--` is the command to run. `{kp}` and `{ki}` are replaced
  by the sampled values, each as a single argument, so no shell is involved.
- `--seed 7` makes the study reproducible: the same command gives the same
  trials.

The default sampler, TPE, starts with ten random trials and then proposes new
ones from the results so far. Print the best trial again at any time:

```console
$ atune best --study thermostat.atj
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

### Mistakes are caught before anything runs

atune checks the search space before it starts the program:

```console
$ atune run --study typo.atj --trials 12 --param 'kp=float:0..1' -- ./thermostat.sh --kp={kp}
? 1
atune: invalid search space: parameter `kp`: invalid search space: unrecognized distribution `float:0..1`: expected a call such as `uniform(0, 1)`, the keyword `bool`, or a fixed number such as `0.001`

```

### Run trials in parallel

`--parallel 4` runs four copies of the program at once. With the `random`
sampler every trial depends only on the seed and the trial number, so one worker
and four workers find exactly the same trials:

```console
$ atune run --study one-worker.atj --trials 12 --seed 7 --sampler random --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `one-worker` (new), 12 trials on 1 worker(s), sampler random
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

$ atune run --study four-workers.atj --trials 12 --seed 7 --sampler random --parallel 4 \
>   --param 'kp=uniform(0.05, 1.0)' --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `four-workers` (new), 12 trials on 4 worker(s), sampler random
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

TPE learns from finished trials, so with several workers its proposals depend
on which trials finish first. In the output below, `[..]` stands for values that
can differ from run to run:

```console
$ atune run --study parallel-tpe.atj --trials 12 --seed 7 --parallel 4 --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `parallel-tpe` (new), 12 trials on 4 worker(s), sampler tpe
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #[..]: f = [..]
  ki = [..]
  kp = [..]

```

### Choose a sampler

`--sampler` selects how trials are proposed: `tpe` (default), `random`, `qmc`,
`grid`, `gp` or `cmaes`. `gp` fits a Gaussian process to the results and
`cmaes` evolves a search distribution; both suit continuous parameters. Their
floating-point models can differ slightly between machines, so the output below
elides the results:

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

`cmaes` keeps its state in the study file, so a resumed run continues where it
stopped.
