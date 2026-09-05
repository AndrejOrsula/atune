## Tune a program that knows nothing about atune

`atune run` is the zero-integration path. It spawns your program once per trial,
substitutes that trial's sampled values into the program's argument list, and
reads the objective back off the program's last line of standard output. Nothing
links against atune, nothing imports it, and the program never learns that it is
being tuned — which is why the language it is written in does not matter.

The program tuned below is deliberately not machine learning: it is a
thermostat. Hyperparameter search is usually demonstrated on a neural network,
and that hides how ordinary the underlying job is. Anything with a knob and a
number qualifies — a compression level, an encoder's quality setting, a solver
tolerance, a controller's gains.

### The program

`thermostat.sh` simulates four hours of a heated room, one simulated minute per
step, and prints how badly the room missed its target temperature: the mean
squared error in degrees squared, lower being better. Its two knobs are the
controller's gains, `--kp` and `--ki`. It needs a POSIX shell and `awk` and
nothing else, so it can be read, run and edited before atune enters the picture at
all.

Both gains genuinely matter, and in opposite directions, which is what makes the
search non-trivial. The sensor is across the room, so the controller reacts to
the temperature of five minutes ago; push `kp` up to chase the setpoint faster
and the room starts to oscillate around it instead of settling on it.
Proportional control alone settles a little *below* target, which is what the
integral gain `ki` is for — but wind `ki` up and it overshoots. Halfway through,
somebody opens a window for an hour and doubles the heat loss, so a good pair of
gains has to ride out a disturbance rather than merely hold steady.

```sh
--8<-- "examples/cli/tune_a_script.in/thermostat.sh"
```

Two things in that script are the entire contract, and they are the only two
atune asks of any program:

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
best trial #11: f = 1.277267
  ki = 0.006384897690004964
  kp = 0.17669643604604707

```

Four parts of that command line are the whole interface:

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

Twelve trials is small on purpose, and the run says something worth noticing: the
first ten trials of `tpe` — numbers 0 to 9 — are drawn at random, because a model
of where the good configurations are needs observations before it can be built.
Trial 10 is the first one TPE chooses for itself, and trial 11 is the one that
wins. Run the same command with `--sampler random` and the first ten trials are
identical, because they were the same draws; the last two are not.

The answer outlives the process, because the study is that file:

```console
$ atune best --study thermostat.atj
best trial #11: f = 1.277267
  ki = 0.006384897690004964
  kp = 0.17669643604604707

```

### When a distribution is misspelled

The search space is parsed before anything is spawned, so a spec atune cannot read
stops the run there and then — rather than launching twelve trials that go wrong
one at a time:

```console
$ atune run --study typo.atj --trials 12 --param 'kp=float:0..1' -- ./thermostat.sh --kp={kp}
? 1
atune: invalid search space: parameter `kp`: invalid search space: unrecognized distribution `float:0..1`: expected a call such as `uniform(0, 1)`, the keyword `bool`, or a fixed number such as `0.001`

```

### Four workers, one answer

`--parallel K` runs K children at a time. With a **stateless** sampler — `random`
or `qmc`, which derive a trial's values from the study seed and the trial number
and from nothing else — the number of workers changes the wall clock and nothing
else whatsoever. One worker:

```console
$ atune run --study one-worker.atj --trials 12 --seed 7 --sampler random --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `one-worker` (new), 12 trials on 1 worker(s), sampler random
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

Four workers, same seed, same twelve trials, same winner — and this page is a
test, so that is an assertion rather than a claim:

```console
$ atune run --study four-workers.atj --trials 12 --seed 7 --sampler random --parallel 4 \
>   --param 'kp=uniform(0.05, 1.0)' --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `four-workers` (new), 12 trials on 4 worker(s), sampler random
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #7: f = 2.293268
  ki = 0.004628114171275669
  kp = 0.27918163068368484

```

TPE is a different matter, and this is the one place on the page where the
documentation cannot print the answer. TPE builds its next proposal out of the
trials that have *finished*, so under `--parallel` it sees a different history
depending on which child returned first. The run below is genuinely not
reproducible: repeated twelve times on one machine it settled on trial 7 eleven
times and on trial 11 once. Each `[..]` below is that fact written down — this
page is checked against the CLI's real output, and `[..]` is how it says "any
value here", so an elision marks precisely what atune does not promise:

<!-- Every `[..]` below stands for a value that `--parallel 4` plus a
     history-dependent sampler makes non-reproducible, and for nothing else: the
     winning trial's number, its objective and its two parameters all depend on
     the order in which the twelve children happened to finish. The two lines
     above them carry no elision, because the study name, the worker count, the
     sampler and the 12/0/0 outcome tally do not depend on that order. -->

```console
$ atune run --study hunted.atj --trials 12 --seed 7 --parallel 4 --param 'kp=uniform(0.05, 1.0)' \
>   --param 'ki=loguniform(1e-4, 1e-1)' -- ./thermostat.sh --kp={kp} --ki={ki}
atune run: study `hunted` (new), 12 trials on 4 worker(s), sampler tpe
atune run: done — 12 trial(s): 12 complete, 0 pruned, 0 failed
best trial #[..]: f = [..]
  ki = [..]
  kp = [..]

```

The choice is therefore explicit rather than accidental: a stateless sampler buys
exact reproducibility across any number of workers, TPE buys a better answer per
trial, and TPE on one worker buys both.
