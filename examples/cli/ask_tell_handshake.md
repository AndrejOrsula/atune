## Let your own script drive the search

`atune run` spawns your program. Sometimes that is the wrong way round: the thing
that knows how to run the job is a Slurm submission, a Makefile, a CI job or a
notebook — something that has to stay in charge itself. For those, atune turns
inside out into two commands. `atune ask` samples one parameter and prints it;
`atune tell` records the result. The journal and its small `.session` sidecar are
the only things between them: no daemon, no socket, no server, nothing to keep
running between the two calls.

Which is also what makes it work across machines and across days. The value you
were handed this morning belongs to a trial that is still open this afternoon.

### Ask, work, tell

`ask` prints the value and nothing else, so a shell can capture it whole —
`kp=$(atune ask --study demo.atj kp 'uniform(0.05, 1.0)')`:

```console
$ atune ask --study demo.atj --seed 11 kp 'uniform(0.05, 1.0)'
0.3650201584099485

```

That one command created the study (the file did not exist), created trial 0,
sampled `kp` from the range it was given, and left the trial *running*. A second
`ask` against the same study joins that same open trial rather than starting a
new one, which is how a job with several knobs collects them one at a time:

```console
$ atune ask --study demo.atj ki 'loguniform(1e-4, 1e-1)'
0.00011756568922611931

```

The two calls found each other through a session pointer — an atomic versioned
record named after the journal, `demo.atj.session` — so no environment plumbing
is needed for the common case of one worker working through one study. It holds
the exact storage, study, trial, worker, owner epoch, and sampler identity:

```console
$ atune trials --study demo.atj
    #  state      objective       params
    0  running    —               ki=0.00011756568922611931, kp=0.3650201584099485

```

Then your job does the work, which is the part atune has no opinion about, and
reports the number it measured. `1.31` below stands for whatever came out of it:

```console
$ atune tell --study demo.atj 1.31
atune tell: trial#0 = 1.31

```

`tell` completes the trial and clears the session pointer, so the next `ask`
opens a fresh trial instead of adding a second value to a finished one. The
pointer is a sibling file (`demo.atj.session`); the journal remains the durable
study record.

### Without `--study`

`ask` and `tell` both read `$ATUNE_JOURNAL` when no `--study` is given, which
keeps the study path out of every line of a script that only ever tunes one
thing. Trial 1, this time with the path in the environment:

```console
$ ATUNE_JOURNAL=demo.atj atune ask kp 'uniform(0.05, 1.0)'
0.8369260734175626

```

```console
$ ATUNE_JOURNAL=demo.atj atune ask ki 'loguniform(1e-4, 1e-1)'
0.022329069579134688

```

Note what the two trials' values are, and are not. `ask` samples with `random`
unless told otherwise. Each draw is a pure function of the trial's sampler
seed, parameter name, and distribution; the sampler seed derives from the study
seed and trial number. So trial 1 got the values above because it is trial 1 of
a study seeded with `11` — not because of when it ran, or on which machine, or
in what order relative to any other worker.

`--sampler tpe` works here too, and reads the study's finished trials the way
`atune run` does. `--sampler gp` is accepted as well, but GP-EI models only a
declared search space, so for closed specs like these, which declare none, it
draws as `random` does. `tell` runs the same sampler/scheduler terminal callbacks and
durable finalization outbox as the library. The scripted CLI exposes only
samplers that persist no state between invocations — TPE re-derives everything
from the study's recorded trials on each `ask` — and no report-driven
scheduler; stateful or pruning
composition uses `atune run` or the library rather than silently losing state.
A standalone `ask --sampler cmaes` is therefore refused. A child of
`atune run --sampler cmaes` can still `ask` for a parameter the run did not
declare: CMA-ES draws that one independently, without touching its state.

### Several workers

The session pointer is one per study file: it is a convenience for one worker at
a time, not a concurrent worker allocator. Two standalone `ask`s that race to
start a trial cannot both own it: the later one retires the trial it claimed and
fails with "rerun to join it", and the rerun joins the first one's trial. Use
`atune run --parallel …` or the library for concurrent workers. Each child of `atune run` inherits a complete
fenced handoff (`ATUNE_STUDY`, `ATUNE_TRIAL`, `ATUNE_TRIAL_WORKER`,
`ATUNE_TRIAL_EPOCH`, and `ATUNE_SAMPLER`), so nested `ask`/`tell` can mutate only
that exact owner epoch. A numeric `ATUNE_TRIAL` alone is deliberately refused.

For this standalone second trial, the durable pointer is still the owner:

```console
$ atune tell --study demo.atj 0.98
atune tell: trial#1 = 0.98

```

`atune run` also exports `ATUNE_TRIAL_NUMBER` and `ATUNE_SEED`. A child that
wants sampled values from the environment rather than its argument list can ask
`run` for them with `--export-params`.

### When there is no trial to tell

Telling twice is the mistake this shape invites, and it is refused rather than
recorded against whatever trial happens to be open. There is no session pointer
any more — the `tell` above consumed it — and no complete inherited handoff:

```console
$ atune tell --study demo.atj 0.5
? 2
atune: no current trial: run `atune ask` first or inherit its complete owner handoff

```

### Two trials, one study

The result is an ordinary study. Nothing about it records that it was filled in
by hand rather than by `atune run`, so everything that reads a study reads this
one:

```console
$ atune trials --study demo.atj
    #  state      objective       params
    0  complete   1.31            ki=0.00011756568922611931, kp=0.3650201584099485
    1  complete   0.98            ki=0.022329069579134688, kp=0.8369260734175626

```

```console
$ atune best --study demo.atj
best trial #1: f = 0.98
  ki = 0.022329069579134688
  kp = 0.8369260734175626

```
