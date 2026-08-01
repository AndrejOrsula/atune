## Let your own script drive the search

`atune run` spawns your program. Sometimes that is the wrong way round: the thing
that knows how to run the job is a Slurm submission, a Makefile, a CI job or a
notebook — something that has to stay in charge itself. For those, atune turns
inside out into two commands. `atune ask` samples one parameter and prints it;
`atune tell` records the result. The study file is the only thing between them:
no daemon, no socket, no server, nothing to keep running between the two calls.

Which is also what makes it work across machines and across days. The value you
were handed this morning belongs to a trial that is still open this afternoon.

### Ask, work, tell

`ask` prints the value and nothing else, so a shell can capture it whole —
`kp=$(atune ask --study demo.atj kp 'uniform(0.05, 1.0)')`:

```console
$ atune ask --study demo.atj --seed 11 kp 'uniform(0.05, 1.0)'
0.36502015840994845

```

That one command created the study (the file did not exist), created trial 0,
sampled `kp` from the range it was given, and left the trial *running*. A second
`ask` against the same study joins that same open trial rather than starting a
new one, which is how a job with several knobs collects them one at a time:

```console
$ atune ask --study demo.atj ki 'loguniform(1e-4, 1e-1)'
0.00011756568922611931

```

The two calls found each other through a session pointer — a one-line file named
after the journal, `demo.atj.session` — so no environment plumbing is needed for
the common case of one worker working through one study:

```console
$ atune trials --study demo.atj
    #  state      objective       params
    0  running    —               ki=0.00011756568922611931, kp=0.36502015840994845

```

Then your job does the work, which is the part atune has no opinion about, and
reports the number it measured. `1.31` below stands for whatever came out of it:

```console
$ atune tell --study demo.atj 1.31
atune tell: trial#0 = 1.31

```

`tell` completes the trial and clears the session pointer, so the next `ask`
opens a fresh trial instead of adding a second value to a finished one.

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
unless told otherwise, and `random` derives its draws from the study seed and the
trial number alone. So trial 1 got the values above because it is trial 1 of a
study seeded with `11` — not because of when it ran, or on which machine, or in
what order relative to any other worker.

`--sampler tpe` works here too, and reads the study's finished trials the way
`atune run` does. What this path does *not* do is run a sampler's or a scheduler's
end-of-trial callback: that is invisible for the samplers whose state lives in the
study, and it is why pruning is not part of the handshake. A scheduler that stops
a trial early needs the trial's intermediate values as they arrive, which means
`atune run` or the library.

### `ATUNE_TRIAL`, when several workers share a study

The session pointer is one per study file: it is a convenience for one worker at
a time, not a coordination protocol. Workers that run *concurrently* each name
their own trial in the environment instead, and `ATUNE_TRIAL` wins over the
pointer whenever both are present:

```console
$ ATUNE_TRIAL=1 atune tell --study demo.atj 0.98
atune tell: trial#1 = 0.98

```

This is the same variable that `atune run` exports into every child it spawns,
alongside `ATUNE_TRIAL_NUMBER` and `ATUNE_SEED` — so a script written for the
handshake can also be driven by `atune run` without changing a line, and a child
that wants the sampled values from the environment rather than from its argument
list can ask `run` for them with `--export-params`.

### When there is no trial to tell

Telling twice is the mistake this shape invites, and it is refused rather than
recorded against whatever trial happens to be open. There is no session pointer
any more — the `tell` above consumed it — and no `ATUNE_TRIAL`:

```console
$ atune tell --study demo.atj 0.5
? 2
atune: no current trial: run `atune ask` first, or set ATUNE_TRIAL to a running trial

```

### Two trials, one study

The result is an ordinary study. Nothing about it records that it was filled in
by hand rather than by `atune run`, so everything that reads a study reads this
one:

```console
$ atune trials --study demo.atj
    #  state      objective       params
    0  complete   1.31            ki=0.00011756568922611931, kp=0.36502015840994845
    1  complete   0.98            ki=0.022329069579134688, kp=0.8369260734175626

```

```console
$ atune best --study demo.atj
best trial #1: f = 0.98
  ki = 0.022329069579134688
  kp = 0.8369260734175626

```
