# Run trials through spacedeck

{{ api("atune::exec::SpacedeckExecutor") }} runs each objective on a host
spacedeck selects. The study, storage, and sampler stay local. Remote
`atune run` workers joining `atune serve` are unsupported.

## What one trial costs

Each trial launches one `spacedeck --json run --on <target>` process and waits
for its result. Parallel trials launch separate processes; none stays warm.
Startup, capacity checks, and network latency can outweigh short objectives.
Batch brief work into longer trials or use the
[subprocess executor](../extending/objective-and-executor.md#the-subprocess-executor-and-what-it-asks-of-a-program).

## Set it up

The executor is in `atune::exec` behind the `system` feature. It needs a
declared space, a non-empty spacedeck target without NUL bytes, and a
{{ api("atune::exec::CommandTemplate") }}. Every command `{name}` must name a
declared parameter.

Arguments are passed without a shell. Sampled values arrive as literal
arguments. Budgets, retries, parallelism, and resume work as usual.

spacedeck forwards only variables named by its `--env` flags. The executor
sets trial identity, state, and seed variables. It also sets optional
checkpoint, restart, and final-evaluation variables, plus sampled parameters
under `ATUNE_PARAM_`. Parameter names must form valid environment variable
names. See the [environment reference](../reference/environment.md).

### Which spacedeck binary

The executor uses `spacedeck` from `PATH`, unless `SPACEDECK_CLI` selects a
different executable. It reads this variable when built;
`SpacedeckExecutor::cli_path` overrides it.

### Timeouts

`SpacedeckExecutor::timeout` sets spacedeck's per-host `--timeout`, rounded up
to milliseconds. A positive value below 1 ms becomes `1ms`. The local deadline
is one minute longer. If spacedeck has not answered, its process is killed and
the trial fails. No timeout, or zero, waits indefinitely. On Unix its process
group is killed; elsewhere only the spacedeck process is.

### Let spacedeck pick the host

`SpacedeckExecutor::pick` uses `spacedeck run --pick` to choose one host from the target set. Optional constraints from {{ api("atune::exec::SpacedeckPick") }} map to spacedeck flags:

| Builder method | Flag | Effect |
|---|---|---|
| `window(...)` | `--window` | Daily timezone and time window |
| `min_disk_avail(...)` | `--min-disk-avail` | Minimum free disk |
| `unattended_idle_hours(...)` | `--unattended-idle-hours` | Exclude recently active interactive sessions |
| `prefer(...)` | `--prefer` | Tie-break preference; see {{ api("atune::exec::SpacedeckPrefer") }} |

spacedeck ranks eligible hosts and reports placements. No match fails the trial
with `no_eligible_host`. `run` reserves no host, so concurrent trials can
choose the same one. Lower parallelism if they must use different hosts.

## How a result becomes a trial state

The executor uses the payload exit code inside the envelope, not spacedeck's own exit code:

| Payload result | Trial state |
|---|---|
| `0` | Complete; objective comes from the last non-empty stdout line (number or JSON) |
| {{ api("atune::exec::PRUNE_EXIT_CODE", "`42`") }} | Pruned; this code is fixed for the executor |
| Other exit code | Failed, with remote stderr |
| No exit code or invalid/refused envelope | Failed, with spacedeck's error or status |

## What this page rests on

Only `spacedeck/v1` JSON envelopes with exactly one host result are accepted; refusals fail the trial.

## Where to go next

| If you want to | Go to |
|---|---|
| Write the remote objective | [Subprocess contract](../extending/objective-and-executor.md#the-subprocess-executor-and-what-it-asks-of-a-program) |
| Share a study through storage | [Resume and scale](resume-and-scale.md) |
| Read trial environment variables | [Environment reference](../reference/environment.md) |
| Look up executor methods | {{ api("atune::exec::SpacedeckExecutor", "Rust API") }} |
