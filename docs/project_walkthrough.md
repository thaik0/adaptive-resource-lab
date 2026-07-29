# Adaptive Resource Lab walkthrough

## TLDR (one paragraph)

Adaptive Resource Lab is a small, deterministic simulator for a systems
decision. When a request arrives, which constrained resource should receive
it? It routes work to capacity-one servers with different service speeds,
costs, and failure probabilities. The project is interesting because choosing
the locally fast *looking* server can build a long queue, and a learning policy
does not see a decision's result until the request completes. It compares
simple routing rules in a stable environment, after a hidden service-time
regime change, and when server quality depends on workload type.

## Main components

- `Request` holds information present at arrival: an ID, arrival time, optional
  size, priority, and Service Level Agreement (SLA) fields, plus an observable
  `WorkloadClass`. Policies do not use priority or SLA; Contextual Queue-Aware
  UCB uses the class while the original policies ignore it.
- `ServerConfig` is immutable server configuration: ID, mean service time,
  cost per request, failure probability, capacity, and optionally an immutable
  three-class workload service profile. The simulator currently accepts
  capacity `1` only.
- `ServerState` is the policy-visible snapshot: active work, queued work, and
  completion/failure counters. It does not reveal the hidden service-time mean.
- `RequestOutcome` records actual start, queue delay, sampled service time,
  completion, cost, and success. Its `start_time` is when service begins, not
  when the request arrived.
- `Server` owns one FIFO queue and samples service time and success for new
  assignments.
- `Simulator` orders arrivals, delivers delayed feedback, applies hidden
  environment changes, advances visible queues from completion events, and
  calls a routing policy.
- Routing policies choose a server index from visible server state. Learning
  policies update only from completed `RequestOutcome` values.
- `MetricsCollector` records streaming outcomes and produces latency, queue,
  service-time, cost, failure, and server-use summaries.
- Experiment modules construct three fixed scenarios, repeat deterministic
  trials, aggregate metrics, and write CSVs. `plotting.py` only turns those
  summaries into PNG charts.

## Config-driven orchestration

The command-line runner adds a small layer around the existing experiment
modules:

```text
Experiment definition
        ↓
Run configuration
        ↓
Execution: trials, aggregation, CSVs, plots
        ↓
Immutable completed run
        ↓
Read-only comparison
```

The order above has two complementary views. An **experiment definition** says
what should happen: fixed servers, workload, policy behavior, and metrics. A
**run** records one actual execution of that definition with selected policies,
seeds, and worker count. Config-driven runs publish that record as a
self-contained directory:

```text
runs/
└── 20260728T183012Z_heterogeneous_7fa21c3d/
    ├── config.json
    ├── metadata.json
    ├── trial_metrics.csv
    ├── summary_metrics.csv
    └── plots/
```

`output_dir` in a JSON run config names the parent `runs/` location, not a
directory of files to overwrite. The configuration snapshot is normalized from
the validated model, so changing the original JSON file later cannot change a
completed run's record. Metadata captures execution-specific provenance such
as UTC start/completion times, elapsed runtime, worker count, Python/platform
details, and Git revision when available. It deliberately excludes personal
machine identifiers.

Run artifacts are staged in a hidden temporary directory under the configured
parent:

```text
temporary directory
        ↓ success
final immutable-looking run directory
```

Workers execute trials only. The parent process restores deterministic task
order, aggregates, writes CSVs, generates plots, writes metadata, and then
renames the temporary directory into its final name. If any part fails, the
temporary directory is cleaned up rather than leaving partial results that
look valid. `trial_metrics.csv` and `summary_metrics.csv` remain deterministic
scientific outputs for equivalent runs, including across worker counts;
`metadata.json` is intentionally execution-specific because it contains the
run ID, timestamps, and elapsed time.

### Comparing historical runs

Once a run is published, it is a historical record. The comparison command
derives a report from two such records and never writes to, normalizes, or
otherwise changes either source directory:

```text
experiment definition
        ↓
run config
        ↓
execution
        ↓
immutable completed run
        ↓
comparison
```

`arl compare <run-a> <run-b>` first validates each run's config snapshot,
metadata, and two scientific CSVs. Runs from different experiment families are
not directly comparable because their metric schemas differ. For matching
families, the report compares common policies in Run A's configured order,
lists policies present in only one run, shows key summary metrics, and adds
provenance warnings for differences such as Git revision, dirty-state, Python
version, policy set, or seed set. Worker count, timestamps, run IDs, and
output locations are execution details rather than scientific incompatibilities.

Trial-level comparisons pair rows by the stable `(policy, seed)` identity, not
by their position in a CSV. A shared seed means both trials received the same
deterministic stochastic stream, so the Run B minus Run A difference isolates
the change between runs more directly than unrelated trial rows would. This is
descriptive paired analysis only: the command does not claim statistical
significance, calculate confidence intervals, or rerun experiments.

Scenario builders in `baseline.py`, `regime_change.py`, and
`heterogeneous.py` define what an experiment means: servers, workload,
service-time changes, and canonical policy behavior. A JSON configuration only
defines how one run should execute: the experiment identifier, selected policy
identifiers, explicit trial seeds, and output parent. The runner validates
those choices, maps them to the existing scenario functions, and leaves the
simulator independent of both the CLI and configuration format.

### Phase II parallel trial execution

Configured runs accept `--workers N` (default `1`) to execute independent
policy/seed trials in separate processes:

```text
Config
  ↓
Trial tasks
  ├─ policy A / seed 0 ─→ worker
  ├─ policy A / seed 1 ─→ worker
  ├─ policy B / seed 0 ─→ worker
  └─ policy B / seed 1 ─→ worker
                          ↓
                    unordered finishes
                          ↓
                  deterministic sort
                          ↓
                   aggregation / output
```

Execution order is allowed to be nondeterministic, but experiment semantics
and output order are deterministic. A task carries the requested policy and
seed ordering, so finished trial results are sorted back into that order before
any floating-point aggregation or artifact writing. Each worker constructs
fresh policy, server, simulator, metrics, and scenario state locally; only
simple task metadata goes into the process and immutable trial metrics return
to the parent. The parent alone writes CSVs and plots after every trial has
succeeded.

### Why the first parallel timing was modest

The first full baseline measurements were approximately `0.69s` with one
worker and `0.51s` with four workers. That is a real reduction, but it is far
from four times faster because each canonical trial is small. Starting Python
processes, importing worker code, serializing task metadata and returned
metrics, and coordinating completed tasks all have fixed costs. Aggregation,
CSV output, and plotting also remain parent-side serial work in a configured
run. Those fixed and serial portions take up a larger share of a short job
than they do of a longer one.

The benchmark command separates core trial execution from those normal output
steps. It runs the balanced heterogeneous workload with Contextual Queue-Aware
UCB at 600, 6,000, and (in the full preset) 60,000 requests, with one, two,
and four workers. The same deterministic task executor is used in every case,
but benchmark output is limited to machine-dependent timing rows rather than
normal experiment artifacts.

Two useful, intuitive measurements are:

```text
speedup = serial time / parallel time
parallel efficiency = speedup / worker count
```

For example, a four-worker result with `3.2x` speedup has `0.8` (80%) parallel
efficiency. Parallelism does not automatically make a program N times faster
with N workers: it needs enough independent simulation work to amortize
process startup and coordination, and any remaining serial work still limits
the end-to-end result. Benchmark numbers depend on the current machine and
system load, so they guide profiling rather than establish a universal claim.

### Stress larger resource pools

The performance progression is now:

```text
benchmark -> profile -> optimize measured hot paths -> stress larger resource pools -> identify scaling bottleneck
```

`arl benchmark --preset stress` keeps the deterministic heterogeneous workload
and Contextual Queue-Aware UCB, but varies both request count (6,000 and
60,000) and server count (3, 10, 30, and 100). It runs 10 fixed-seed serial
trials per configuration with three timing repetitions. The canonical
three-server experiment is not replaced: stress pools are separate and cycle
the existing SMALL-specialist, MEDIUM/generalist, and LARGE-specialist server
profiles in deterministic ID order.

The table reports minimum and mean time, requests/second, microseconds per
request, and minimum-time slowdown relative to the three-server row at the
same request count. It also shows the simple contextual-state size:
`server count x 3 workload classes`. Timing CSVs go only to ignored local
`benchmarks/results/stress_results.csv`; they are not scientific experiment
artifacts.

Why server count matters is straightforward. With three servers, one request
scores three candidates. With 100 servers, that same request may need to score
100 candidates. Before Phase III, the simulator also refreshed visible queue
state for every server at every arrival. The existing selection path suggests
that candidate work may grow with both requests and candidates, but the stress
benchmark measures whether that expectation is actually visible on a machine.
It does not claim a theoretical complexity result from the table alone.

For a focused large-pool call breakdown, the existing profile command accepts
the same deterministic server-count extension:

```bash
arl profile --requests 60000 --trials 1 --servers 100
```

This profile remains a measurement tool. It helps answer whether policy
candidate evaluation, queue-state refresh, or another simulator component has
become the dominant cost before any further optimization or systems-language
decision is made.

### Event-driven queue-state advancement

The first queue-state implementation favored simplicity. At every arrival it
asked every server to discard any completion timestamps at or before the
arrival time:

```text
arrival
    ↓
refresh every server
    ↓
route using refreshed visible state
```

That behavior is straightforward and correct, but stress measurements with
larger pools showed that it repeated work for servers whose state had not
changed. The simulator now keeps a small completion heap owned by the
simulator:

```text
scheduled completion heap
        ↓
advance due events through arrival time
        ↓
route using current visible state
```

Python's standard-library `heapq` keeps the earliest scheduled completion at
the front. Every assignment adds an entry containing its completion time, a
monotonic sequence number, and its server index. Before selection, the
simulator removes every entry at or before the arrival time; each one decreases
only that server's visible outstanding work. The sequence number makes
same-time events deterministic. A completion exactly at an arrival is removed
before the routing decision, so it no longer counts as outstanding.

This was an engineering response to measurement: start with the clear polling
model, benchmark larger pools, identify the repeated refresh work, then use
completion events to advance only changed server state. It changes only queue
visibility. Delayed policy feedback remains a separate completion-ordered heap
and the capacity-one FIFO schedule remains unchanged. Candidate selection can
still scale with the number of servers, so this does not make the entire
simulator an event framework or establish one overall complexity bound.

### Benchmarking versus profiling

Benchmarking asks, **"How fast is the system?"** The benchmark command compares
elapsed time, throughput, speedup, and efficiency across fixed workload sizes
and worker counts. It established that the larger workload has enough work to
make parallel execution worthwhile.

Profiling asks, **"Where is the time going?"** After identifying the meaningful
large serial workload, `arl profile` runs its deterministic 60,000-request,
20-trial heterogeneous workload with one worker under Python's standard
library `cProfile`. It uses the same task construction and serial executor as
the benchmark, then writes raw data and a readable summary to ignored local
`profiles/` artifacts. This sequence matters: benchmarking identifies a useful
scale, and profiling identifies the code paths worth investigating at that
scale before any performance changes are made.

The report uses three intuitive measures:

- **Self (or total) time** is time spent inside a function itself.
- **Cumulative time** is time spent in that function plus the functions it
  calls.
- **Call count** is how often a function runs; a very high count can matter
  even when each individual call is short.

The raw table keeps standard-library functions visible because they can be
meaningful, while the project-focused table makes it easy to inspect only
`adaptive_resource_lab` code. A high call count is an observation, not by
itself a reason to optimize.

## End-to-end workflow

1. Receives the request at its `arrival_time`.
2. Delivers outcomes that completed at or before that time to the policy.
3. Applies due hidden service-time changes.
4. Processes completion events at or before that time into visible queue state.
5. Asks the policy to select a server.
6. Samples the request's service time and success result.
7. Calculates queue delay, start time, and completion time.
8. Records the outcome in a supplied metrics collector.
9. Holds policy feedback until the request completes.

For example, suppose a request arrives at time `2.0`, its chosen server is
busy until `3.5`, and its sampled service time is `1.2`. It starts at `3.5`,
waits `1.5`, completes at `4.7`, and has total latency `2.7`. Metrics can
record the outcome immediately, but the learning policy receives the `1.2`
service-time observation only at time `4.7` (or just before a later arrival at
or after `4.7`).

## Queueing model

For a capacity-one first-come, first-served server:

```text
start time = max(arrival time, server next-available time)
queue delay = start time - arrival time
completion time = start time + service time
total latency = queue delay + service time
```

Each server keeps one availability timestamp, so an assignment follows work
already sent to that server. The simulator has a narrow completion heap for
visible-load advancement, but no generic event framework, priority queue,
preemption, cancellation, batching, or parallel work on a server. This is easy
to inspect, but is not a complete production-cluster model.

## Policies

All policies receive the request, ordered server list, and deterministic random
generator when needed. They may inspect `ServerState`, but never the hidden
service-time mean.

| Policy | Information and rule | Strength | Limitation |
| --- | --- | --- | --- |
| Random | Uniformly samples a server index. | Simple neutral baseline. | Ignores queues, history, cost, and reliability. |
| Round Robin | Cycles through server indexes. | Balances assignment counts over complete cycles. | Ignores queues and server differences. |
| Least Loaded | Chooses the lowest-indexed server with the fewest active plus queued requests. | Reacts directly to congestion. | Does not estimate speed, cost, or failure probability. |
| Epsilon Greedy | Learns mean service time; explores uniformly with `epsilon=0.1`, otherwise chooses the smallest mean. | Simple exploitation with continued exploration. | Queue-blind and based on full history. |
| UCB | Maximizes an optimistic service-time score using an uncertainty bonus. | Deliberately explores less-observed servers. | Queue-blind and slow to forget old observations. |
| Queue-Aware UCB | Minimizes a queue-adjusted optimistic service-time estimate. | Uses both learned speed and current congestion. | A capacity-one FIFO heuristic that still uses full-history estimates. |
| Contextual Queue-Aware UCB | Minimizes a queue-adjusted estimate for the current workload class. | Learns specialization and sees congestion. | Approximates every outstanding job as if it matched the current class. |
| Sliding-Window UCB | Uses UCB over the most recent 50 completed outcomes globally. | Can forget stale observations. | Noisier estimates and still queue-blind. |

Learning policies optimize service time rather than total latency. Service time
is the intrinsic duration sampled after assigning work. Total latency also
includes queue delay, which is partly caused by earlier routing choices. This
makes the learning target interpretable, but explains why learning the fastest
server can make total latency worse.

### Epsilon-greedy update

For a completed outcome, epsilon-greedy updates a running mean without storing
every old sample:

```text
new mean = old mean + (service time - old mean) / new observation count
```

Before a server has an observed completion, it chooses the first unobserved
server in list order. Since feedback is delayed, an initial burst can assign
more than one request before the first completion arrives. After each server
has an observation, it explores with probability `0.1`; otherwise it chooses
the smallest estimated mean service time.

### UCB score

UCB represents smaller service time as larger reward and chooses the largest
score:

```text
-estimated mean service time
+ alpha * sqrt(2 * log(total observations) / server observations)
```

The second term is an uncertainty bonus: fewer completed observations mean a
larger bonus. UCB first assigns every server once in index order; while all
initial assignments are still awaiting feedback, it deterministically chooses
the least-assigned index. The experiments use `alpha=1.0`.

Sliding-Window UCB uses that same score from one completion-ordered global
window of 50 outcomes. A new outcome in a full window evicts the globally
oldest outcome, even if it came from another server. Pending-assignment counts
stop a server from being treated as unobserved while fresh feedback is pending.

### Queue-Aware UCB

Standard UCB learns that Server 0 is intrinsically quick in the stationary
scenario, then keeps sending it work because its score does not include the
queue created by those earlier assignments. Queue-Aware UCB keeps the same
completed-outcome running means and uncertainty bonus, but uses the lower
confidence (optimistic) service-time estimate to predict the latency of one
more request:

```text
predicted latency = (outstanding requests + 1) × optimistic service time
optimistic service time = max(estimated mean - UCB bonus, 1e-9)
```

For example, an estimate of `0.8` with five outstanding requests predicts
about `6 × 0.8 = 4.8` time units. An idle server estimated at `1.2` predicts
`1 × 1.2 = 1.2`, so the second server is preferred despite being intrinsically
slower. This is a practical, queue-aware heuristic, not a proof of an optimal
UCB algorithm. It assumes capacity-one FIFO servers and roughly comparable
request sizes; it does not model the actual service time of work already in a
queue and can still adapt slowly after a hidden regime change.

### Contextual Queue-Aware UCB

The heterogeneous environment shows why one global average can hide a useful
pattern:

```text
Server 0:
good for SMALL
bad for LARGE
```

A global `mean_service_time[server_id]` merges those different jobs.
Contextual Queue-Aware UCB instead keeps small categorical beliefs:

```text
S0-small    S0-medium    S0-large
S1-small    S1-medium    S1-large
S2-small    S2-medium    S2-large
```

This is a simple contextual bandit because the scheduler uses observable
information about the current request to choose which learned server estimate
is relevant. It is not a feature-vector model or regression problem. When a
request is assigned, the policy saves its workload class by request ID; when
the delayed completion arrives, it updates the matching `(server_id,
workload_class)` running mean.

For the current class only, the policy calculates:

```text
UCB bonus = alpha × sqrt(2 × log(total class observations) / pair observations)
optimistic contextual service time = max(contextual mean - UCB bonus, 1e-9)
predicted latency = (outstanding requests + 1) × optimistic contextual service time
```

It selects the lowest predicted latency, breaking ties by server-list order.
This preserves visible queue awareness: a LARGE request may use an idle Server
1 instead of an overloaded LARGE-specialist Server 2.

The policy originally kept these small statistics in readable tuple-key
dictionaries such as `(server_id, workload_class)`. Profiling showed that
constructing and hashing those keys dominated millions of hot-path operations,
so its internal storage is now a server-sequence-by-workload-class list matrix.
Copied diagnostics still use the same tuple-key dictionary format. This is a
constant-factor Python interpreter optimization; it does not change the
algorithm or its asymptotic complexity.

The last formula is intentionally an approximation. A real FIFO queue can
contain a mixture of SMALL, MEDIUM, and LARGE jobs, but the calculation treats
all outstanding jobs as if their service behavior matched the request now
being routed. This milestone isolates the value of categorical contextual
learning; future work could track queue composition without changing the
policy's observable-information boundary.

### Phase III: event-driven queues to candidate-selection investigation

The Phase III performance progression is deliberately narrow:

```text
all-server queue polling
        ↓
event-driven completion updates
        ↓
contextual candidate selection becomes the dominant high-server cost
        ↓
investigate exact selection scaling
```

After the per-arrival all-server refresh was replaced by simulator-owned
completion events, profiling a 100-server workload showed that the contextual
selector, rather than queue-state maintenance, dominated time. This prompted
an algorithmic investigation before considering lower-level acceleration.

On its normal path for request context `c`, the policy first sums completed
observations `N_c` across every server. It then visits every server in supplied
sequence order and calculates:

```text
bonus_i,c = alpha × sqrt(2 × log(N_c) / n_i,c)
intrinsic_i,c = max(mean_i,c - bonus_i,c, 1e-9)
score_i,c = (visible outstanding_i + 1) × intrinsic_i,c
```

It replaces the winner only when `score_i,c` is strictly smaller, so exact ties
select the first server in sequence. Before this path, each workload class has
its own deterministic cold start: the first zero contextual assignment wins in
sequence order; after every pair has an assignment, pairs still awaiting their
first completion rotate by least contextual assignment count, then sequence
order. Assignment increments the corresponding selection count and saves
`request_id -> workload class` until delayed feedback arrives. A completion
updates only its saved `(server, class)` running mean and observation count.
`reset()` clears all these matrices and pending contexts.

The score inputs have different invalidation lifetimes:

- The request class selects a different column on every request.
- The visible outstanding count changes on an assignment and when a completion
  becomes visible.
- A contextual mean and its `n_i,c` change when that pair's delayed
  observation arrives.
- `N_c` changes on every completion for class `c`, which changes the UCB bonus
  for *every* server for that class, not just the completed server.

This means a historical intrinsic ordering is not sufficient. A normally weak
server can win when it is idle, a specialist can win for another request class,
and a less-observed server can win through its uncertainty bonus. Queue-load
buckets would still need an exact current ordering of these context-specific
intrinsic values. Because `N_c` changes all their bonuses together, keeping
that ordering current either requires reevaluating all servers after relevant
feedback or a substantially more complicated dynamic lower-envelope structure.
Such a structure would also need exact insert/delete updates for each queue
load transition, preserve first-sequence tie behavior, and still has an
`O(S)`-candidate worst case when loads occupy distinct buckets.

The only simple universal lower bound is
`score_i,c >= (visible outstanding_i + 1) × 1e-9`. It can prove that some
queued candidates lose only after an exceptionally small best score has
already been found; it does not materially reduce the representative workload
and still requires discovering the visible loads. Likewise, branch-and-bound
can safely stop only after evaluating enough candidates to establish such a
bound, so it has no meaningful exact average-case guarantee here.

The engineering decision is therefore to retain the exhaustive Python normal
selector. An opt-in `collect_candidate_evaluations=True` diagnostic records
only normal-path full-score work (mean, nearest-rank p95, and maximum) without
changing canonical metrics or CSV schemas. The test suite keeps a separate
tuple-key, full-scan `reference_select_server` oracle and compares it against
the production selector over deterministic arbitrary states, including 3, 10,
30, and 100 arbitrary server IDs, contexts, load patterns, observation counts,
ties, uncertainty settings, delayed feedback, and reset behavior. In steady
state, the exhaustive baseline records exactly `S` fully evaluated candidates
per selection.

This is not a proof that no sophisticated exact data structure can be built.
It is a scoped conclusion: no simple exact pruning or index reduces candidate
work without comparable global maintenance and much greater architectural
complexity. The clear future target, if profiling continues to show this loop
dominant, is low-level acceleration of the intentionally retained full scan,
not approximate routing.

### Phase IV: isolated native candidate scoring and its boundary lesson

Phase IV follows the evidence chain rather than rewriting a working simulator:

```text
stress benchmark
        ↓
event-driven queue-state advancement
        ↓
candidate selection dominates at large server counts
        ↓
exact pruning/indexing investigated and rejected
        ↓
retain exhaustive rule; isolate its numeric scan in C++
        ↓
roughly 3× faster isolated scan, but modest end-to-end improvement
        ↓
measure boundary preparation before considering a larger native design
```

The C++ boundary is intentionally narrow and stateless:

```text
Python-owned context-major policy rows and visible ServerState
        ↓  borrow stable rows; refresh one load snapshot buffer
means, observation counts, outstanding counts, N_c, alpha
        ↓
C++ exact exhaustive scan
        ↓  best server sequence index
Python records selection and later processes delayed feedback
```

The native function is exposed through
`native_select_server_index(means, observation_counts, outstanding_counts,
total_context_observations, alpha) -> int`. It has no `Request`, `Server`,
workload enum, dictionary, completion event, or mutable policy object in its
signature. The policy invokes it only after the existing contextual cold start
and pending-feedback fallback have finished. It continues to own selection
counts, pending request contexts, `observe`, `reset`, diagnostics, and all
simulation behavior.

For direct public calls, the extension validates equal nonempty sequence
lengths, positive observation counts and total observations, nonnegative
outstanding counts and alpha, and finite nonnegative means. The normal policy
path has already established those invariants, so it deliberately avoids a
redundant Python validation pass. The initial correctness-first boundary built
three new Python lists per normal selection; that baseline exposed a cost worth
measuring.

The follow-up keeps all authority in Python while removing those avoidable
column reconstructions. Contextual matrices are now context-major:
`[workload class][server sequence index]`. For a normal request, the current
class's mean and observation-count rows are therefore already stable Python
lists and can be passed directly. `observe` updates those same list entries in
place. Visible outstanding load has a different lifetime: it belongs to each
server's `ServerState` and changes when requests are assigned or complete. The
policy keeps one Python-owned list only as a reusable, immediate snapshot; it
overwrites every entry from `ServerState` just before each native call. That
buffer is never authoritative and is cleared on reset, so it cannot require
synchronizing Python policy state with C++ or become stale policy state.

The public binding still accepts generic `py::sequence` objects and validates
direct calls. It borrows the sequence objects and indexes their Python values;
it does not create `std::vector` copies. The policy uses a private prepared
entry point that accepts its existing `py::list` objects, also by borrowing,
after Python has established the normal-path invariants. That trusted entry
removes duplicate native validation, not scoring checks or mathematical work.
It remains a stateless function: C++ receives temporary inputs, produces a
Python integer sequence index, and retains no policy or simulator data.

This illustrates the Phase IV performance lesson: a hot Python kernel can be
about three times faster in native code while the simulator improves much less.
Crossing a language boundary costs Python preparation, pybind11 dispatch, and
scalar conversion. Native code helps most when enough useful work occurs per
call to amortize those costs. Here the focused boundary benchmark separately
measures full native policy selection, input preparation, the validating raw
native call on already-prepared inputs, the production prepared call, and
post-call Python bookkeeping. It writes no canonical scientific output.

The C++ code uses `double`, `std::log`, `std::sqrt`, the same `1e-9` floor,
and the same arithmetic order as Python:

```text
bonus_i = alpha × sqrt(2 × log(N_c) / n_i)
optimistic_i = max(mean_i - bonus_i, 1e-9)
score_i = (outstanding_i + 1) × optimistic_i
```

It updates the winner only for `score_i < best_score`, preserving the first
server in sequence for exact ties. It does not enable fast-math or other
unsafe floating-point optimizations. The default backend is still
`backend="python"`; `backend="native"` is explicit and raises a clear error
when the optional extension was not built. This keeps canonical experiment
configuration and its default outputs unchanged.

The build uses setuptools plus the lightweight `pybind11` build dependency,
with no separate native build system. A normal editable install builds the
optional C++17 extension when a compiler is available. The extension is marked
optional so the pure-Python package remains understandable and usable on an
environment without a working native toolchain. Native-only tests skip with an
explicit reason in that case.

Parity is tested at three levels. The direct kernel is compared with an
independent exact Python selector over deterministic generated states for 3,
10, 30, and 100 servers across all three workload classes, plus ties, near
ties, floor cases, uncertainty choices, and congestion. Policy-level tests
compare selected index, selection and observation counts, means, pending
contexts, diagnostics, feedback updates, and reset state. Simulator-level
tests compare assignment traces, start/completion times, queue delays,
successes, metrics, final visible state, and final policy diagnostics for a
small heterogeneous scenario and a larger multi-server scenario. A controlled
native-only check runs all 20 canonical contextual trials and requires their
scientific results to equal the default Python backend. Spawned workers import
the extension independently; there is no mutable native state to share.

Three separate measurements keep the decision honest. The focused kernel
benchmark uses deterministic prepared inputs at 3, 10, 30, 100, and 300
servers and includes full Python-call-to-C++-return time.
`run_native_boundary_benchmark()` uses deterministic warm policy state to
separate preparation and boundary components without emitting experiment
artifacts. The end-to-end native stress benchmark uses the existing
60,000-request, 10-trial, one-worker workload at 3, 10, 30, and 100 servers
and compares only otherwise-identical Python and native policies. A kernel
speedup alone is insufficient: the native backend earns its maintenance cost
only if the end-to-end measurement improves materially at meaningful server
counts. Any deeper native policy state remains a separate architecture decision,
not a default next step.

## Delayed feedback

A policy cannot learn a request's service time when it assigns that request:
the duration is unknown until service finishes. The simulator delivers feedback
in completion-time order before the next arrival at or after the completion,
then flushes any remaining feedback after the workload ends. During a burst,
a policy can therefore make several decisions before seeing any outcome.

## Stationary experiment

The stationary experiment has three capacity-one servers:

| Server | Description | Mean service time | Cost/request | Failure probability |
| --- | --- | ---: | ---: | ---: |
| 0 | Fast but expensive | 0.8 | 0.050 | 0.01 |
| 1 | Balanced | 1.2 | 0.025 | 0.02 |
| 2 | Slow but cheap | 1.8 | 0.010 | 0.03 |

Each of 20 trials uses one seed from `0` through `19`. Every policy receives
the same deterministic workload of 500 requests: request `i` arrives at
`i * 0.4`, with size `1.0`, priority `0`, and no SLA. Service times and
failures are stochastic but reproducible from the seed. Metrics include mean
latency, nearest-rank p95 latency, mean queue delay, service time, failure
rate, cost, and server use. The summary reports means and sample standard
deviations across trials; p95 is calculated per trial before averaging.

This tests how balancing and service-time learning behave when the server
environment stays fixed but queues matter.

## Heterogeneous workloads

The first two scenarios are effectively homogeneous: a server's mean service
time is the same for every request (apart from the existing `size` multiplier),
so one server can be globally faster than another. The heterogeneous scenario
adds three observable classes:

```text
SMALL, MEDIUM, LARGE
```

The hidden environment uses these class-specific service-time means:

| Server | SMALL | MEDIUM | LARGE |
| --- | ---: | ---: | ---: |
| 0 | 0.45 | 1.00 | 2.20 |
| 1 | 0.90 | 0.65 | 1.10 |
| 2 | 1.60 | 1.00 | 0.55 |

Server 0 is a SMALL specialist, Server 1 is best for MEDIUM work and is a
reasonable generalist, and Server 2 is a LARGE specialist. Thus, no server is
globally best for every request. The canonical experiment creates 600 requests
with exactly 200 of each class. It shuffles that class list exactly once with a
dedicated `random.Random(2026)` before assigning arrivals at `request_id *
0.4`. Every policy and trial receives that same workload order; simulator seed
only controls service-time and failure draws. Requests use `size=1.0`, so class
is the primary workload-size abstraction in this scenario while `size` remains
backward compatible and continues to scale whichever service-time mean applies.

This reveals a representation limit in the original learning policies. They
receive `request.workload_class` but intentionally retain a single estimate:

```text
mean_service_time[server]
```

That cannot express that Server 0 is good for SMALL but bad for LARGE.
Contextual Queue-Aware UCB is included in this experiment and instead learns:

```text
mean_service_time[(server, workload_class)]
```

Class-specific latency and routing counts are calculated from each outcome's
`request_id` and the original request lookup, not inferred from service time
or the selected server.

The existing scalar `ServiceTimeChange` is intentionally rejected for a server
with a workload profile: changing just one mean would not say which of the
three hidden class means should change. The canonical regime-change experiment
continues to use profile-free servers unchanged.

## Regime-change experiment

The nonstationary experiment starts with the same servers, arrivals, policies,
and seeds. At time `100.0`, immediately before routing the request arriving at
that time, hidden service-time means change:

| Server | Before | At time 100.0 and after |
| --- | ---: | ---: |
| 0 | 0.8 | 1.8 |
| 1 | 1.2 | 0.7 |
| 2 | 1.8 | 1.8 |

Policies are not notified. They learn only from later completed outcomes, and
already assigned work keeps its initially sampled service time. Pre-change
metrics cover arrivals before `100.0`; the arrival exactly at `100.0` is
post-change. Post-change metrics describe requests assigned in the new
environment, not merely outcomes that happen to complete after that time.

Full-history epsilon-greedy, UCB, and Queue-Aware UCB may adapt slowly because
their estimates include data from when Server 0 was fastest. Queue-Aware UCB
can still divert work when that stale preference creates visible congestion;
Sliding-Window UCB instead tests whether forgetting old outcomes improves its
service-speed estimate.

## Key findings

The generated summaries describe this workload, not a universal ranking. In
the stationary 20-trial run, Least Loaded has the smallest mean latency
(`3.431`) and mean trial-level p95 latency (`8.913`). Queue-Aware UCB follows
at `4.356` mean latency and `9.443` mean trial-level p95: it substantially
improves on queue-blind learning but does not beat the purely load-aware rule
in this particular workload. Random and Round Robin are around `22`;
Sliding-Window UCB is `23.165`; and queue-blind full-history learning is much
higher: epsilon-greedy `67.551` and UCB `67.858`. Their mean queue delays are
about `66.7` and `67.0` after concentrating assignments on Server 0.

In the regime-change run, Least Loaded remains lowest overall (`4.128`) and
post-change (`5.171`) mean latency. Epsilon-greedy and UCB retain a preference
for now-slow Server 0: on average they send `216.55` and `185.10` post-change
requests to it, versus `24.45` and `60.30` to now-fast Server 1. Their
post-change mean latencies are `194.386` and `165.129`. Queue-Aware UCB sends
only `60.15` post-change requests to Server 0 and `141.60` to Server 1,
reaching `5.671` post-change mean latency. Its full-history estimates still
adapt imperfectly, but queue visibility prevents the severe overload seen in
standard UCB. Sliding-Window UCB sends more work to Server 1 (`163.00`) and
reaches `26.875` post-change mean latency, but remains above Least Loaded
(`5.171`) under this heavy load.

## Limitations

- Requests are simplified; priority and SLA do not currently affect routing.
- Servers have capacity one and a FIFO queue.
- Learning objectives are queue-blind service-time objectives, not total
  latency or cost/reliability tradeoffs.
- Most learning policies are non-contextual: they do not maintain distinct
  estimates for the observable workload classes.
- Contextual Queue-Aware UCB treats mixed-class FIFO queues as though their
  outstanding jobs match the current request's class.
- Service times and failures use synthetic distributions.
- This is a simulator, not a cloud deployment; it has no real APIs, database,
  resource manager, or production telemetry.
- No result claims that a policy is universally best; workloads and objectives
  can change the ranking.
