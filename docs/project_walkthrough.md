# Technical Walkthrough

Adaptive Routing Simulator is a deterministic simulator for adaptive request
routing. It studies a deceptively difficult systems decision: which constrained
resource should receive a request when service speed is unknown, queues are
changing, and the result of a decision is not observable until later?

This document describes the final architecture first, then explains the
measurements and decisions that produced it.

## Problem model

A `Request` arrives with a stable ID, arrival time, size multiplier, and an
observable workload class. Priority and SLA fields exist in the model but do
not affect the current policies. Workload classes are the fixed categorical
values `SMALL`, `MEDIUM`, and `LARGE`.

A `ServerConfig` contains immutable environment parameters:

- server ID;
- mean service time or a three-class service profile;
- cost per request;
- failure probability; and
- capacity, currently required to equal one.

The policy does not receive those hidden service parameters. It sees only each
server's `ServerState`: active work, queued work, and completed/failed outcome
counters.

For a capacity-one FIFO server:

```text
start time      = max(arrival time, next available time)
queue delay     = start time - arrival time
completion time = start time + sampled service time
total latency   = queue delay + service time
```

Service time is sampled from an exponential distribution. Success is sampled
from the configured failure probability. Both use the simulator's dedicated
seeded `random.Random` instance, so a fixed trial seed and request sequence
produce a fixed outcome sequence.

A `RequestOutcome` records the selected server, actual start and completion
times, queue delay, service time, cost, and success. Metrics may record that
fully determined outcome immediately, but a learning policy cannot observe its
service time until the completion becomes due. This delayed-feedback boundary
is fundamental to the experiment.

## Final architecture

```text
Config file / CLI
        |
        v
      Runner
        |
        +----------------------> spawned trial workers
        |                        fresh Python state per trial
        |                                  |
        |                                  v
        |                    +---------------------------+
        |                    |         Simulator         |
        |                    | arrivals and event order  |
        |                    +------+---------------+----+
        |                           |               |
        |                 completion-event heap     |
        |                           |               v
        |                           |         Routing policy
        |                           |               |
        |                           v               | explicit opt-in
        |                     Python Servers        v
        |                     mutable FIFO state  C++17 scorer
        |                                           stateless
        v
 Parent-side aggregation, metrics, CSVs, and plots
        |
        v
 Atomically published run directory
        |
        v
 Read-only run comparison
```

The ownership boundaries are deliberately concrete:

| Responsibility | Owner |
| --- | --- |
| Request and outcome validation | `models.py` |
| Mutable FIFO state and service sampling | `server.py` |
| Arrival, completion, feedback, and regime-change ordering | `simulator.py` |
| Routing decisions and learned estimates | `policies.py` |
| Scenario construction and scientific aggregation | `baseline.py`, `regime_change.py`, `heterogeneous.py` |
| Deterministic serial/process execution | `runner.py` |
| Run staging, provenance, and publication | `run_artifacts.py` |
| Historical artifact validation and comparison | `comparison.py` |
| Timing and profiling | `benchmark.py`, `profile_run.py`, `native_benchmark.py` |
| Optional exact numeric scoring | `native.py`, `native/selection.cpp` |

Python remains authoritative for every scientific behavior. The native
extension has no simulator, request, server, policy object, completion queue,
or retained mutable state.

## Simulator architecture

### Per-arrival order

`Simulator.run` sorts requests by arrival time with Python's stable sort.
For each arrival it performs this exact sequence:

1. deliver policy feedback for outcomes completing at or before the arrival;
2. apply hidden service-time changes due at or before the arrival;
3. advance policy-visible server load for completions due at or before the
   arrival;
4. ask the policy for a server sequence index;
5. assign and sample the request on that server;
6. record the complete outcome in the optional metrics collector;
7. schedule separate feedback and visible-completion events.

At the end of the request stream, all remaining feedback is delivered in
completion order. Returned outcomes remain in stable arrival order.

The ordering at equal timestamps is intentional. A service-time change at an
arrival affects that new assignment. A completion at an arrival is no longer
outstanding for routing. A monotonic insertion sequence in each heap prevents
equal-time events from requiring comparisons between outcomes or server
objects.

### Mutable server state

Each `Server` owns:

- the immutable `ServerConfig` reference;
- policy-visible `ServerState`;
- `next_available_time`;
- its FIFO sequence of pending completion times;
- current outstanding-request count; and
- the hidden scalar mean used for future non-contextual samples.

An assignment directly updates visible active/queued counts. The simulator
later calls `complete_one` only for the server named by a due completion event.
`Server.refresh_state` remains as a defensive standalone API for callers that
use `Server.process` without the simulator. Production simulation does not poll
it.

The duplicate-looking local completion deque and simulator completion heap
serve different purposes. The heap finds the next changed server globally.
The server deque preserves that server's FIFO invariant and supports direct
standalone refresh. Neither owns learning feedback.

### Delayed feedback

Queue visibility and learning feedback both become due at completion time, but
they are separate concepts:

- completion advancement changes active and queued counts;
- policy observation changes learned statistics.

During a burst, a policy may route many requests before observing any result.
Learning policies therefore distinguish immediate assignment counts from
completed observation counts. Contextual Queue-Aware UCB additionally stores
`request_id -> workload class` until that request's feedback arrives.

### Reset and determinism

Every `run` reconstructs the simulator RNG from its seed, resets every internal
server, resets the service-change cursor, and calls a policy's `reset` method
when present. The simulator constructs fresh internal servers even if callers
provide `Server` instances. Repeated runs therefore do not inherit queue,
random, or learned state.

Determinism depends on preserving:

- request ordering;
- policy and server sequence order;
- strict tie-breaking rules;
- random draw order;
- feedback and completion ordering;
- config policy/seed order before aggregation; and
- stable CSV field order and line endings.

## Policies and learning progression

Every policy implements the small `RoutingPolicy` protocol:

```text
select_server(request, servers, rng) -> server sequence index
observe(outcome) -> None
```

Policies return a sequence index, not a public server ID. Built-in policies
never inspect hidden service parameters.

### Fixed and visible-state policies

**Random** samples a uniform server index.

**Round Robin** cycles deterministically through server sequence order and
resets its cursor between runs.

**Least Loaded** chooses the smallest
`active_requests + queued_requests`, breaking ties by server sequence.

These policies establish useful baselines: assignment balance, live congestion,
and random routing are different signals.

### Epsilon-greedy and UCB

Epsilon-greedy learns each server's mean service time incrementally:

```text
new mean = old mean + (service time - old mean) / new observation count
```

After cold start it explores uniformly with probability `0.1`; otherwise it
chooses the lowest learned mean.

UCB treats lower service time as greater reward:

```text
score_i =
  -estimated mean service time_i
  + alpha * sqrt(2 * log(total observations) / observations_i)
```

It selects the largest score. The uncertainty bonus causes deliberate
exploration of less-observed servers. Canonical experiments use `alpha=1.0`.

Both policies are queue-blind. Learning that one server is intrinsically fast
can cause them to send it enough work that queue delay dominates total
latency.

### Sliding-Window UCB

Sliding-Window UCB uses the most recent 50 completed outcomes globally. A new
completion evicts the globally oldest observation, even when it belongs to a
different server. Pending assignment counts prevent a server with in-flight
cold-start work from being treated as completely unexplored.

The window can forget stale pre-change evidence, but estimates are noisier and
the decision still ignores visible queue load.

### Queue-Aware UCB

Queue-Aware UCB keeps the same completed-outcome estimates and uncertainty
bonus, then predicts the FIFO latency of one additional assignment:

```text
optimistic service time_i =
  max(estimated mean_i - uncertainty bonus_i, 1e-9)

predicted latency_i =
  (visible outstanding requests_i + 1) * optimistic service time_i
```

It selects the smallest predicted latency and breaks ties by sequence order.
The `1e-9` floor prevents a large uncertainty bonus from creating a zero or
negative duration estimate.

This is a heuristic, not an exact completion-time prediction, but it combines
learned speed with the congestion created by earlier choices.

## Heterogeneous and contextual learning

The heterogeneous scenario gives every server a hidden service profile:

| Server | SMALL | MEDIUM | LARGE | Role |
| --- | ---: | ---: | ---: | --- |
| 0 | 0.45 | 1.00 | 2.20 | SMALL specialist |
| 1 | 0.90 | 0.65 | 1.10 | MEDIUM specialist/generalist |
| 2 | 1.60 | 1.00 | 0.55 | LARGE specialist |

The workload contains exactly 200 requests of each class. Their class list is
shuffled once with `random.Random(2026)` before arrival times are assigned at
0.4-unit intervals. Every policy and trial sees that same class order. Trial
seeds affect service and failure draws, not workload composition.

Non-contextual learners maintain:

```text
mean service time[server]
```

That representation cannot express that one server is good for SMALL work and
bad for LARGE work. Contextual Queue-Aware UCB instead maintains:

```text
mean service time[workload class][server sequence index]
observation count[workload class][server sequence index]
assignment count[workload class][server sequence index]
```

For the current class `c`:

```text
bonus_i,c = alpha * sqrt(2 * log(total observations_c) / observations_i,c)
optimistic_i,c = max(mean_i,c - bonus_i,c, 1e-9)
score_i,c = (visible outstanding_i + 1) * optimistic_i,c
```

The lowest score wins, with strict first-index tie-breaking. Each class has an
independent deterministic cold start. If all first assignments for a class are
still pending, unobserved pairs rotate by fewest contextual assignments and
then sequence order.

Context-major lists replaced earlier tuple-key dictionaries on the hot path
after profiling showed repeated tuple construction and enum hashing. Copied
diagnostic properties still expose readable `(server_id, workload_class)`
mappings. This changed representation, not the algorithm.

The queue term approximates all outstanding work using the current request's
class-specific service estimate. A real FIFO queue may mix classes. Tracking
queue composition would be a different model, so the approximation remains
explicit.

## Experiment infrastructure

### Canonical scenarios and configs

Scenario modules define servers, requests, policy defaults, metrics, and CSV
schemas. A JSON config does not redefine those scientific inputs. It selects:

- experiment family;
- stable policy identifiers;
- explicit unique seeds; and
- an output parent directory.

`policy_registry.py` is the single explicit mapping from config-safe identifiers
to display names and fresh policy factories.

The CLI exposes four surfaces:

```text
arl run <config> [--workers N]
arl compare <run-a> <run-b>
arl benchmark --preset {quick,full,stress}
arl profile [--requests N] [--trials N] [--servers N]
```

`python -m adaptive_resource_lab` supports the same interface.

### Deterministic trial workers

Configured work is decomposed into immutable `TrialTask` values in
policy-major, seed-minor order. With one worker, tasks run serially. With more
workers, a `ProcessPoolExecutor` uses the explicit `spawn` context.

```text
policy A / seed 0 ----\
policy A / seed 1 -----+--> independent worker completion order
policy B / seed 0 -----+              |
policy B / seed 1 ----/               v
                               deterministic task sort
                                        |
                                        v
                              aggregation and artifacts
```

Each worker builds fresh policy, server, simulator, metrics, and workload
state. Workers return immutable trial metrics and never write normal run
artifacts. The parent restores configured order before floating-point
aggregation, CSV writing, and plotting. This is why changing worker count
cannot change scientific output.

### Run artifacts and comparison

A config-driven run stages all artifacts in a hidden temporary sibling
directory:

```text
runs/
└── <run-id>/
    ├── config.json
    ├── metadata.json
    ├── trial_metrics.csv
    ├── summary_metrics.csv
    └── plots/
```

`config.json` is the normalized validated input. `metadata.json` records UTC
timestamps, elapsed time, worker/trial counts, Python/platform details, and Git
revision/dirty state when available. It omits personal machine identifiers.

Only after trials, aggregation, CSVs, plots, and metadata all succeed does the
parent atomically rename the staging directory to its final run ID. Failure
cleans the unpublished directory, so partial work does not resemble a completed
run.

Comparison is read-only. It validates both run directories, rejects different
experiment families, reports shared and unique policies, highlights provenance
differences, and compares shared metrics. Trial deltas pair by `(policy, seed)`
identity rather than row position. They are descriptive paired differences,
not significance tests.

## Scaling investigation

Performance work was driven by fixed measurements rather than by changing the
scientific workload.

### Multiprocessing benchmark

The `quick` and `full` presets measure the same contextual heterogeneous trial
path at larger request counts and worker counts. The timed region includes task
execution and ordered collection, but excludes normal plot and artifact
generation.

```text
speedup = serial minimum time / parallel minimum time
parallel efficiency = speedup / worker count
```

Small trials often become slower with extra processes because spawn, imports,
serialization, and coordination are fixed costs. Larger independent trials
amortize that overhead.

### Resource-pool stress benchmark

The `stress` preset keeps execution serial and varies server count across
3, 10, 30, and 100. Server profiles cycle through the same three canonical
specialist types in deterministic ID order.

One local 60,000-request, 10-trial measurement recorded:

| Servers | Minimum seconds | Microseconds/request | Slowdown vs 3 |
| ---: | ---: | ---: | ---: |
| 3 | 2.029 | 3.381 | 1.00x |
| 10 | 2.880 | 4.801 | 1.42x |
| 30 | 5.336 | 8.894 | 2.63x |
| 100 | 13.985 | 23.308 | 6.89x |

These numbers are machine-dependent and live in ignored benchmark artifacts.
Their role was to expose a scaling problem, not to establish a portable
performance claim.

### Profiling

`arl profile` uses `cProfile` around the same task builder and one-worker
executor. It emits raw and readable summaries beneath ignored `profiles/`.

Before the event-driven redesign, a 100-server profile showed both contextual
candidate selection and per-arrival all-server refresh consuming substantial
time. After queue advancement changed, the exact contextual candidate scan
became the dominant high-server-count path.

## Event-driven completion redesign

The first correct implementation refreshed every server at every arrival:

```text
arrival -> refresh server 0 -> ... -> refresh server S-1 -> route
```

That was clear at three servers but repeated work for servers whose state had
not changed. The final simulator instead keeps a min-heap of scheduled
completion events:

```text
assignment
    -> push (completion time, sequence, server index)

next arrival
    -> pop only due completions
    -> update only affected servers
    -> route against current visible state
```

This preserves completion-at-arrival semantics, FIFO schedules, tie order,
delayed feedback, and all canonical outputs. A test-only implementation of the
old refresh-all lifecycle remains as a correctness oracle and is compared
against the event-driven simulator across policies and scenarios.

This is intentionally not a generic event framework. The simulator needs only
completion visibility and delayed observations, so two small heaps keep the
data flow explicit.

## Exact candidate selection

After queue polling was removed, a normal contextual decision still needed the
current score for every server. The inputs invalidate at different times:

- request class can change every arrival;
- visible load changes on assignments and completions;
- one pair's mean/count changes on delayed feedback; and
- the total observations for a class changes every class completion, altering
  every uncertainty bonus in that class.

A historical ordering is therefore insufficient. A normally slow server can
win when idle, a specialist can win only for one class, and a less-observed
server can win through its uncertainty bonus.

The only universal lower bound is:

```text
score_i,c >= (visible outstanding_i + 1) * 1e-9
```

It becomes useful only after finding an exceptionally small current best score
and still requires live load. Load buckets or a dynamic lower envelope would
need global updates, exact insertion/removal as queues change, preservation of
first-index ties, and still admit an `O(S)` worst case.

The final decision was to retain the obvious exhaustive scan. Optional
candidate-evaluation diagnostics verify that steady-state normal selection
evaluates exactly `S` candidates. A separate tuple-key reference policy in the
tests compares arbitrary IDs, contexts, loads, observation counts, ties,
delayed feedback, and reset behavior against production.

## Native acceleration

Once the exact scan was intentionally retained, its numeric loop became a
reasonable low-level boundary:

```text
Python policy state + live ServerState
        |
        | borrow current mean/count rows
        | refresh reusable outstanding-load snapshot
        v
means, counts, outstanding counts, total observations, alpha
        |
        v
stateless C++17 exhaustive scorer
        |
        v
winning server sequence index
        |
        v
Python selection bookkeeping and delayed observation
```

The C++ kernel uses `double`, `std::log`, `std::sqrt`, the same arithmetic
order, and the same `1e-9` floor as Python:

```text
bonus_i = alpha * sqrt(2 * log(N_c) / n_i)
optimistic_i = max(mean_i - bonus_i, 1e-9)
score_i = (outstanding_i + 1) * optimistic_i
```

It replaces the winner only when `score_i < best_score`, preserving the first
server for exact ties. There is no fast-math flag or approximate selection.

The public binding accepts generic Python sequences and validates:

- equal nonempty lengths;
- finite nonnegative means and alpha;
- positive observation counts and total observations; and
- nonnegative outstanding counts.

The production policy already establishes those invariants after cold start.
Its private prepared entry point therefore accepts the policy-owned Python
lists without repeating validation. Context-major matrices let it borrow stable
mean/count rows. A reusable Python-owned outstanding-count list is overwritten
from live `ServerState` before every native call; it is a snapshot, never
authoritative state.

`backend="python"` remains the default. `backend="native"` is explicit and
fails clearly if the optional extension was not built. Native tests skip
cleanly when unavailable.

Parity is checked at three levels:

1. direct kernel versus an independent Python scorer across generated states;
2. policy state, selections, observations, pending contexts, and resets; and
3. full simulator traces, metrics, visible state, multiprocessing import, and
   all 20 canonical contextual trials.

Focused native tools distinguish isolated kernel time, Python boundary
preparation, validating versus prepared calls, bookkeeping, and end-to-end
stress execution. A faster isolated loop does not imply the same whole-system
speedup because Python still gathers live load and crosses the pybind11
boundary once per normal decision.

## Scientific results

The summaries below describe these fixed workloads, not universal policy
rankings.

### Stationary baseline

| Policy | Mean latency | Mean trial p95 | Mean queue delay |
| --- | ---: | ---: | ---: |
| Least Loaded | **3.431** | **8.913** | **2.300** |
| Queue-Aware UCB | 4.356 | 9.443 | 3.238 |
| Round Robin | 21.279 | 88.609 | 20.013 |
| Random | 22.222 | 89.645 | 20.959 |
| Sliding-Window UCB | 23.165 | 51.048 | 22.108 |
| Epsilon Greedy | 67.551 | 144.103 | 66.669 |
| UCB | 67.858 | 145.990 | 66.980 |

Queue-blind learning concentrated work on the fastest intrinsic server and
created the longest queues. In this workload, direct load balancing beat
service-speed learning.

### Regime change

| Policy | Overall mean latency | Post-change mean latency |
| --- | ---: | ---: |
| Least Loaded | **4.128** | **5.171** |
| Queue-Aware UCB | 4.996 | 5.671 |
| Sliding-Window UCB | 21.456 | 26.875 |
| Round Robin | 24.576 | 36.970 |
| Random | 24.926 | 37.273 |
| UCB | 97.529 | 165.129 |
| Epsilon Greedy | 112.657 | 194.386 |

UCB sent an average of 185.10 post-change requests to the now-slow Server 0
and 60.30 to the now-fast Server 1. Queue-Aware UCB sent 60.15 and 141.60.
Congestion did not erase stale evidence, but it prevented severe overload.

### Heterogeneous workload

| Policy | Mean latency | Mean queue delay |
| --- | ---: | ---: |
| Contextual Queue-Aware UCB | **1.202** | **0.501** |
| Least Loaded | 2.176 | 1.145 |
| Queue-Aware UCB | 2.668 | 1.648 |
| Round Robin | 4.778 | 3.763 |
| Random | 7.311 | 6.274 |
| Sliding-Window UCB | 16.189 | 15.157 |
| UCB | 70.305 | 69.365 |
| Epsilon Greedy | 77.272 | 76.324 |

Contextual Queue-Aware UCB learned specialization and kept queues controlled.
On average it sent 159.25 SMALL requests to Server 0, 118.20 MEDIUM requests
to Server 1, and 152.20 LARGE requests to Server 2, out of 200 per class.

Trial-level p95 values are calculated with the nearest-rank rule and then
averaged across trials. They are not pooled request-level percentiles.

## Validation strategy

The test suite tells the architecture's correctness story:

- model validation rejects invalid and non-finite inputs;
- server tests lock FIFO and standalone refresh behavior;
- simulator tests lock event ordering, delayed feedback, resets, and
  event-driven/reference equivalence;
- policy tests cover cold starts, tie-breaking, learning, queue awareness,
  reference equivalence, and diagnostics;
- native tests cover validation and Python parity, skipping when unavailable;
- runner tests compare serial and spawned-worker results;
- artifact tests cover cleanup and atomic publication;
- comparison tests cover schema validation and seed-identity pairing; and
- one end-to-end test locks SHA-256 hashes for all six canonical CSVs.

Canonical artifacts are deterministic, while metadata timestamps, run IDs,
elapsed times, plots, benchmark CSVs, and profile data are intentionally not
used as byte-for-byte scientific locks.

## Current limitations and lessons

- Workloads, service times, and failures are synthetic.
- Servers are capacity-one FIFO resources with no priority, preemption,
  cancellation, batching, or per-server parallelism.
- Priority and SLA request fields do not influence current policies.
- Most learning objectives target service time rather than total latency,
  cost, or reliability.
- Contextual queue prediction approximates mixed-class outstanding work using
  the class of the new request.
- Exact candidate scoring remains linear in server count.
- Native acceleration is optional and increasingly useful only when candidate
  pools are large enough to amortize preparation and call overhead.
- Python remains responsible for gathering current server load.
- Parallelism is local and trial-level. There is no distributed/cloud
  execution, database, API, or production scheduler integration.
- A policy ranking is a property of a workload and objective, not a universal
  result.

The main engineering lessons are similarly bounded:

1. delayed feedback and visible queue state must be modeled separately;
2. deterministic parallelism requires restoring semantic order before
   aggregation;
3. event-driven state advancement removes repeated polling without requiring a
   generic event framework;
4. exact pruning should earn its complexity against the real invalidation
   pattern; and
5. a native hot loop is only as useful as the Python/native boundary around it.
