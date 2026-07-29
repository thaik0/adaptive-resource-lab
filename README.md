# Adaptive Resource Lab

This project is a deterministic simulator for one scheduling
question: where should a request go when resource performance is unknown,
congestion matters, and feedback arrives late?

The project compares fixed routing rules with online learning policies across
stationary, changing, and heterogeneous workloads. Python owns the complete
scientific model. An optional C++17/pybind11 extension accelerates only the
exact candidate-scoring loop used by Contextual Queue-Aware UCB.

## Tech stack

- **Python 3.11+:** simulator, policies, experiments, CLI, and multiprocessing
- **C++17 + pybind11:** optional stateless candidate-scoring acceleration
- **Matplotlib:** experiment visualizations
- **pytest:** deterministic, parity, artifact, and integration testing
- **setuptools / pyproject.toml:** packaging and optional native build
- **Standard library:** `heapq`, `concurrent.futures`, `multiprocessing`, `cProfile`, CSV, and JSON tooling

## Why?

A technical example is GPU inference routing. A cluster may contain different
GPU generations, memory capacities, and resident models. One GPU might be best
for a short single request, while another is better for a large batch or a
memory-heavy model. The router can see current queues, but it learns the real
service time only after work completes. Sending every request to the
fastest-looking GPU can therefore overload it while a better-matched resource
sits underused.

The same problem appears outside computing. Consider airport security
checkpoints serving solo travelers, families coordinating several people and
bags, and travelers using wheelchairs or requesting disability-related
assistance. Lanes can differ in staffing, equipment, accessibility, and current
congestion, so there is no single best lane for every traveler. Accessibility
needs should always be honored; within those constraints, good routing matches
different needs to suitable lanes while accounting for the queues already
forming.

Both examples motivate the same question studied here: can a router learn
which resources work best for different request types without ignoring live
congestion?

## Architecture

```text
JSON config / arl CLI
          |
          v
        Runner --------------------> Trial worker processes
          |                              |
          |                    fresh policy + simulator per trial
          |                              |
          |                              v
          |                    +--------------------+
          |                    |     Simulator      |
          |                    | arrivals + delayed |
          |                    | feedback ordering  |
          |                    +----+-----------+---+
          |                         |           |
          |               completion-event heap |
          |                         |           v
          |                         |        Routing policy
          |                         |           |
          |                         v           | (optional)
          |                      Servers        v
          |                    mutable FIFO   stateless C++17
          |                       state       scoring kernel
          |                         |
          v                         v
   aggregation / metrics <----- request outcomes
          |
          v
 reproducible run directory -----> read-only run comparison
```

Each capacity-one server processes requests in FIFO order. A request's total
latency is its queue delay plus sampled service time. Policies see current
active and queued counts, but not hidden service-time parameters. Learning
policies observe an outcome only when its request completes.

The simulator advances visible load from a completion-event heap. It touches
only servers whose completions are due instead of polling every server at every
arrival. Delayed policy feedback uses a separate heap because queue visibility
and learning feedback are distinct responsibilities.

## Policies

| Policy | Core decision |
| --- | --- |
| Random | Uniform random server |
| Round Robin | Next server in stable sequence order |
| Least Loaded | Fewest active plus queued requests |
| Epsilon Greedy | Lowest learned mean service time, with 0.1 exploration |
| UCB | Optimistic learned service time with uncertainty bonus |
| Sliding-Window UCB | UCB over the most recent 50 completed outcomes |
| Queue-Aware UCB | Optimistic service time multiplied by visible outstanding load |
| Contextual Queue-Aware UCB | Queue-Aware UCB with separate estimates for SMALL, MEDIUM, and LARGE requests |

All cold starts, tie-breaks, random-number use, and delayed-feedback rules are
deterministic for a fixed seed. Candidate scoring is  exhaustive:
the request class, learned means, uncertainty, and live queue load can all
change the winner, and no simple exact pruning rule reduced work without
comparable global maintenance.

## Experiments and findings

Every canonical experiment uses seeds `0` through `19`.

- **Baseline:** 500 requests routed among fixed servers with mean service times
  0.8, 1.2, and 1.8.
- **Regime change:** at time 100, Server 0 slows from 0.8 to 1.8 while Server 1
  speeds up from 1.2 to 0.7. Policies are not notified.
- **Heterogeneous:** 600 balanced, deterministically shuffled SMALL, MEDIUM,
  and LARGE requests. The three servers specialize in different classes.

The important result is the heterogeneous one. Contextual Queue-Aware UCB
learned the specialist structure while accounting for congestion and achieved
the lowest mean latency:

| Policy | Heterogeneous mean latency | Mean queue delay |
| --- | ---: | ---: |
| Contextual Queue-Aware UCB | **1.202** | **0.501** |
| Least Loaded | 2.176 | 1.145 |
| Queue-Aware UCB | 2.668 | 1.648 |
| Round Robin | 4.778 | 3.763 |

It routed an average of 159.25 of 200 SMALL requests to the SMALL specialist,
118.20 MEDIUM requests to the MEDIUM specialist, and 152.20 LARGE requests to
the LARGE specialist.

Two other findings shaped the design:

- In the baseline, Least Loaded had the best mean latency (`3.431`).
  Queue-blind epsilon-greedy and UCB overloaded the fastest-looking server and
  reached `67.551` and `67.858`.
- After the regime change, Queue-Aware UCB reached `5.671` post-change mean
  latency versus `165.129` for UCB. Visible congestion limited the damage from
  stale full-history estimates.

The systems investigation followed the measured bottleneck:

```text
larger-pool stress benchmark
        -> all-server polling exposed
        -> event-driven completion updates
        -> exact candidate scan became dominant
        -> simple exact pruning rejected
        -> optional native scoring added
        -> Python/native boundary preparation reduced
```

One local 60,000-request stress measurement made the scaling visible: the
100-server Python run took about `6.89x` the three-server time. Profiling then
showed candidate scoring dominating the 100-server path. These timings are
machine-dependent engineering evidence, not scientific policy results.

## Install

Python 3.11 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest -q
```

`python -m pip install -e .` installs the runtime without pytest. The build
attempts the small optional C++17 extension because pybind11 is a build
dependency, but the extension is marked optional: a failed native compile does
not prevent pure-Python use. A working C++17 compiler is required only for
`backend="native"`.

Check the installed command and module entry point:

```bash
arl --help
python -m adaptive_resource_lab --help
```

## Run

Canonical scripts write CSVs and plots beneath `results/`:

```bash
python3 experiments/run_baseline.py
python3 experiments/run_regime_change.py
python3 experiments/run_heterogeneous.py
```

Config-driven runs select a canonical experiment, policy subset, seed set, and
output parent without redefining scientific behavior:

```bash
arl run configs/heterogeneous_quick.json
arl run configs/heterogeneous.json --workers 4
```

Each successful run is published atomically as a self-contained directory:

```text
runs/<run-id>/
├── config.json
├── metadata.json
├── trial_metrics.csv
├── summary_metrics.csv
└── plots/
```

Workers receive immutable trial metadata and build fresh simulator and policy
state. The parent restores configured policy/seed order before floating-point
aggregation and artifact writing, so worker count cannot change scientific
CSVs.

Compare two completed runs without modifying either one:

```bash
arl compare runs/<run-a> runs/<run-b>
```

Comparison validates each artifact set, rejects different experiment
families, reports provenance differences, and pairs trial deltas by
`(policy, seed)` rather than CSV row position.

## Benchmark and profile

Performance tools write only ignored, machine-local artifacts:

```bash
arl benchmark --preset quick
arl benchmark --preset full
arl benchmark --preset stress
arl profile --requests 600 --trials 2
arl profile --requests 60000 --trials 1 --servers 100
```

The regular benchmark measures trial execution across worker counts. The
stress preset varies server-pool size. Profiling uses the same serial task
builder and executor as production runs.

## Optional native scorer

The default contextual backend is Python and remains the source of truth:

```python
from adaptive_resource_lab import ContextualQueueAwareUCBPolicy

python_policy = ContextualQueueAwareUCBPolicy()
native_policy = ContextualQueueAwareUCBPolicy(backend="native")
```

C++ receives only five temporary inputs for one workload class: mean service
times, observation counts, outstanding counts, total observations, and
`alpha`. It returns the winning sequence index and retains no state. Python
continues to own cold starts, visible load, delayed feedback, running means,
selection bookkeeping, resets, metrics, and experiments.

The public native function validates arbitrary sequence inputs. The policy
uses a private prepared-list entry point only after Python has established the
same invariants. Both paths use `double`, the same arithmetic order and
`1e-9` floor, a full candidate scan, and strict-less-than winner replacement
to preserve Python's first-index tie-break.

## Tests and repository map

The suite covers domain validation, FIFO behavior, delayed feedback,
event-driven/reference equivalence, policy/reference equivalence,
Python/native parity, deterministic multiprocessing, run atomicity, comparison
pairing, and exact hashes for all six canonical scientific CSVs.

```text
src/adaptive_resource_lab/
├── simulator.py          event ordering and trial simulation
├── server.py             mutable capacity-one FIFO state
├── policies.py           routing and learning algorithms
├── runner.py             serial/process trial orchestration
├── run_artifacts.py      atomic publication and provenance
├── comparison.py         read-only completed-run comparison
├── benchmark.py          worker and resource-pool measurements
├── profile_run.py        focused cProfile workflow
├── native.py             optional Python/C++ boundary
└── native/selection.cpp  stateless exact scoring kernel

configs/                  validated run selections
experiments/              canonical script entry points
tests/                    behavioral and regression tests
results/                  canonical scientific outputs and plots
docs/project_walkthrough.md
```

## Limitations

- Workloads, service times, and failures are synthetic.
- Servers are capacity-one FIFO resources.
- Most learning policies optimize service time rather than total latency,
  cost, or reliability.
- Contextual queue prediction treats outstanding mixed-class work as if it
  matched the request currently being routed.
- Exact candidate selection still scales linearly with server count.
- Native acceleration is optional and is most useful for larger pools; Python
  still gathers current visible load at every native call.
- Trial parallelism is local process-based execution, not distributed or cloud
  infrastructure.

For the full model, policy formulas, determinism contracts, scaling
investigation, and architecture decisions, read
[the project walkthrough](docs/project_walkthrough.md).
