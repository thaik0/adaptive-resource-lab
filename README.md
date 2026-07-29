# Adaptive Resource Lab
Please be aware that this readme is outdated because I started a second phase
of this project. I will update it soon.

Adaptive Resource Lab is a deterministic Python simulator for studying how
routing policies choose among compute resources with unknown or changing
performance. It routes requests to capacity-one servers and compares simple
load-balancing rules with policies that learn from completed requests.

## Why I built it

The question behind the project is simple: how should a scheduler choose
between resources when it does not know exactly how they will perform and
conditions can change? A server that looks fastest on its own can still be a
bad choice if sending more work there creates a long queue.

## How it works

```text
Requests
   |
   v
Simulator --> Routing policy --> Servers and FIFO queues
   |                                      |
   +----------> Outcomes -----------------+
                    |
                    v
             Metrics and experiments
```

Each server handles one request at a time in first-come, first-served order.
The simulator samples stochastic service times, costs, and failures. Policies
can see the current queue state, but learning policies receive a request's
service-time result only after it completes. Fixed request ordering and seeded
trials make the comparisons reproducible.

Server load advances through scheduled completion events, so a routing decision
processes only completions that have become visible rather than polling every
server on every arrival.

## Policies implemented

| Policy | Decision rule | Main tradeoff |
| --- | --- | --- |
| Random | Choose a uniform server index. | Useful neutral baseline; ignores all state. |
| Round Robin | Cycle through indexes. | Balances assignments, not load or speed. |
| Least Loaded | Choose the fewest active plus queued requests. | Responds to congestion but ignores speed, cost, and reliability. |
| Epsilon Greedy | Learn mean service time; explore with epsilon = 0.1. | Can overload the fastest-looking server. |
| UCB | Balance low mean service time against uncertainty. | Queue-blind and slow to forget history. |
| Queue-Aware UCB | Estimate service time while accounting for visible outstanding work. | Uses a capacity-one FIFO heuristic. |
| Sliding-Window UCB | Use UCB over the last 50 completed outcomes. | Adapts sooner, but with noisier estimates. |
| Contextual Queue-Aware UCB | Estimate queue-adjusted service time by workload class. | Used only for the heterogeneous workload experiment. |

## Experiments

The canonical experiments use deterministic arrivals and 20 trial seeds
(`0` through `19`), with stochastic service and failure draws controlled by
each seed.

- **Baseline:** three homogeneous servers with fixed mean service times of
  0.8, 1.2, and 1.8.
- **Regime change:** the same three servers, with Server 0 slowing and Server
  1 speeding up at time 100.0 without notifying policies.
- **Heterogeneous:** balanced, shuffled SMALL / MEDIUM / LARGE requests with
  class-specific specialist server profiles.

The generated CSVs contain one row per policy/trial plus per-policy means and
sample standard deviations. Trial-level p95 values are averaged; they are not
pooled into one percentile.

## Install and run

From the repository root:

```bash
python3 -m pip install -e ".[dev]"
pytest -q
python3 experiments/run_baseline.py
python3 experiments/run_regime_change.py
python3 experiments/run_heterogeneous.py
```

The normal editable install also attempts to build one small optional C++17
extension through `pybind11`. It accelerates only Contextual Queue-Aware UCB's
normal-path numeric candidate scan; the default policy backend remains Python.
No manual compiler command is needed. A C++17 compiler is required to use the
optional `backend="native"`; if that extension is unavailable, ordinary
pure-Python policies and experiments remain usable and an explicit native
request raises a clear error.

### Config-driven runs

Canonical experiment scripts remain convenient entry points. JSON configs make
it easy to run a selected policy and seed set without editing Python source:

```bash
arl run configs/heterogeneous.json
# or
python -m adaptive_resource_lab run configs/heterogeneous.json
```

For config-driven execution, `output_dir` is the parent directory for
self-contained run artifacts, rather than a directory whose contents are
overwritten. Each successful invocation creates one new immutable-looking run
directory:

```text
runs/
└── 20260728T183012Z_heterogeneous_7fa21c3d/
    ├── config.json
    ├── metadata.json
    ├── trial_metrics.csv
    ├── summary_metrics.csv
    └── plots/
        ├── overall_mean_latency.png
        ├── latency_by_workload.png
        └── routing_by_workload.png
```

`config.json` is a normalized snapshot of the validated settings that were
executed. `metadata.json` records concise provenance such as the code revision,
worker count, run time, and UTC timestamps. The runner creates these artifacts
in a temporary sibling directory and publishes the final directory only after
trials, CSVs, plots, and metadata all succeed, so a failed run does not look
like a completed one.

### Parallel config runs

Configured trials are independent, so a run can use multiple processes:

```bash
arl run configs/heterogeneous.json --workers 4
```

`--workers 1` is the default. Worker count is an execution choice, not part of
the JSON schema: it does not change experiment seeds or results. Each process
runs fresh policy and simulator state for one policy/seed trial; completed
trials are sorted back into the configuration's policy and seed order before
aggregation, CSV writing, and plot generation. Those parent-side artifacts are
published as one run directory only after every step completes.

For example:

```json
{
  "experiment": "heterogeneous",
  "policies": ["least_loaded", "queue_aware_ucb", "contextual_queue_aware_ucb"],
  "seeds": [0, 1, 2],
  "output_dir": "runs"
}
```

Configs select a canonical experiment, policy subset, seed set, and output
parent. They do not redefine servers, workloads, or simulator behavior.

### Compare completed runs

Compare two completed config-driven runs without modifying either historical
directory:

```bash
arl compare runs/<run-a> runs/<run-b>
# or
python -m adaptive_resource_lab compare runs/<run-a> runs/<run-b>
```

The report shows shared and unique policies, summary-metric changes, seed
overlap, provenance warnings, and paired trial deltas for shared policy / seed
combinations. Different Git revisions or Python versions are warnings;
different experiment families are rejected. Shared seeds make direct paired
comparisons possible, but the tool does not perform statistical significance
testing.

### Performance benchmark

The benchmark scales the same heterogeneous simulation across larger request
counts and different worker counts to measure where multiprocessing starts
paying off. It uses Contextual Queue-Aware UCB as one representative
queue-aware learning policy and measures trial execution/collection only, not
normal aggregation, CSV artifacts, or plots.

```bash
arl benchmark --preset quick
arl benchmark --preset full
arl benchmark --preset stress
# or
python -m adaptive_resource_lab benchmark --preset quick
```

`quick` runs 8 trials at 600 and 6,000 requests with 1, 2, and 4 workers.
`full` runs 20 trials at 600, 6,000, and 60,000 requests with those same
worker counts and three timing repetitions. The table reports mean and minimum
runtime, requests/second, speedup (`serial time / parallel time`), and parallel
efficiency (`speedup / worker count`). Throughput, speedup, and efficiency use
the minimum of each repetition set to reduce the effect of short system
interruptions. Measurements overwrite
`benchmarks/results/benchmark_results.csv`, which is ignored by Git.

Benchmark numbers depend on the machine and current system load; they are
evidence for future profiling, not universal performance claims.

`stress` is a separate serial scaling measurement: it runs 10 fixed-seed
Contextual Queue-Aware UCB trials at 6,000 and 60,000 requests, with 3, 10,
30, and 100 deterministic heterogeneous servers and three timing repetitions.
The workload remains balanced across SMALL / MEDIUM / LARGE requests; only the
resource-pool size changes. Its compact table reports per-request time,
requests/second, and each server count's minimum-time slowdown relative to the
three-server row for the same request count. Results overwrite the ignored
`benchmarks/results/stress_results.csv`; they are not merged into scientific
experiment outputs.

### Serial profiling

Use the focused profiling command to find where the large serial heterogeneous
simulation spends its time before making performance changes:

```bash
arl profile
# or
python -m adaptive_resource_lab profile
```

It profiles 20 deterministic one-worker trials of 60,000 balanced requests
with Contextual Queue-Aware UCB. The timed region covers task construction,
serial trial execution, and ordered result collection; it excludes normal
experiment CSVs, plots, and console formatting. Smaller focused runs are
available when checking the workflow:

```bash
arl profile --requests 600 --trials 2
# inspect candidate scoring with a larger generated pool
arl profile --requests 60000 --trials 1 --servers 100
```

Raw `cProfile` data and a readable `pstats` summary are written to the ignored
local `profiles/` directory. Profile results are machine-dependent and are
intended to guide later investigation, not to establish a fixed ranking.

### Optional native scoring kernel

Phase IV adds a deliberately narrow, opt-in C++ implementation of the exact
Contextual Queue-Aware UCB full scan. Python still owns the simulator, policy
state, delayed feedback, metrics, and experiments. The native path borrows the
current workload class's stable Python mean/count rows and refreshes a reusable
Python-owned visible-load buffer before calling the stateless kernel. It
receives a sequence index and completes all bookkeeping in Python. The
extension validates direct public calls safely; the policy uses an internal
prepared-input path after its existing normal-path checks.

The default remains `backend="python"`. `backend="native"` is an explicit
measurement and parity path rather than a silent change to canonical runs.
Native-specific measurement helpers live in
`adaptive_resource_lab.native_benchmark`: `run_kernel_benchmark()` includes
the full Python-call-to-native-return cost,
`run_native_boundary_benchmark()` separates preparation and call components,
and `run_native_stress_benchmark()` compares unchanged serial stress
simulations. Their results are local machine measurements, not canonical
scientific output.

The public package supports direct use as well:

```python
from adaptive_resource_lab import RandomPolicy, Request, ServerConfig, Simulator

simulator = Simulator(
    [
        ServerConfig(
            0,
            mean_service_time=1.0,
            cost_per_request=0.05,
            failure_probability=0.01,
        )
    ],
    policy=RandomPolicy(),
    seed=7,
)
outcomes = simulator.run([Request(request_id=0, arrival_time=0.0)])
```

## Tests

The test suite covers domain validation, queues, delayed feedback, policy
reset and learning behavior, metrics, canonical experiments, CSV schemas,
plots, config validation, and deterministic config-driven runs.

## Project structure

```text
src/adaptive_resource_lab/  Simulator, policies, metrics, experiments, and CLI
configs/                    Example JSON run configurations
experiments/                Canonical runnable entry points
tests/                      Behavioral and deterministic regression tests
results/                    Generated plots and CSV artifacts
runs/                       Ignored self-contained config-driven run artifacts
benchmarks/results/         Local machine-dependent benchmark CSV (ignored)
profiles/                   Local machine-dependent cProfile artifacts (ignored)
docs/project_walkthrough.md Detailed model and results guide
```

## Limitations and next steps

The model uses capacity-one FIFO servers, synthetic service-time distributions,
and simplified learning objectives. It is a local simulator, not a cloud
scheduler. The contextual policy also approximates mixed-class FIFO queues by
using the current request class for outstanding work.

Process-level parallelism only covers independent trials. It is not distributed
execution, and very small configurations can be slower with multiple workers
because process startup has a fixed cost.

## Deeper walkthrough

For the detailed model, policy behavior, and complete experiment discussion,
see the [project walkthrough](docs/project_walkthrough.md).
