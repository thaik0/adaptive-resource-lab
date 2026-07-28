# Adaptive Resource Lab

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

### Config-driven runs

Canonical experiment scripts remain convenient entry points. JSON configs make
it easy to run a selected policy and seed set without editing Python source:

```bash
arl run configs/heterogeneous.json
# or
python -m adaptive_resource_lab run configs/heterogeneous.json
```

### Parallel config runs

Configured trials are independent, so a run can use multiple processes:

```bash
arl run configs/heterogeneous.json --workers 4
```

`--workers 1` is the default. Worker count is an execution choice, not part of
the JSON schema: it does not change experiment seeds or results. Each process
runs fresh policy and simulator state for one policy/seed trial; completed
trials are sorted back into the configuration's policy and seed order before
aggregation, CSV writing, and plot generation.

For example:

```json
{
  "experiment": "heterogeneous",
  "policies": ["least_loaded", "queue_aware_ucb", "contextual_queue_aware_ucb"],
  "seeds": [0, 1, 2],
  "output_dir": "results/config_runs/heterogeneous_demo"
}
```

Configs select a canonical experiment, policy subset, seed set, and output
directory. They do not redefine servers, workloads, or simulator behavior.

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
