# Adaptive Resource Lab

Deterministic Python simulator for comparing queue-aware and online-learning
policies that route requests to capacity-one servers.

In the included heavy-load experiments, the queue-aware Least Loaded policy
beats the service-time learning policies on total latency: learning that a
server is intrinsically fast can still overload its queue. See the
[project walkthrough](docs/project_walkthrough.md) for the model, policies,
and interpretation of the results.

## Features

- Capacity-one, first-come, first-served server queues
- Exponentially sampled service times, per-request cost, and failures
- Deterministic request ordering, delayed policy feedback, and seeded trials
- Random, Round Robin, Least Loaded, epsilon-greedy, UCB, and Sliding-Window
  UCB policies
- Stationary and hidden service-time regime-change experiments
- Streaming metrics, stable CSV schemas, and reproducible plots

## Architecture

```text
Request arrivals
      |
      v
Simulator -- refreshes visible ServerState --> RoutingPolicy
      |                                         |
      |                                 server index
      v                                         |
Server FIFO queue <-----------------------------+
      |
      +--> RequestOutcome --> MetricsCollector
      |
      +--> delayed completion feedback --> RoutingPolicy.observe()
```

`ServerConfig` describes immutable server properties. `Server` owns queue and
availability state. `Simulator` applies feedback and environment changes in a
fixed order, while policies see queue state but not hidden service-time means.

## Policies implemented

| Policy | Decision rule | Main tradeoff |
| --- | --- | --- |
| Random | Choose a uniform server index. | Useful neutral baseline; ignores all state. |
| Round Robin | Cycle through indexes. | Balances assignments, not load or speed. |
| Least Loaded | Choose fewest active plus queued requests. | Responds to congestion but ignores speed/cost. |
| Epsilon Greedy | Learn mean service time; explore with epsilon = 0.1. | Can overload the fastest-looking server. |
| UCB | Balance low mean service time against uncertainty. | Queue-blind and slow to forget history. |
| Sliding-Window UCB | UCB over the last 50 completed outcomes. | Adapts sooner, but with noisier estimates. |

## Experiments and selected results

Both experiments run 500 deterministic arrivals across 20 trial seeds (`0`
through `19`), with stochastic service and failure draws controlled by each
seed.

- **Stationary baseline:** server means are 0.8, 1.2, and 1.8. Least Loaded
  has mean latency **3.431**; Random and Round Robin are around **22**;
  epsilon-greedy and UCB are **67.551** and **67.858** because queue delay
  dominates after they favor Server 0.
- **Regime change:** at time 100.0, Server 0 slows from 0.8 to 1.8 and Server
  1 speeds up from 1.2 to 0.7 without notifying policies. Least Loaded has
  post-change mean latency **5.171**. Sliding-Window UCB improves on the
  historical learning policies, but its **26.875** post-change mean remains
  above the queue-aware policy for this workload.

The generated CSVs contain one row per policy/trial plus per-policy means and
sample standard deviations. Trial-level p95 values are averaged; they are not
pooled into one percentile. The regime-change results and plots are tracked as
reference artifacts; baseline output is reproducible locally and ignored by
Git.

## Install and run

Install the project from the repository root, then run either experiment:

```bash
python3 -m pip install -e ".[dev]"
python3 experiments/run_baseline.py
python3 experiments/run_regime_change.py
```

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

```bash
pytest -q
```

The tests cover domain validation, queues, delayed feedback, policy reset and
learning behavior, metrics, regime-change timing, deterministic experiments,
CSV schemas, and plots.

## Repository structure

```text
src/adaptive_resource_lab/  Simulator, policies, metrics, and experiments
experiments/                Small runnable entry points
tests/                      Behavioral and deterministic regression tests
results/                    Generated plots and CSV artifacts
docs/project_walkthrough.md Detailed model and results guide
```

## Limitations and future extensions

The model intentionally has simplified requests, capacity-one FIFO servers,
synthetic service-time distributions, and queue-blind learning objectives. It
is not a cloud deployment and does not claim that one policy is universally
best. A next research step could add capacity greater than one and evaluate an
objective that balances queue delay, service time, cost, and reliability.
