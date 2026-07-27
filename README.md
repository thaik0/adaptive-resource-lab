# Adaptive Resource Lab

Deterministic Python simulator for comparing queue-aware and online-learning
policies that route requests to capacity-one servers.

The included heavy-load experiments show why service-time learning alone can
overload a fast server's queue. Queue-Aware UCB combines completed
service-time feedback, UCB uncertainty, and the queue state visible at
assignment time. Contextual Queue-Aware UCB additionally learns which server
is fast for each observable workload class. See the [project walkthrough](docs/project_walkthrough.md)
for the model, policies, and interpretation of the results.

## Features

- Capacity-one, first-come, first-served server queues
- Exponentially sampled service times, per-request cost, and failures
- Deterministic request ordering, delayed policy feedback, and seeded trials
- Random, Round Robin, Least Loaded, epsilon-greedy, UCB, Queue-Aware UCB,
  Contextual Queue-Aware UCB, and Sliding-Window UCB policies
- Stationary, hidden regime-change, and heterogeneous-workload experiments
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
| Queue-Aware UCB | Minimize queue-adjusted optimistic service-time latency. | Uses speed and congestion; heuristic assumes capacity-one FIFO queues. |
| Contextual Queue-Aware UCB | Minimize a queue-adjusted optimistic estimate for the request's workload class. | Learns specialization but approximates mixed-class queues. |
| Sliding-Window UCB | UCB over the last 50 completed outcomes. | Adapts sooner, but with noisier estimates. |

Queue-Aware UCB learns only completed `service_time` values, like UCB. At a
decision it calculates an optimistic service-time estimate by subtracting the
UCB uncertainty bonus, clamps it positive, and uses:

```text
(outstanding requests + 1) × optimistic estimated service time
```

This is a project-specific queue-aware heuristic rather than a canonical
textbook UCB algorithm. It assumes capacity-one FIFO servers and requests of
roughly comparable size. Least Loaded sees congestion without learning speed;
standard UCB learns speed without seeing congestion; Queue-Aware UCB uses both.

### Contextual Queue-Aware UCB

The contextual policy keeps the progression deliberately simple:

```text
UCB
→ learns server quality

Queue-Aware UCB
→ learns server quality + observes congestion

Contextual Queue-Aware UCB
→ learns server quality by workload class + observes congestion
```

Instead of one estimate per server, it learns:

```python
mean_service_time[(server_id, workload_class)]
```

For the current request class, it calculates the UCB uncertainty bonus from
completed observations of that class only, subtracts it from the contextual
mean (clamped at `1e-9`), and minimizes:

```text
(outstanding requests + 1)
×
optimistic contextual service-time estimate
```

This remains a project-specific heuristic, not a claim of theoretical
optimality. A FIFO queue can contain SMALL, MEDIUM, and LARGE jobs, but this
formula treats the outstanding jobs as though they have service behavior like
the current request. Tracking full queue composition is intentionally left for
a future milestone.

## Heterogeneous workloads

The stationary and regime-change experiments treat requests as effectively
homogeneous: one server can be intrinsically faster than another. The separate
heterogeneous experiment instead makes the observable request class part of the
environment. Requests are `SMALL`, `MEDIUM`, or `LARGE`, while each server has
a hidden class-specific mean service time:

```text
            SMALL   MEDIUM   LARGE
Server 0     0.45    1.00     2.20
Server 1     0.90    0.65     1.10
Server 2     1.60    1.00     0.55
```

Server 0 specializes in SMALL work, Server 1 in MEDIUM work, and Server 2 in
LARGE work, so no server is best for every request. The canonical workload has
600 requests—exactly 200 of each class—with `size=1.0`. Its class sequence is
shuffled once by a dedicated deterministic RNG with seed `2026`, rather than
repeated in class order, to avoid accidental alignment with Round Robin. The
same resulting request sequence is used by every policy and every simulator
trial.

The original policies receive `request.workload_class` but intentionally
ignore it. Their learning policies still store one service-time estimate per
server, not a separate estimate per `(server, workload_class)`. The
heterogeneous experiment adds Contextual Queue-Aware UCB specifically to
compare that global-learning limitation against categorical contextual
learning under the same queue pressure. `Request.size` remains available for
compatibility and scales the selected mean as it did in earlier experiments.

## Experiments and selected results

The stationary and regime-change experiments run 500 deterministic arrivals
across 20 trial seeds (`0`
through `19`), with stochastic service and failure draws controlled by each
seed.

- **Stationary baseline:** server means are 0.8, 1.2, and 1.8. Least Loaded
  has mean latency **3.431**; Random and Round Robin are around **22**;
  epsilon-greedy and UCB are **67.551** and **67.858** because queue delay
  dominates after they favor Server 0. Queue-Aware UCB lowers that mean latency
  to **4.356** by spreading work when its fast-server queue grows, though it
  does not beat Least Loaded in this workload.
- **Regime change:** at time 100.0, Server 0 slows from 0.8 to 1.8 and Server
  1 speeds up from 1.2 to 0.7 without notifying policies. Least Loaded has
  post-change mean latency **5.171**. Sliding-Window UCB improves on the
  historical learning policies, but its **26.875** post-change mean remains
  above Least Loaded. Queue-Aware UCB reaches **5.671** despite using the same
  full-history estimator as UCB, showing that visible congestion can offset a
  stale speed estimate before it fully adapts.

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
python3 experiments/run_heterogeneous.py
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
best. Contextual Queue-Aware UCB also approximates mixed-class FIFO queues by
using the current request's contextual estimate for all outstanding work. A
next research step could model queue composition, or balance queue delay,
service time, cost, and reliability.
