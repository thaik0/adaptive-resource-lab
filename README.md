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
| Sliding-Window UCB | Use UCB over the last 50 completed outcomes. | Adapts sooner, but with noisier estimates. |

## Experiments

The experiments build on the same idea: first compare policies when server
performance is fixed, then see what happens when the environment changes.
Both use 500 deterministic arrivals across 20 trial seeds (`0` through `19`),
with stochastic service and failure draws controlled by each seed.

### Stationary

The three servers have fixed mean service times of 0.8, 1.2, and 1.8. This
shows the difference between learning which server is intrinsically fast and
keeping work spread out enough to avoid queueing delays.

### Hidden regime change

At time 100.0, Server 0 slows from 0.8 to 1.8 while Server 1 speeds up from
1.2 to 0.7. Policies are not told about the change; they can only react to
later completed requests. This tests whether a policy can move away from an
old estimate when conditions shift.

## Selected results

These results describe this heavy-load workload, not a universal ranking.

| Scenario | Policy | Mean latency | What it shows |
| --- | --- | ---: | --- |
| Stationary | Least Loaded | 3.431 | Reacting to queue load keeps delay low. |
| Stationary | UCB | 67.858 | Learning service speed alone can create long queues. |
| Post-change | Least Loaded | 5.171 | Queue awareness stays effective after the change. |
| Post-change | Sliding-Window UCB | 26.875 | Forgetting old observations helps, but it still ignores queues. |

In the stationary run, UCB correctly learned that Server 0 was fastest, but
because it ignored congestion, it sent too much traffic there and built a
large queue. Its mean queue delay was 66.980, compared with 2.300 for Least
Loaded. In the regime-change run, Sliding-Window UCB improved on the
full-history learning policies after Server 0 slowed down, but it still stayed
above Least Loaded for this workload.

## Install and run

From the repository root:

```bash
python3 -m pip install -e ".[dev]"
pytest -q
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

The test suite covers domain validation, queues, delayed feedback, policy
reset and learning behavior, metrics, regime-change timing, deterministic
experiments, CSV schemas, and plots.

## Project structure

```text
src/adaptive_resource_lab/  Simulator, policies, metrics, and experiments
experiments/                Small runnable entry points
tests/                      Behavioral and deterministic regression tests
results/                    Generated plots and CSV artifacts
docs/project_walkthrough.md Detailed model and results guide
```

## Limitations and next steps

The model uses capacity-one FIFO servers, synthetic service-time distributions,
and simplified learning objectives. It is a local simulator, not a cloud
scheduler, and the current learning policies optimize service time rather than
total latency, cost, or reliability together.

Useful next steps would be a config-driven experiment runner, better support
for capacity greater than one, queue models that account for mixed workloads,
and profiling before considering a faster implementation. The project could
also explore more realistic resource data or deployment later.

## Deeper walkthrough

For the detailed model, policy behavior, and complete experiment discussion,
see the [project walkthrough](docs/project_walkthrough.md).
