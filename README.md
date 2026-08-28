# Adaptive Routing Simulator

**Stack:** Python, C++17, pybind11, Matplotlib

Adaptive Routing Simulator is a deterministic simulator for one one scheduling problem:
- "Where should a request go when resource performance is unknown, congestion matters, and feedback arrives late?"

I compare fixed routing rules with online learning policies across stationary, changing, and heterogeneous workloads. Python implements the simulator and learning algorithms, while an optional C++ extension accelerates the candidate-scoring loop used by the most expensive policy.

A motivating example is GPU inference routing. A cluster may contain different generations, memory capacities, and resident models, so the best resource depends on both the request and the queues already forming. The router can observe current load, but it only learns the true service time after a request completes.

For a non-technical example, consider TSA screening lines. It has similar properties (though more randomness).

## Architecture

```text
           experiment / config
                  |
                  v
              Runner
                  |
          parallel trials
                  |
                  v
             Simulator
            /         \
       Servers       Policy
                       |
                 optional C++17
                 scoring kernel
                  |
                  v
          metrics and plots
```

Each server is modeled as a capacity-one FIFO queue. A request's total latency is its queueing delay plus sampled service time.

Policies can observe current congestion but not the hidden service-time distributions. Learning policies receive feedback only after requests complete, so decisions must be made using delayed information.

The simulator is event-driven: completion events are processed from a heap rather than repeatedly scanning every server for finished work.

## Policies

| Policy | Idea |
| --- | --- |
| Random | Choose a server uniformly |
| Round Robin | Cycle through servers |
| Least Loaded | Choose the server with the smallest visible queue |
| Epsilon Greedy | Usually choose the best learned server, but occasionally explore |
| UCB | Balance estimated performance with uncertainty |
| Sliding-Window UCB | Estimate performance using only recent outcomes |
| Queue-Aware UCB | Combine learned service time with current congestion |
| Contextual Queue-Aware UCB | Learn separate estimates for SMALL, MEDIUM, and LARGE requests |

All experiments are deterministic for a fixed seed, including arrivals, policy exploration, tie-breaking, and delayed feedback.

## Experiments

The main experiments test three settings:

- **Baseline:** three servers with fixed service-time distributions.
- **Regime change:** server performance changes during the run without notifying the policies.
- **Heterogeneous:**  SMALL, MEDIUM, and LARGE requests perform differently across specialized servers.

Each experiment uses 20 seeds.

## Heterogeneous routing
The strongest result came from the heterogeneous workload, where different servers specialize in different request classes.

| Policy | Mean latency | Mean queue delay |
| --- | ---: | ---: |
| Contextual Queue-Aware UCB | **1.202** | **0.501** |
| Least Loaded | 2.176 | 1.145 |
| Queue-Aware UCB | 2.668 | 1.648 |
| Round Robin | 4.778 | 3.763 |

Contextual Queue-Aware UCB learned the specialization while still accounting for live congestions. On average, it routed an average of 159.25 of 200 SMALL requests to the SMALL specialist,
118.20 MEDIUM requests to the MEDIUM specialist, and 152.20 LARGE requests to
the LARGE specialist.

## Congestion and changing performance

The simpler experiments showed two (related) failure modes.

In the stationary baseline, Least Loaded achieved the best mean latency at 3.431, while queue-blind epsilon-greedy and UCB reached 67.551 and 67.858. Both learning policies discovered the fastest server but overloaded it.

After a hidden regime change, Queue-Aware UCB achieved 5.671 post-change mean latency versus 165.129 for ordinary UCB. Current queue information limited the effect of stale historical estimates.

## Scaling the simulator
For larger server pools, the original implementation spent increasing time scanning server state and scoring every routing candidate. I first changed completion tracking to an event-driven heap so only servers with due completions were updated.

Profiling then showed candidate scoring becoming the dominant cost. Because the winning server can depend on learned means, uncertainty, request class, and current queue load, the exact policy still needs to evaluate every candidate.

I moved that stateless scoring loop to C++17 through pybind11. Python remains responsible for simulation state, learning, delayed feedback, metrics, and experiments.

A local 60,000-request stress benchmark showed that the 100-server Python run took about 6.89× as long as the three-server run.

## Run it
Reqs: Python 3.11+
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest -q
```
Run the experiments:
```
python3 experiments/run_baseline.py
python3 experiments/run_regime_change.py
python3 experiments/run_heterogeneous.py
```
Benchmark and profile performance:
```
arl benchmark --preset stress
arl profile --requests 60000 --trials 1 --servers 100
```
Limitations
- workloads and service times are synthetic
- severs are C1 FIFO
- learning policies focus on estimating service time
- Contextual Queue-Aware UCB uses only 3 request classes, not n
- C++ extension accelerates scoring only
- parallelism in the trials is local rather than distributed



