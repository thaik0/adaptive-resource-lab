# adaptive-resource-lab
# Adaptive Resource Lab

This package contains a small, deterministic simulator for routing requests to
capacity-one servers. It models each server with an availability timestamp and
visible queue state: the first unfinished request is active and later unfinished
requests are queued. Requests assigned before a server is available wait, while
requests assigned after it start immediately.

`Simulator` accepts `ServerConfig` objects (or existing `Server` objects, whose
configurations are copied), a routing policy, and an optional random seed. It
resets its servers, random generator, and built-in policy state at the start of
every `run`, so reuse with the same inputs is deterministic.

`LeastLoadedPolicy` routes to the server with the fewest unfinished requests
(active plus queued), breaking ties by the lowest server index. It deliberately
does not estimate latency from future service times.

```python
from adaptive_resource_lab import (
    RandomPolicy,
    Request,
    ServerConfig,
    Simulator,
)

simulator = Simulator(
    [
        ServerConfig(0, mean_service_time=1.0, cost_per_request=0.05,
                     failure_probability=0.01),
    ],
    policy=RandomPolicy(),
    seed=7,
)
outcomes = simulator.run([Request(request_id=0, arrival_time=0.0)])
```

The current scope deliberately excludes event queues, multi-capacity servers,
learning policies beyond the first epsilon-greedy policy, and time-based
pricing.

## Baseline routing experiment

The first reproducible experiment asks: **How do simple routing policies
compare when servers differ in speed, cost, and failure probability?** It
compares `RandomPolicy`, `RoundRobinPolicy`, `LeastLoadedPolicy`, and
`EpsilonGreedyPolicy` over 20 independent trials, using seeds `0` through
`19`. The epsilon-greedy policy uses ε = 0.1 and learns only each server's
observed mean service time after requests complete. It deliberately ignores
queue state, so learning that a server is fast can overload it and increase
queue delay.

The canonical scenario has three capacity-one servers:

| Server | Description | Mean service time | Cost per request | Failure probability |
| --- | --- | ---: | ---: | ---: |
| 0 | Fast but expensive | 0.8 | 0.05 | 0.01 |
| 1 | Balanced | 1.2 | 0.025 | 0.02 |
| 2 | Slow but cheap | 1.8 | 0.01 | 0.03 |

Each trial routes 500 requests. Request `i` has ID `i`, arrival time
`i * 0.4`, size `1.0`, priority `0`, and no SLA. Arrivals are intentionally
deterministic for this first experiment so the comparison is easier to
interpret; service times and failures remain stochastic, controlled by each
trial's seed.

Install the project dependencies, then run the experiment from the repository
root:

```bash
python3 -m pip install -e ".[dev]"
python3 experiments/run_baseline.py
```

The script prints a compact summary and writes these generated files under
`results/baseline/`:

- `trial_metrics.csv` — one record for every policy and trial
- `summary_metrics.csv` — per-policy means and sample standard deviations
- `mean_latency.png`
- `p95_latency.png`
- `mean_queue_delay.png`
- `mean_cost.png`
- `server_usage.png`

The summary averages the p95 result calculated separately in each trial; it
does not pool all request latencies into one percentile. These results are a
baseline for future learning-policy work, not evidence that one policy is
universally best.
