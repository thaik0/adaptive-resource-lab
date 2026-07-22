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
Thompson sampling, and time-based pricing.

## Baseline routing experiment

The first reproducible experiment asks: **How do simple routing policies
compare when servers differ in speed, cost, and failure probability?** It
compares `RandomPolicy`, `RoundRobinPolicy`, `LeastLoadedPolicy`,
`EpsilonGreedyPolicy`, `UCBPolicy`, and `SlidingWindowUCBPolicy` over 20
independent trials, using seeds `0` through `19`.

The epsilon-greedy policy uses ε = 0.1 and learns only each server's observed
mean service time after requests complete. It deliberately ignores queue
state, so learning that a server is fast can overload it and increase queue
delay.

`UCBPolicy(alpha=1.0)` learns the same mean service time, but explores using
uncertainty rather than a fixed random probability. Because service time is a
quantity to minimize, it treats reward as `-service_time` and selects the
largest score:

```text
-estimated_mean_service_time
+ alpha * sqrt(2.0 * log(total_observations) / server_observations)
```

The uncertainty bonus is larger for servers with fewer completed observations.
Feedback arrives only when a request completes, so UCB first assigns one
request to every server in sequence; this practical cold-start rule avoids
repeatedly choosing Server 0 during an initial burst. UCB remains intentionally
queue-blind: it does not use queue length or latency. It may therefore still
overload a fast server, even though its exploration behavior differs from
epsilon-greedy.

`SlidingWindowUCBPolicy(alpha=1.0, window_size=50)` uses the same UCB score,
but estimates each server only from one global window of the 50 most recent
completed outcomes. The window is ordered by completion-feedback delivery, not
assignment, and each new observation evicts the globally oldest one. A smaller
window forgets outdated behavior sooner, but produces noisier estimates. Like
standard UCB, it is intentionally queue-blind and can overload the resource it
currently believes is fastest. The stationary baseline therefore tests the
cost of forgetting old observations.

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

## Nonstationary service-time experiment

The separate nonstationary experiment uses the same three initial server
configurations, arrivals, six policies, and 20 trial seeds as the baseline.
It changes only hidden simulated service-time means at time `100.0`, just
before routing the request that arrives at that time:

| Server | Initial mean service time | Mean service time at time 100.0 |
| --- | ---: | ---: |
| 0 | 0.8 | 1.8 |
| 1 | 1.2 | 0.7 |
| 2 | 1.8 | 1.8 (unchanged) |

The comparison includes `RandomPolicy`, `RoundRobinPolicy`,
`LeastLoadedPolicy`, `EpsilonGreedyPolicy(epsilon=0.1)`, and
`UCBPolicy(alpha=1.0)`, plus `SlidingWindowUCBPolicy(alpha=1.0,
window_size=50)`. Policies are not told when the environment changes; they can
learn about it only from completed request outcomes. In particular, the
historical-average ε-greedy and UCB policies may adapt slowly because they do
not forget their earlier observations. The sliding-window policy tests whether
forgetting lets UCB adapt more quickly. Costs and failure probabilities stay
fixed so the experiment isolates the effect of changing latency.

Run it from the repository root:

```bash
python3 experiments/run_regime_change.py
```

It prints an overall/pre-change/post-change comparison and writes these files
under `results/regime_change/`:

- `trial_metrics.csv`
- `summary_metrics.csv`
- `overall_mean_latency.png`
- `post_change_mean_latency.png`
- `post_change_queue_delay.png`
- `server_usage_by_phase.png`
