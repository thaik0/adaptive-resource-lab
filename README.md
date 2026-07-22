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
learning policies, and time-based pricing.
