# Adaptive Resource Lab walkthrough

## Project in one paragraph

Adaptive Resource Lab is a small, deterministic simulator for a systems
decision: when a request arrives, which constrained resource should receive
it? It routes work to capacity-one servers with different service speeds,
costs, and failure probabilities. The project is interesting because choosing
the locally fast-looking server can build a long queue, and a learning policy
does not see a decision's result until the request completes. It compares
simple routing rules in a stable environment and after a hidden service-time
regime change.

## Main components

- `Request` holds information present at arrival: an ID, arrival time, and
  optional size, priority, and SLA fields. The current policies do not use
  priority or SLA.
- `ServerConfig` is immutable server configuration: ID, mean service time,
  cost per request, failure probability, and capacity. The simulator currently
  accepts capacity `1` only.
- `ServerState` is the policy-visible snapshot: active work, queued work, and
  completion/failure counters. It does not reveal the hidden service-time mean.
- `RequestOutcome` records actual start, queue delay, sampled service time,
  completion, cost, and success. Its `start_time` is when service begins, not
  when the request arrived.
- `Server` owns one FIFO queue and samples service time and success for new
  assignments.
- `Simulator` orders arrivals, delivers delayed feedback, applies hidden
  environment changes, refreshes visible queues, and calls a routing policy.
- Routing policies choose a server index from visible server state. Learning
  policies update only from completed `RequestOutcome` values.
- `MetricsCollector` records streaming outcomes and produces latency, queue,
  service-time, cost, failure, and server-use summaries.
- Experiment modules construct two fixed scenarios, repeat deterministic
  trials, aggregate metrics, and write CSVs. `plotting.py` only turns those
  summaries into PNG charts.

## One request end to end

For each request, the simulator:

1. Receives the request at its `arrival_time`.
2. Delivers outcomes that completed at or before that time to the policy.
3. Applies due hidden service-time changes.
4. Refreshes every server's visible queue state.
5. Asks the policy to select a server.
6. Samples the request's service time and success result.
7. Calculates queue delay, start time, and completion time.
8. Records the outcome in a supplied metrics collector.
9. Holds policy feedback until the request completes.

For example, suppose a request arrives at time `2.0`, its chosen server is
busy until `3.5`, and its sampled service time is `1.2`. It starts at `3.5`,
waits `1.5`, completes at `4.7`, and has total latency `2.7`. Metrics can
record the outcome immediately, but the learning policy receives the `1.2`
service-time observation only at time `4.7` (or just before a later arrival at
or after `4.7`).

## Queueing model

For a capacity-one first-come, first-served server:

```text
start time = max(arrival time, server next-available time)
queue delay = start time - arrival time
completion time = start time + service time
total latency = queue delay + service time
```

Each server keeps one availability timestamp, so an assignment follows work
already sent to that server. There is no event queue, priority queue,
preemption, cancellation, batching, or parallel work on a server. This is easy
to inspect, but is not a complete production-cluster model.

## Policies

All policies receive the request, ordered server list, and deterministic random
generator when needed. They may inspect `ServerState`, but never the hidden
service-time mean.

| Policy | Information and rule | Strength | Limitation |
| --- | --- | --- | --- |
| Random | Uniformly samples a server index. | Simple neutral baseline. | Ignores queues, history, cost, and reliability. |
| Round Robin | Cycles through server indexes. | Balances assignment counts over complete cycles. | Ignores queues and server differences. |
| Least Loaded | Chooses the lowest-indexed server with the fewest active plus queued requests. | Reacts directly to congestion. | Does not estimate speed, cost, or failure probability. |
| Epsilon Greedy | Learns mean service time; explores uniformly with `epsilon=0.1`, otherwise chooses the smallest mean. | Simple exploitation with continued exploration. | Queue-blind and based on full history. |
| UCB | Maximizes an optimistic service-time score using an uncertainty bonus. | Deliberately explores less-observed servers. | Queue-blind and slow to forget old observations. |
| Sliding-Window UCB | Uses UCB over the most recent 50 completed outcomes globally. | Can forget stale observations. | Noisier estimates and still queue-blind. |

Learning policies optimize service time rather than total latency. Service time
is the intrinsic duration sampled after assigning work. Total latency also
includes queue delay, which is partly caused by earlier routing choices. This
makes the learning target interpretable, but explains why learning the fastest
server can make total latency worse.

### Epsilon-greedy update

For a completed outcome, epsilon-greedy updates a running mean without storing
every old sample:

```text
new mean = old mean + (service time - old mean) / new observation count
```

Before a server has an observed completion, it chooses the first unobserved
server in list order. Since feedback is delayed, an initial burst can assign
more than one request before the first completion arrives. After each server
has an observation, it explores with probability `0.1`; otherwise it chooses
the smallest estimated mean service time.

### UCB score

UCB represents smaller service time as larger reward and chooses the largest
score:

```text
-estimated mean service time
+ alpha * sqrt(2 * log(total observations) / server observations)
```

The second term is an uncertainty bonus: fewer completed observations mean a
larger bonus. UCB first assigns every server once in index order; while all
initial assignments are still awaiting feedback, it deterministically chooses
the least-assigned index. The experiments use `alpha=1.0`.

Sliding-Window UCB uses that same score from one completion-ordered global
window of 50 outcomes. A new outcome in a full window evicts the globally
oldest outcome, even if it came from another server. Pending-assignment counts
stop a server from being treated as unobserved while fresh feedback is pending.

## Delayed feedback

A policy cannot learn a request's service time when it assigns that request:
the duration is unknown until service finishes. The simulator delivers feedback
in completion-time order before the next arrival at or after the completion,
then flushes any remaining feedback after the workload ends. During a burst,
a policy can therefore make several decisions before seeing any outcome.

## Stationary experiment

The stationary experiment has three capacity-one servers:

| Server | Description | Mean service time | Cost/request | Failure probability |
| --- | --- | ---: | ---: | ---: |
| 0 | Fast but expensive | 0.8 | 0.050 | 0.01 |
| 1 | Balanced | 1.2 | 0.025 | 0.02 |
| 2 | Slow but cheap | 1.8 | 0.010 | 0.03 |

Each of 20 trials uses one seed from `0` through `19`. Every policy receives
the same deterministic workload of 500 requests: request `i` arrives at
`i * 0.4`, with size `1.0`, priority `0`, and no SLA. Service times and
failures are stochastic but reproducible from the seed. Metrics include mean
latency, nearest-rank p95 latency, mean queue delay, service time, failure
rate, cost, and server use. The summary reports means and sample standard
deviations across trials; p95 is calculated per trial before averaging.

This tests how balancing and service-time learning behave when the server
environment stays fixed but queues matter.

## Regime-change experiment

The nonstationary experiment starts with the same servers, arrivals, policies,
and seeds. At time `100.0`, immediately before routing the request arriving at
that time, hidden service-time means change:

| Server | Before | At time 100.0 and after |
| --- | ---: | ---: |
| 0 | 0.8 | 1.8 |
| 1 | 1.2 | 0.7 |
| 2 | 1.8 | 1.8 |

Policies are not notified. They learn only from later completed outcomes, and
already assigned work keeps its initially sampled service time. Pre-change
metrics cover arrivals before `100.0`; the arrival exactly at `100.0` is
post-change. Post-change metrics describe requests assigned in the new
environment, not merely outcomes that happen to complete after that time.

Full-history epsilon-greedy and UCB may adapt slowly because their estimates
include data from when Server 0 was fastest. Sliding-Window UCB tests whether
forgetting old outcomes improves response.

## Key findings

The generated summaries describe this workload, not a universal ranking. In
the stationary 20-trial run, Least Loaded has the smallest mean latency
(`3.431`) and mean trial-level p95 latency (`8.913`). Random and Round Robin
are around `22`; Sliding-Window UCB is `23.165`; and queue-blind full-history
learning is much higher: epsilon-greedy `67.551` and UCB `67.858`. Their mean
queue delays are about `66.7` and `67.0` after concentrating assignments on
Server 0.

In the regime-change run, Least Loaded remains lowest overall (`4.128`) and
post-change (`5.171`) mean latency. Epsilon-greedy and UCB retain a preference
for now-slow Server 0: on average they send `216.55` and `185.10` post-change
requests to it, versus `24.45` and `60.30` to now-fast Server 1. Their
post-change mean latencies are `194.386` and `165.129`. Sliding-Window UCB
sends more work to Server 1 (`163.00`) and reaches `26.875` post-change mean
latency, but remains above Least Loaded (`5.171`) under this heavy load.

## Limitations

- Requests are simplified; priority and SLA do not currently affect routing.
- Servers have capacity one and a FIFO queue.
- Learning objectives are queue-blind service-time objectives, not total
  latency or cost/reliability tradeoffs.
- Service times and failures use synthetic distributions.
- This is a simulator, not a cloud deployment; it has no real APIs, database,
  resource manager, or production telemetry.
- No result claims that a policy is universally best; workloads and objectives
  can change the ranking.

## Interview explanation

This project simulates request routing across small, heterogeneous servers. A
server can be fast but expensive or slow but cheap, and each processes only one
request at a time. The architecture separates domain data, the FIFO server
model, policies, a simulator that handles delayed feedback, streaming metrics,
and reproducible experiments. I compare random, round-robin, queue-aware
least-loaded, epsilon-greedy, UCB, and sliding-window UCB policies. The most
interesting result is that policies can learn the fastest intrinsic server yet
have poor total latency because they build a queue there. The engineering
challenge was making arrival order, completion feedback, queue refreshes, and
service-time changes deterministic. A possible next extension is capacity
greater than one with an objective that balances queue delay and service time.

## Questions the student should be able to answer

- [ ] Why is Least Loaded better in the current heavy-load scenario?
- [ ] Why did epsilon-greedy learn a fast server but still perform poorly?
- [ ] How does UCB exploration differ from epsilon-greedy exploration?
- [ ] Why does delayed feedback matter during an initial burst of requests?
- [ ] Why do regime changes hurt historical averages?
- [ ] What does the sliding window change in the current implementation?
- [ ] Why run multiple trials instead of reporting a single seed?
- [ ] What guarantees reproducibility in the simulator and experiments?
- [ ] What would need to change to support capacity greater than one?
