# JevServe adaptive scheduler

## Why a scheduler?

Requests differ in state length, candidate count, and reusable history, so they take different amounts of GPU time. Running them strictly in arrival order can leave many short requests waiting behind one expensive request. Always favoring short requests can leave expensive ones waiting indefinitely.

The scheduler chooses which ready request runs next, balancing execution cost and waiting time. Each request contains one state, one question, and its complete candidate set. The GPU executes one whole request at a time using a fixed backend that shares prefixes within requests and reuses history across requests in the same trajectory.

The [real-decision pilot](../reports/real-decision-sharing/README.md) motivates three design choices:

| Observation | Consequence for the scheduler |
|---|---|
| Within-request sharing delivered 2.16 to 2.17× throughput over independent microbatching. | Keep sharing enabled; estimate one common prefix plus candidate-suffix work. |
| Adding historical reuse at 8,192 slots improved throughput another 26.1% to 29.5%. | Subtract reusable prefix computation from estimated work. |
| Raising retention from 4,096 to 8,192 slots improved throughput 17.6% to 20.5%, but raised peak memory from 8.698 to 10.395 GiB. | Check memory and surviving history together before comparing requests. |

These observations motivate the estimator's inputs. They do not establish its formula, the shortest-service rule, waiting threshold, or LRU eviction policy; those remain heuristics to evaluate.

## What does the scheduler consider?

| Factor | How it affects the decision |
|---|---|
| Dependencies | A trajectory's next request becomes ready only after its predecessor succeeds. |
| Memory | A request is eligible for selection only if its estimated memory fits after permitted history eviction. |
| Request shape | Common-prefix length, candidate count, and maximum candidate-suffix length determine estimated computation. |
| Reusable history | An exact prefix match from the same trajectory reduces estimated computation, provided that history survives eviction. |
| Observed execution time | Successful executions update timing estimates through a moving average, with separate estimates for coarse request-size groups and cache hits or misses. |
| Waiting time | Requests that reach the waiting threshold take priority. |

For each ready request, the scheduler previews eviction of the least recently used histories from other trajectories, then its own history if necessary. It estimates service time using the history that would remain. Only the selected request's eviction plan is applied.

The [predictor](../src/jevserve/jevsched/policy.py) uses common-prefix length **P**, encoded path count **K**, longest candidate-suffix length **L**, and reusable prefix length **H** after eviction. Choice questions have one path per candidate; native Boolean questions have one path producing two probabilities, so K = 1:

```text
Token work     = P − H + K × L
Attention work = [P(P + 1) − H(H + 1)] / 2 + K × L × [P + (L + 1) / 2]
Work units U   = max(1, token work + attention work / 8192)
Predicted time = fixed cost b + rate r × U
```

The prefix is computed once; cached prefix tokens are skipped. Candidate suffixes are padded to the longest suffix, hence `K × L`. The attention term approximates the additional cost of attending over longer sequences.

Initially, `b = 0.001 s` and `r = 0.00001 s/unit`. After a successful request takes time `t`, the rate sample is `max(1e-12, t − b) / U`. The update is `r ← 0.8r + 0.2 × sample`. It updates both a global rate and a group defined by the integer bit lengths of P and K and whether H is positive. Prediction uses the group's rate, falling back to the global rate for unseen groups. Measured service time includes execution, validation, and history publication.

The formula, scale factor, and initial coefficients are **uncalibrated**. They have not been fitted to the pilot timings; online updates alone do not establish prediction accuracy.

Reuse affects priority through predicted service time: skipping cached prefix computation lowers the estimate, making a request more competitive under the shortest-service rule. Reuse has no separate priority and cannot override waiting-time protection. The estimate accounts for the selected request's reuse, but does not price the future recomputation caused by evicting another trajectory's history.

## How is the next request selected?

Whenever the GPU becomes free, the scheduler considers requests that are ready and estimated to fit in memory. It applies these rules in order; the first applicable rule wins:

1. **Waiting threshold:** If any request has waited at least 30 seconds, select the oldest of those requests.
2. **Shortest service:** Otherwise, select the request with the shortest predicted service time.

Arrival time, then admission order, breaks ties. The 30-second waiting threshold is configurable and still needs calibration. Running requests cannot be interrupted, so the threshold does not guarantee a maximum wait. Adaptive selection does not use deadlines.

If no request is estimated to fit, the oldest ready request is rejected and its dependent successors are cancelled. After each execution, the scheduler updates timing estimates on success and recomputes priorities using the current queue and available history.

The [policy and cache-pressure benchmarks](../reports/adaptive-scheduling/20261129-benchmark-performance-01/chunk-13/README.md) are complete. Predictor accuracy and waiting-threshold calibration remain unevaluated; the sharing observations motivate the estimator inputs without establishing the formula.
