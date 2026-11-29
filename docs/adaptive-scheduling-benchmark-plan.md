# Scheduler benchmark plan

Updated 2026-11-29. Scope: **policy comparison and cache pressure only**.
The predictor study, concurrency sweep, and heuristic ablations are excluded.
The original sharing RQ1–RQ4 remain unchanged. This evaluates the Jev scheduler.

## Experiments

| Experiment | Workloads | Comparisons | Measurements |
|---|---|---|---|
| Policy comparison | Short, long, mixed; moderate history budget | FIFO, cache-first, shortest predicted service, adaptive | Throughput, total workload completion time, p50/p95 latency, p95/max queue wait, scheduling overhead |
| Cache pressure | Long and mixed; tight, moderate, generous history budgets | The same four policies at every budget | Historical reuse, lost reusable tokens, recomputation, evictions, throughput, tail latency, allocated/reserved GPU memory |

Moderate-budget long/mixed conditions appear in both experiments and are run
once. There are **28 unique conditions and 140 measured replays**, with five
paired trajectory-order seeds per condition. There are three independent
correctness reference workers, outside the timed comparisons.

## Workloads

| Workload | Composition | History scope |
|---|---|---|
| Short | Original 128 public-evaluation questions: 64 ARC and 64 BoolQ | Each question is an independent one-step session; no historical sharing between public questions |
| Long | Existing 100 real decisions from 25 four-step trajectory segments: 52 Nemotron, 48 Open-SWE | Reuse only the previous successful request of the same trajectory |
| Mixed | All 128 short questions and all 100 long decisions | Preserve both scopes; report short and long latency separately |

Preparation copies payloads and labels without alteration. It assigns independent
session metadata to public questions and adds a cohort label used only for
reporting. Original frozen datasets remain unchanged. Source hashes, derived
workload hashes, and transformations are recorded in the prepared bundle.
The long pilot is length-selected; results do not represent all agent traffic.

## Fixed protocol

- One full request at a time; fixed NanoJev checkpoint, FP32, TF32 disabled,
  state-first order, combined sharing, 8,192 retained tokens per trajectory,
  and the same LRU eviction policy.
- **16 active sessions**, with at most one ready request per session. Successors
  arrive after predecessor success. A completed or failed session frees its slot
  for the next session in a fixed seeded ordering. No think time or deadlines.
- Five paired order seeds: 0–4. The condition execution order is also seeded.
  Replacement times depend on policy completion times. These are controlled
  closed-loop arrivals over real payloads, not production timestamps.
- Latency and waiting begin at release into the active population. Sessions
  awaiting a slot are not yet offered requests. Makespan includes the full drain.
- Fresh process per condition, one full warm-up, five measured replays. Clear
  histories and reset timing feedback before every replay, including after warm-up.
- The same fixed timing priors and 30-second waiting threshold for all policies;
  causal online updates remain enabled. **No predictor fitting or tuning sweep**.
  Defaults are uncalibrated heuristics, not claims supported by prior timings.

The [configuration](../experiments/scheduler-benchmarks/configs/benchmark.json) sets a fixed 20 GiB
total allocator budget, a 2 GiB workspace reserve, and history budgets of
0.5/2/4 GiB. History is included in the total budget. These labels identify
configured levels; observed eviction and lost reuse determine actual pressure.
They do not assert that the generous setting retains every active history.
Changing settings after preparation requires a new frozen bundle.

## Acceptance and reporting

Audit every measured replay against an independent same-model, same-order,
same-GPU reference. Require zero decoded disagreements and maximum probability
error ≤10⁻⁵. Reconstruct seeded admission, bounded replenishment, dependency order,
policy choices, causal timing feedback, exact historical reuse, and LRU eviction.
Reject incomplete runs, nonzero worker exits, changed settings, and memory-budget
violations. Preserve their logs and report them explicitly without accepted
performance numbers.

Report median per-replay metrics over the five seeds, and maximum observed
memory/latency/wait maxima. Do not pool latency samples across replays. Save
individual paired samples and paired throughput/latency ratios against FIFO.
Include accuracy by source/cohort and cold/follow-up latency.
Trajectory completion time is excluded from the evaluation presentation. The
frozen harness may retain this field in raw outputs; it requires no separate
experiment, and removing it from reporting does not change the running matrix.
Lost history is the exact reusable prefix from the previous request, capped at
8,192 tokens, minus the historical tokens actually reused.

The harness is [experiments/scheduler-benchmarks/benchmark.py](../experiments/scheduler-benchmarks/benchmark.py).
`prepare` freezes workloads and source without GPU execution; `run` starts fresh
workers; `report` independently audits saved evidence without a GPU. `run --resume`
re-audits completed cells and executes only unattempted cells. It preserves failed
attempts rather than overwriting them. A failed independent reference stops the
matrix; retry it in a new run directory.
`--max-conditions` permits planned stops between workers before an allocation
expires; resume the remaining conditions on the same physical GPU. Partial
reports identify pending conditions and return a nonzero status.

Evidence belongs in `runs/adaptive-scheduling/`; reports belong in
`reports/adaptive-scheduling/`. Historical evidence remains immutable.

**Status: completed, with 28 accepted conditions and 140 measured replays.**
See the [final report](../reports/adaptive-scheduling/20261129-benchmark-performance-01/chunk-13/README.md).

Prepared bundle: [frozen plan](../runs/adaptive-scheduling/20261129-benchmark-inputs-01/plan.json).
[Local validation](../runs/adaptive-scheduling/20261129-benchmark-inputs-01/harness-validation.json):
41 tests passed; all derived request payloads and labels match their original inputs.
