# Adaptive request scheduling

Read the [scheduler design report](../../docs/adaptive-scheduling-design.md) for
why scheduling is needed, which factors it considers, and how it selects the
next request. This README contains the operational details and
commands.

The [completed performance benchmark](../../reports/adaptive-scheduling/20261129-benchmark-performance-01/chunk-13/README.md)
contains 28 accepted conditions and 140 measured replays. See the
[experiment README](../../experiments/README.md) for setup and reproduction commands,
and the [CUDA validation report](../../reports/adaptive-scheduling/cuda-validation-20261129.md)
for the earlier correctness run.

The scheduler chooses the next ready request. Every request uses the same model,
FP32 precision, prompt order, and combined within-/cross-request sharing backend.
There is no execution planner, strategy router, concurrent batching, or preemption.
One complete state–question–candidate-set request executes at a time.

Both multiple-choice and native Boolean questions are supported through the
shared executor in `src/jevserve/execution.py`. Boolean requests use the original
Boolean head: one encoded path produces `false` and `true` probabilities. Timing
and memory estimates count that one path, not two answer labels. They have no
within-request candidate-sharing saving, but can reuse historical prefixes from
their own trajectory. Mixed question types follow the same scheduling rules.

## Dispatch and history

`adaptive` applies these rules to memory-feasible requests:

1. Serve the oldest request whose waiting time reaches `--max-wait-seconds`.
2. Otherwise serve the request with the shortest predicted service time.

Ties use arrival time and admission sequence. The other policies are `fifo`,
`sjf` (shortest predicted service), `edf` (earliest deadline), and `cache-first`
(largest actual historical token match, then FIFO). Only the adaptive policy
applies waiting-time protection. Adaptive selection ignores deadlines, including
when an optional latency target is supplied. The waiting threshold is a
configurable heuristic, not a hard bound on waiting time.

Historical KV is keyed by trajectory and comes only from that trajectory's
previous successful request. Identical text in a different trajectory is never
a historical hit. Interleaving preserves history; actual trajectory completion,
replay reset, and failures clear it as appropriate. Candidate suffixes stay
private. Dispatch freezes the selected history, and publication occurs only
after the full response and provenance are validated.

All policies share the same fixed LRU retention rule. Memory feasibility previews
evictions without changing recency. Dispatch evicts the oldest other trajectories
first, and the selected trajectory's history last if necessary. Publication
replaces the selected trajectory's entry and evicts LRU entries to fit the global
history budget. A new entry larger than that budget is discarded. The
per-trajectory retention limit never changes during a run.

A backend failure clears **all** resident history and terminates the failed
trajectory. Its dependent requests are cancelled; independent trajectories may
continue. Infeasibility is recorded explicitly. Neither event selects another
execution strategy. Incomplete replays cannot pass the independent audit.

## Timing and memory models

Service-time estimation uses common-prefix length, encoded path count, suffix width,
and exact available historical reuse. An EWMA updates a global work-unit rate and
shape/cache-hit buckets from completed service times. It resets before every
replay, including after warm-up. Gold labels, dataset names, and future requests
are excluded from scheduler inputs.

The defaults are **uncalibrated priors**, not measured NanoJev performance. An
optional `--timing-profile` JSON accepts `seconds_per_unit`, `fixed_seconds`, and
`alpha`; calibrate these on disjoint development trajectories, then use identical
initial parameters across policies. Parameters must be finite, the rate positive,
the fixed cost nonnegative, and alpha in (0, 1].

Memory admission estimates include model storage, the paged pool's high-water
allocation, transient prefix/publication KV, surviving old history, and the
configured `--workspace-reserve-gib`. This estimate is not a proven upper bound
and needs GPU calibration. The CUDA runner separately applies the configured
PyTorch allocator limit before model loading and records allocated/reserved
peaks. That limit does not include all non-PyTorch/device allocations.

The GPU memory budget includes historical KV; the history budget is a subset of
it, not additional memory. Retained token limits are per trajectory, while the
history byte budget is global.

## Replay workload

Use frozen real workloads with unique request IDs and complete trajectories
declared by `metadata.episode_id`, zero-based `metadata.step`, and
`metadata.episode_steps`.

The replay driver releases the first request of trajectory i at
`start + i * arrival_interval`. A successor becomes available only after its
predecessor succeeds, plus `think_seconds`. No deadline is assigned by default.
An optional `--slo-seconds` sets deadlines to arrival plus the supplied target
for reporting or the EDF baseline; EDF requires this option. The datasets do not
supply deadlines. These are controlled arrivals over real payloads, not recorded production
timestamps. Zero arrival interval creates a burst of initial trajectory requests;
it does not expose all future decisions to the scheduler.

With `--active-sessions`, only that many sessions enter the initial population.
A terminal success or failure releases a slot; the next session arrives at that
finish time plus the configured arrival interval. Successor think time retains
the active slot. `--trajectory-seeds` provides one shuffled session order per
measured replay. Admission, dependency, and replacement timing are independently
audited. Waiting and latency exclude time before a session enters this population.

Admission is synchronous between executions. Requests that arrive while the GPU
is busy retain their scheduled arrival time when admitted. Features are prepared
only at admission. The fixed backend performs its existing canonical packing
again during execution; both costs are included in the replay duration.

End-to-end latency includes admission preparation and queueing. Queue wait runs
from scheduled arrival to dispatch, and therefore already includes scheduling
overhead. Service time includes execution, validation, and history publication.
Throughput uses the entire replay duration including idle arrival gaps and
cleanup. With an explicit latency target, goodput counts successful requests
completed by their deadlines over the same duration. Deadline misses count
completed late requests; SLO-unsatisfied requests also include failures and
cancellations. Without a target, deadline, slack, deadline-outcome, and SLO
metric fields are JSON null, rather than invented targets or zero misses. Percentiles use
the nearest-rank convention. JSON serialization after replay is outside timing.

## Commands

The [benchmark plan](../../docs/adaptive-scheduling-benchmark-plan.md) includes
only policy comparison and cache pressure. Prepare a new immutable bundle without
starting GPU work:

```sh
.venv-model-test/bin/python experiments/scheduler-benchmarks/benchmark.py prepare \
  --out runs/adaptive-scheduling/benchmark-inputs-new
```

This freezes 128 short public questions, 100 long real decisions, and their
228-request mixture. The matrix has 28 unique conditions (four policies, with
moderate-budget results shared between experiments) and five paired replays each.
Review `experiments/scheduler-benchmarks/configs/benchmark.json` before preparing a bundle. Its timing priors and
budget levels are fixed configuration, not calibrated measurements.

To launch later on an allocated CUDA GPU with the full checkpoint:

```sh
python experiments/scheduler-benchmarks/benchmark.py run \
  --plan runs/adaptive-scheduling/benchmark-inputs-new/plan.json \
  --checkpoint /path/to/pinned/full-checkpoint \
  --out runs/adaptive-scheduling/benchmark-performance-new \
  --report-out reports/adaptive-scheduling/benchmark-performance-new
```

`run` creates three independent reference workers and then fresh policy workers,
validates every measured replay, and writes the comparison report. `--resume`
re-audits finished cells and runs unattempted cells; it never overwrites failed
attempts. Use a new report path on resume. Reports include separate short/long
latencies in the mixed workload, accuracy, cache accounting, and paired ratios
against FIFO. Missing or rejected conditions have no accepted performance values.
`--max-conditions` limits new workers per invocation so a long matrix can stop
between conditions and resume in a later allocation on the same physical GPU.
An incomplete matrix reports pending cells and exits nonzero.

To independently audit collected results without a GPU:

```sh
.venv-model-test/bin/python experiments/scheduler-benchmarks/benchmark.py report \
  --plan runs/adaptive-scheduling/benchmark-inputs-new/plan.json \
  --run runs/adaptive-scheduling/benchmark-performance-new \
  --checkpoint models/nanojev \
  --out reports/adaptive-scheduling/benchmark-performance-local-audit
```

From the repository root, run the complete local correctness suite:

```sh
.venv-model-test/bin/python -m unittest discover \
  -s tests/scheduler -p 'test_*.py' -v
```

The scheduler and audit unit tests can also run without the model environment:

```sh
python3 -m unittest discover -s tests/scheduler -p test_scheduler.py -v
python3 -m unittest discover -s tests/scheduler -p test_audit.py -v
```

For full-checkpoint CUDA correctness validation, use the frozen 20-request smoke
sample (16 real development decisions, two ARC questions, and two BoolQ questions):

```sh
python src/jevserve/gpu_validate.py \
  --checkpoint /path/to/pinned/full-checkpoint \
  --workload runs/adaptive-scheduling/20261129-cuda-validation-01/workload \
  --out runs/adaptive-scheduling/cuda-correctness-new
```

This requires a GPU with at least 20 GiB available to the allocator budget. It
checks interleaved choice/Boolean fixtures at both prompt orders, four scheduling
policies, eviction and partial retention, real-data smoke replays, and failure
cleanup. Each successful replay is saved and audited against independent outputs.
These shared-process correctness checks do not establish scheduling performance.

On a CUDA machine with the pinned environment and full checkpoint available,
run one policy in a fresh process. Replace the checkpoint path with its location
on that machine. The following budgets and waiting threshold are illustrative;
they have not been calibrated for scheduling experiments.

```sh
python src/jevserve/run.py \
  --workload data/jev-decisions/reconstructed-20261127/pilot \
  --checkpoint /path/to/pinned/full-checkpoint \
  --policy adaptive --prompt-order state-first --cache-tokens 8192 \
  --gpu-budget-gib 20 --history-budget-gib 4 --workspace-reserve-gib 2 \
  --max-wait-seconds 30 \
  --arrival-interval-seconds 0 --think-seconds 0 --warmup 1 --repeats 5 \
  --out runs/adaptive-scheduling/adaptive-example
```

Repeat separately for `fifo`, `sjf`, and `cache-first`, with distinct output
directories and identical backend, budgets, arrivals, and initial timing
parameters. Compare `edf` only in an explicitly labeled latency-target experiment,
supplying the same `--slo-seconds` to every policy in that comparison. The existing pilot is exploratory; use fresh trajectory-disjoint
evaluation data before making general scheduling claims.

The runner refuses to overwrite an output directory. It records model/GPU/runtime
identity, workload and source hashes, the archived source, admission events,
candidate estimates, dispatch reasons, cache evictions/publication, responses,
metrics, and measured memory. Failures and partial traces are preserved. Model
weights and workload files are referenced by identity and are not bundled.

Audit a completed run against an independent full-path worker at the same prompt
order, workload, model, precision, and physical GPU:

```sh
.venv-model-test/bin/python src/jevserve/verify.py \
  --run runs/adaptive-scheduling/adaptive-example \
  --workload data/jev-decisions/reconstructed-20261127/pilot \
  --checkpoint models/nanojev \
  --reference runs/real-decision-sharing/20261127-real-sharing-pipeline-01/evaluation-state-first/results/evaluation/validation/state-first \
  --out reports/adaptive-scheduling/adaptive-example-audit.json
```

Verification needs pinned tokenizer/model metadata locally, not model weights or
a GPU. The example reference is valid only for the unchanged pilot, state-first
order, and its recorded physical GPU. A new workload/order/GPU needs a matching
independent reference. Acceptance requires complete request coverage, measured
allocator compliance, zero decoded disagreements, and maximum absolute probability
error at most 1e-5. The auditor also reconstructs readiness, policy choices, causal
timing feedback, exact token reuse, LRU publication, and the reported metrics.
Memory prediction accuracy itself still requires calibration; auditing its
accounting does not establish that the estimate is an upper bound.

## Files

| File | Responsibility |
|---|---|
| `jevsched/scheduler.py` | Ready queue, dependency checks, dispatch, failure handling, trace recording |
| `jevsched/policy.py` | Five fixed policies and causal timing feedback |
| `jevsched/history.py` | Shared history byte budget and fixed LRU behavior |
| `jevsched/backend.py` | Fixed adapter around `execution.py` |
| `jevsched/replay.py` | Controlled trajectory arrivals, cancellations, and serving metrics |
| `jevsched/audit.py` | Offline admission, decision, provenance, response, and metrics checks |
| `../../experiments/scheduler-benchmarks/`, `jevsched/benchmarking.py` | Freeze and execute the two-experiment matrix; audit and report paired results |
| `run.py`, `verify.py` | CUDA run evidence and independent audit entry points |
| `gpu_validate.py` | Full-checkpoint CUDA correctness fixtures and real-data smoke replays |
| `../../tests/scheduler/` | Policy tests, corrupted evidence, actual forwards, bounded admission, preparation, and reporting |

The CPU forward tests use a tiny randomly initialized transformer and the pinned
tokenizer. Synthetic fixtures demonstrate correctness only; their timings and
outputs are not scheduling performance or model-quality results.

The adaptive policy now uses waiting protection followed by shortest predicted
service. The removed `--urgency-margin-seconds` option is no longer accepted.
Historical validation bundles retain their original source and configuration;
use their archived verifier for those records. Do not rewrite old evidence.
