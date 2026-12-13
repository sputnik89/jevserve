# JevSched evaluation plan

The end-to-end experiment asks whether the complete JevSched system improves throughput and latency over fixed-backend schedulers. The ablations ask how much execution-mode selection and queue ordering each contribute, which ordering rules matter, and how those results change with history capacity. The mixed workload is the primary test because short standalone questions and long trajectory continuations compete for the same GPU.

## 1. End-to-end evaluation

Run all four systems on all three frozen workloads. Pass both CLI arguments explicitly when launching each condition.

| System | Backend and policy | Dispatch behavior |
|---|---|---|
| FIFO | `--backend fixed --policy fifo` | Select the oldest ready request. |
| SJF | `--backend fixed --policy sjf` | Select the request with the shortest predicted service time. |
| Cache-first | `--backend fixed --policy cache-first` | Select the request with the largest reusable historical prefix. |
| JevSched | `--backend adaptive --policy prefix-adaptive` | Choose a feasible execution plan for each ready request, then order the requests using their plans, wait times and cache state. |

The three baselines use combined within-request and cross-request sharing with an 8,192-token retention cap. JevSched can select full-path batching, full-path microbatching, within-request sharing, or combined sharing with a 4,096- or 8,192-token cap. An end-to-end difference therefore includes both execution and ordering effects. [Scheduling policy](../../src/scheduler/policy.py)

| Workload | Composition | What to examine |
|---|---|---|
| Mixed | All 228 requests below | Report throughput, short-request p95 latency and long-request p95 latency side by side. Check the longest queue wait. |
| Short | 64 ARC and 64 BoolQ questions, each a one-step session | Measure throughput and latency when there is no opportunity for historical reuse. |
| Long | 100 decisions from 25 four-step trajectories, including 52 Nemotron and 48 Open-SWE decisions | Measure whether finishing warm trajectories reduces recomputation and how long cold trajectories wait. |

Use a 2 GiB history budget for the primary comparison. The long trajectories were selected by length. Conclusions about other traffic distributions require separate workloads. [Workload preparation](../README.md#setup-and-inputs)

## 2. Ablation studies

### Execution-mode selection and queue ordering

On mixed at 2 GiB, add one condition, `--backend adaptive --policy fifo`. Reuse the fixed FIFO and full JevSched runs from the end-to-end evaluation.

| Paired comparison | Effect measured | Diagnostic evidence |
|---|---|---|
| Fixed FIFO versus adaptive FIFO | Effect of choosing an execution mode with FIFO ordering held constant | Per-cohort service time, dispatch count by execution mode and retention cap, computed tokens, peak memory |
| Adaptive FIFO versus full JevSched | Effect of queue ordering with the same execution planner available | Per-cohort queue wait, historical tokens reused, dispatch and publication evictions |

These comparisons estimate each effect under the stated configuration. Ordering can change cache residency and therefore the execution plans chosen later in a replay.

### Individual ordering rules

On mixed at 2 GiB, run four variants. Disable exactly one rule in each variant and retain the adaptive backend and all other rules. Use the full JevSched result as the common control. The ordering-rule runner records the selected variant. The offline auditor reconstructs its dispatches and counts changed winners.

| Rule disabled | Primary readout |
|---|---|
| Priority for aged short requests | Short-cohort p95 and maximum queue wait |
| Priority for continuations with reusable history | Reused historical tokens, computed tokens and throughput |
| Preference for admissions that avoid eviction | Dispatch and publication eviction counts and long-cohort p95 latency |
| Emergency oldest-request override | Maximum queue wait and count of requests waiting over 90 seconds |

For every variant, use its recorded ready offers to evaluate the full rule and the disabled-rule variant at the same dispatch instant. Count how often the two select different requests. Report this count alongside the measured replay difference so readers can tell whether the workload exercised the rule.

### History-capacity sensitivity

On mixed, sweep **0, 0.5, 2 and 4 GiB** for all four end-to-end systems. Keep FIFO, SJF and cache-first on the fixed backend and JevSched on the adaptive backend throughout. Hold total GPU memory at 20 GiB. The zero-history condition still permits within-request sharing. Reuse the four 2 GiB conditions from Part 1.

Plot throughput and short/long p95 latency against capacity. For each point report actual historical tokens reused, potential reusable tokens from the previous successful request capped at 8,192, evictions, and peak allocated and reserved GPU memory. These measurements show whether a budget produced cache pressure.

## Measurement and acceptance

- Use one physical GPU, the pinned NanoJev checkpoint, state-first prompt order and IEEE FP32 with TF32 disabled. Fix the total allocator budget at 20 GiB, workspace reserve at 2 GiB, base waiting threshold at 30 seconds and timing priors across policies.
- Use 16 closed-loop active sessions with immediate successors and replacements. Release a successor only after its predecessor succeeds. Keep future requests and gold labels outside scheduling inputs. Pair admission-order seeds 0–4 across conditions. Actual release times may differ because each policy determines when a slot becomes free.
- Use a fresh process and one complete warm-up per condition, then five measured replays. Reset history and timing before each replay. Freeze workload, source, settings and execution order in a new run manifest. Record the GPU UUID and software environment.
- Historical KV may come only from the previous successful request of the same trajectory. Freeze lookup at dispatch, isolate candidate-private suffixes, and publish only after the whole request validates. Audit dependency order, failure cleanup, seeded admissions, execution plans, dispatch choices, exact historical matches and eviction provenance.
- Audit every measured replay against an independent full-path reference on the same GPU, checkpoint, workload and prompt order. Require all requests to complete, zero decoded disagreements, maximum probability error at most `1e-5` and measured allocator use within budget. Retain failed attempts, hashes and explicit missing artifacts. [Offline verifier](../../src/scheduler/cli/verify.py)
- Compute throughput over the full workload drain. Measure end-to-end latency from release into the active population through completion, and queue wait from release to dispatch. Report each seed and the median of the five per-replay metrics, with the worst observed wait and memory peak. Pair comparisons by seed. Include scheduling overhead and execution-mode counts to explain the timing results.

## Run budget and order

| Experiment | New conditions | Measured replays |
|---|---:|---:|
| Four end-to-end systems on three workloads | 12 | 60 |
| Adaptive FIFO on mixed | 1 | 5 |
| Four ordering-rule ablations on mixed | 4 | 20 |
| Three additional history budgets for four systems on mixed | 12 | 60 |
| **Total** | **29** | **145** |

[metrics.json](metrics.json) contains reference results for all 29 scheduler configurations. Each key identifies the workload, backend, policy and history budget. Compare median throughput (`rps`) and p95 latency in seconds (`p95`) with a fresh run under `local/results/`.

Run the [four campaigns](../README.md#scheduling)
with a shared output directory. See [the single-policy runner](../../src/scheduler/cli/run.py) for individual replays and
[the offline audit](verify_results.py) to regenerate metrics from all 145 replays.
