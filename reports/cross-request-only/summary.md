# What the cross-request prefix-sharing experiments show

*Results collected October 31, 2026; summary prepared November 1, 2026.*

The current experiments tell a consistent story: reusing prefixes from earlier requests can make long, repetitive workloads much faster, but it can also slow down short requests. Looking beyond the state boundary usually adds a smaller benefit. Neither sharing strategy changes accuracy when compared with independent execution at the same prompt order.

This summary covers the corrected **cross-request-only** experiments. Every reused KV prefix comes from a different, previously completed request. Paths, candidates, questions, and states inside the active request never reuse newly computed KV from one another. Earlier experiments that allowed within-request sharing are excluded.

## What a request looks like

A request supplies a state, one or more questions, and answer candidates. For example, the state might list inventory quantities, the question might ask whether an item can fulfill an order, and the candidates might be false and true. NanoJev returns probabilities directly through its original decision heads; it does not generate an answer sentence.

For a choice question, each candidate has its own encoded state–question–candidate path. A Boolean question uses one encoded path to produce two probabilities. The unit of throughput is always the **whole request**, regardless of how many questions or candidate paths it contains.

We compare three strategies:

| Strategy | How it handles a new request |
|---|---|
| Independent | Computes every complete path without consulting a prefix cache. |
| State-only | Reuses an exact leading-token match from the previous completed request, stopping at the state boundary. |
| Blind | Searches the previous completed request's cached paths for the longest exact leading-token match, without consulting state, question, or candidate boundaries. |

Both cached strategies freeze their eligible history before a request begins. Each path computes its unmatched suffix independently, and the new KV is published only after the entire response succeeds. Tokens after the first mismatch must be recomputed, even if later text happens to match. The final path token and decision heads are also recomputed on otherwise complete matches.

## The workloads, and why we used them

The study contains 12 streams with **1,338 requests**, including **1,251 labeled requests**. They serve different purposes: public datasets provide realistic content, controlled streams expose particular reuse patterns, and unlabeled synthetic inputs stress execution without pretending to measure answer quality.

| Workload | Requests | Contents and purpose |
|---|---:|---|
| Integration smoke | 3 | Handwritten labeled examples that check the complete inference and reporting pipeline. Too small for a performance or quality conclusion. |
| Public development | 128 | 64 ARC-Easy science questions and 64 BoolQ passage/question examples. Each source example remains a separate request. |
| Public evaluation | 128 | Another 64 ARC-Easy and 64 BoolQ examples, drawn from the designated evaluation partitions. |
| Token grids | 81 across three streams | State prefixes of exactly 64, 512, or 2,048 tokenizer tokens. Each length covers 1/4/16 questions × 2/8/32 candidates, with three state samples. Whole requests with the same state are placed consecutively to create cross-request reuse opportunities. |
| Long unchanged reads | 6 | Repeated whole requests with a 2,048-token state, four questions, and eight candidates per question. Tests sustained repetition rather than changing state. |
| Short evolving states | 60 | Five generated domains, eight records per state, front/end edits, and six reads per trajectory. |
| Long evolving states | 8 | One key-value trajectory with 128 records, front edits, and detailed instructions. A small long-input pilot. |
| Expanded evolving states | 720 | Five domains, snapshot/history representations, three edit positions, two episodes, and twelve reads per trajectory. |
| Recurring queries | 192 | Inventory and workflow states with 128 records. Two questions alternate every six reads; writes occur every three reads. Tests reuse when the query changes and later returns. |
| Candidate-text revisions | 12 | Fixed state, question, candidate IDs/order, and gold answer. An artificial revision number in every candidate's text changes every two requests. Tests invalidation inside candidate text. |

ARC-Easy places the science question in the state field and supplies the original answer choices. BoolQ uses the passage as the state and the yes/no question as the instructions. These public requests are not merged to manufacture shared states.

The evolving workloads cover key-value lookup, inventory availability, workflow readiness, sensor thresholds, and delivery-city revisions. A deterministic simulator supplies the labels. Under the default write schedule, answer-changing updates alternate with updates to unrelated entities. Snapshots show the current facts; histories append revisions. Every read still supplies its complete current state. These are controlled fixtures, not collected application traces.

## How the measurements should be read

All configurations use the same pinned NanoJev release, FP32 parameter storage and computation, TF32 disabled, and seed 0. Each run has one warm-up and five measured whole-stream replays. Cache history is cleared after warm-up and at every trajectory/replay boundary, so the first request of each trajectory is cold.

The cache retains at most **4,096 total token slots from the previous completed request**. Entries are admitted in input-path order, and duplicates consume slots. This is a total retention budget, not a per-path allowance or a total GPU-memory limit. Returning to an older query does not retrieve a separate long-lived query entry.

Each configuration runs in a fresh process on one RTX 3090. The study used two workers on two GPUs, but every comparison for a given workload stayed on the same physical GPU. Reported throughput is never the sum of the workers.

The results report three measurements:

- **Throughput:** median completed requests per second over the five whole-stream replays. Timing includes tokenization, cache lookup, historical-KV copying, inference, decision heads, and CPU response conversion.
- **Request accuracy:** the percentage of labeled requests whose every answer is correct. Each request is scored once, using the first measured replay. Unlabeled synthetic inputs have accuracy N/A.
- **GPU memory:** the largest peak allocated GPU memory across measured replays, in GiB. Allocator-reserved memory and optional process-memory samples are retained separately.

One implementation detail matters when interpreting speed: independent execution batches candidate paths, while the cached executors forward current paths independently from historical KV. The comparison measures these complete implementations, including their different execution layouts; it does not isolate the cost or benefit of prefix matching alone.

## Experiment 1: state-only versus blind sharing

All rows below use state-first prompts and request batch size 1. Throughput columns are requests/second. Accuracy is identical across the three strategies in each row. The last column lists peak allocated memory in **independent / state-only / blind** order.

| Workload | Independent | State-only | Blind | Accuracy (%) | Peak GPU GiB (I / S / B) |
|---|---:|---:|---:|---:|---|
| Integration smoke | 35.982 | 17.270 | 17.087 | 66.67 | 2.233 / 2.250 / 2.277 |
| Public development | 42.149 | 15.244 | 15.423 | 36.72 | 2.256 / 2.423 / 2.441 |
| Public evaluation | 43.104 | 15.482 | 15.355 | 46.88 | 2.250 / 2.400 / 2.418 |
| 64-token state grid | 1.487 | 0.423 | 0.430 | N/A | 2.385 / 4.003 / 4.002 |
| 512-token state grid | 0.243 | 0.430 | 0.441 | N/A | 3.140 / 4.111 / 4.205 |
| 2,048-token state grid | 0.045 | 0.334 | 0.343 | N/A | 6.190 / 4.457 / 4.457 |
| Long unchanged reads | 0.174 | 0.543 | 0.546 | N/A | 3.057 / 4.457 / 4.456 |
| Short evolving states | 29.733 | 17.499 | 19.287 | 53.33 | 2.262 / 2.453 / 2.540 |
| Long evolving states | 2.127 | 3.368 | 3.550 | 75.00 | 2.514 / 4.283 / 4.287 |
| Expanded evolving states | 11.394 | 15.640 | 16.783 | 47.22 | 2.347 / 3.227 / 3.328 |
| Recurring queries | 4.624 | 8.086 | 8.871 | 50.00 | 2.359 / 3.830 / 3.891 |
| Candidate-text revisions | 21.320 | 9.617 | 10.836 | 100.00 | 2.257 / 2.392 / 2.485 |

The contrast between the grids is the clearest result. Independent execution leads on 64-token states. At 512 tokens, state-only and blind sharing reach about **1.77× and 1.81×** its throughput. At 2,048 tokens, the gains rise to **7.41× and 7.60×**, while peak allocation falls from 6.190 to about 4.457 GiB. These ratios use unrounded measurements.

The evolving streams show that benefits are not limited to completely unchanged inputs. Blind sharing reaches **1.47×** independent throughput on the 720-request stream and **1.92×** on recurring queries. Its additional gain over state-only is about **7.3%** and **9.7%**, respectively. On short evolving states, however, both sharing strategies remain slower than independent execution.

Memory does not always improve alongside throughput. Long unchanged reads become about 3.1× faster with sharing, but peak allocation rises from 3.057 to about 4.457 GiB. Retaining and copying historical KV has a cost, and reduced computation does not guarantee reduced peak storage.

### Why the candidate-revision result needs a follow-up

The candidate-revision stream is especially short: complete paths contain only **133–134 tokens**. After the cold request, state-only reuses 78 tokens per path. Blind reuses 128–129 tokens when the revision changes, leaving five tokens to compute, or 132–133 on unchanged reads, leaving one token.

Blind is roughly 13% faster than state-only here, but neither beats independent execution. A high reuse fraction over only about 130 tokens does not establish what would happen with a much longer prefix. The revision text is also artificial and does not change the correct answer, so 100% accuracy on this fixture is not evidence of general task quality.

**TODO:** rerun this experiment with suitable workloads offering approximately 512-, 2,048-, and 4,096-token shared prefixes. Keep candidate count and edit cadence controlled, and choose a common cache budget that does not unintentionally truncate the intended prefixes. The detailed [follow-up checklist](evaluated-workloads.md#todo-rerun-candidate-text-revisions-with-longer-shared-prefixes) remains open. All reuse must remain exclusively across completed requests.

## Experiment 2: does putting the question first help?

This experiment changes the order of the existing token segments from state–question–candidate to question–state–candidate. It compares independent and blind execution at both orders. State-only sharing is not included in the question-first conditions because its implementation requires a leading state segment.

Changing prompt order can change predictions. Caching, in contrast, must preserve the independent result at the same order. The accuracy pair below therefore describes an ordering effect, not an improvement caused by caching.

| Workload | Independent, state-first | Blind, state-first | Independent, question-first | Blind, question-first | Accuracy %, state / question first |
|---|---:|---:|---:|---:|---|
| Short evolving states | 29.733 | 19.287 | 29.779 | 19.193 | 53.33 / 53.33 |
| Long evolving states | 2.127 | 3.550 | 2.125 | 3.590 | 75.00 / 75.00 |
| Expanded evolving states | 11.394 | 16.783 | 11.400 | 16.966 | 47.22 / 47.78 |
| Recurring queries | 4.624 | 8.871 | 4.624 | 8.862 | 50.00 / 50.00 |
| Candidate-text revisions | 21.320 | 10.836 | 21.577 | 10.688 | 100.00 / 100.00 |

Throughputs remain close across orders, with no consistent large advantage. Question-first raises accuracy on the expanded stream by **0.56 percentage points**, but its exploratory trajectory-cluster 95% interval spans **−3.33 to +5.56 points**. The other four streams have equal aggregate accuracy across orders. These observations do not establish a preferred prompt order.

## Experiment 3: allocator budgets and request grouping

The budget sweep replays the same 60-request short evolving stream under six allocator limits. Independent execution accepts request batches of 1, 2, 4, or 8; the cached executors support only batch 1. The internal question microbatch remains fixed at one, so larger request groups do not mean larger candidate forwards on the GPU.

Each successful cell below is requests/second. Every successful configuration has **53.33% accuracy** and satisfies its declared allocator budget.

| Budget (GiB) | Independent b1 | Independent b2 | Independent b4 | Independent b8 | State-only b1 | Blind b1 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | OOM | OOM | OOM | OOM | OOM | OOM |
| 3 | 29.806 | 30.268 | 30.434 | 30.619 | 17.256 | 19.020 |
| 8 | 29.764 | 30.222 | 30.498 | 30.477 | 17.870 | 19.165 |
| 12 | 29.848 | 30.075 | 30.480 | 30.571 | 17.325 | 19.165 |
| 16 | 29.789 | 30.227 | 30.435 | 30.551 | 17.711 | 19.292 |
| 20 | 29.931 | 30.223 | 30.346 | 30.503 | 17.310 | 19.321 |

The tested workload already fits at 3 GiB. Raising the budget through 20 GiB produces no clear throughput benefit, and independent execution remains faster. Successful runs peak at approximately 2.262 GiB allocated independently, 2.453 GiB with state-only sharing, and 2.540 GiB with blind sharing.

All six executable 2 GiB configurations fail during setup with CUDA out-of-memory errors; they have no throughput or accuracy measurements. Another **36 cached batch configurations**—batches 2/4/8 at all six budgets—are unsupported and were not measured. The limits constrain PyTorch allocator **reserved capacity**, not total process memory. This sweep does not establish that sharing enables larger GPU batches.

## How much confidence to place in these results

Across the study, **82 configurations were attempted: 76 completed and six were infeasible at 2 GiB**. All 59 completed nonreference runs matched the same-order reference's decoded answers and full probability distributions within `1e-5`; the largest observed probability difference was about `2.98e-6`. All 17 reference runs had stable decisions across measured repeats.

The saved-provenance audit passed all **195 cached measured replays**, checking historical request sources, cold starts, path coverage, and retained-slot budgets. Forward-level tests separately check the actual computation and immutable history. The final GPU suite passed **67 tests, including six CUDA tests, with no skips**.

The findings remain specific to this model, implementation, and previous-request cache policy. Five timing replays and the smallest single-trajectory pilots limit statistical confidence. Grid results aggregate nine shapes at each state length; they do not locate individual shape crossovers. No execution planner was evaluated.

The evidence supports testing cross-request sharing on long, related requests and retaining independent execution as a serious baseline for short inputs. It does not support treating prefix sharing, blind matching, or question-first prompting as a universal improvement.

## Results and reproduction sources

- [Detailed workload and result report](evaluated-workloads.md)
- [Complete configuration scorecard](../../runs/cross-request-only/cross-request-study-20261031/scorecard.md)
- [Machine-readable results](../../runs/cross-request-only/cross-request-study-20261031/metrics.json) and [CSV export](../../runs/cross-request-only/cross-request-study-20261031/metrics.csv)
- [Acceptance audit](../../runs/cross-request-only/cross-request-study-20261031/audit.json) and [final validation receipt](../../runs/cross-request-only/cross-request-study-20261031/final-validation.json)
- [CUDA test receipt](../../runs/cross-request-only/cross-request-study-20261031/cuda-validation.json)
- [Study construction and execution script](../../experiments/cross-request-only/scripts/run_cross_request_study.py)

Artifact links refer to local, git-ignored experiment outputs and may be absent from a fresh checkout.
