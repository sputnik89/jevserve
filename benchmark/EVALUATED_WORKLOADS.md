# Cross-request-only prefix-sharing results

Completed on 2026-10-31, Slurm job **23183**, on `gpu33` (RTX 3090). All **82 executable configurations** were attempted: **76 completed and passed acceptance**, and **six 2 GiB configurations were infeasible because of CUDA out-of-memory errors during setup**. Another **36 cached request-batch configurations are explicitly unsupported** and have no measurements. The final CUDA suite passed **67 tests, including six CUDA tests, with no skips**.

Every sharing operation uses KV from a different, previously completed request. State-only matching stops at the state boundary; blind matching compares token prefixes of the full state–question–candidate path. History is frozen before a request starts, unmatched suffixes execute independently, and new KV is published only after the entire response succeeds.

Full results: [82-configuration scorecard](artifacts/cross-request-study-20261031/scorecard.md), [metrics JSON](artifacts/cross-request-study-20261031/metrics.json), [metrics CSV](artifacts/cross-request-study-20261031/metrics.csv), [acceptance audit](artifacts/cross-request-study-20261031/audit.json), and [raw result bundle](artifacts/cross-request-study-20261031/results.tar.gz). The CSV includes all six infeasible attempts with blank metrics and explicit status/error fields. The JSON also records unsupported configurations, per-family accuracy, timing intervals, reuse counts, and receipts.

## Main strategy comparison

All rows below use state-first prompts. Throughput is median whole-replay requests/s; accuracy counts each labeled request once and is identical across the three strategies in each row. Peak allocated GiB is the maximum over the five measured replays, listed in **independent / state-only / blind** order. Synthetic accuracy is N/A.

| Workload | Requests | Independent r/s | State-only r/s | Blind r/s | Accuracy % | Peak allocated GiB (I / S / B) |
|---|---:|---:|---:|---:|---:|---|
| Integration smoke | 3 | 35.982 | 17.270 | 17.087 | 66.67 | 2.233 / 2.250 / 2.277 |
| ARC-Easy + BoolQ development | 128 | 42.149 | 15.244 | 15.423 | 36.72 | 2.256 / 2.423 / 2.441 |
| ARC-Easy + BoolQ evaluation | 128 | 43.104 | 15.482 | 15.355 | 46.88 | 2.250 / 2.400 / 2.418 |
| Token grid: 64-token state | 27 | 1.487 | 0.423 | 0.430 | N/A | 2.385 / 4.003 / 4.002 |
| Token grid: 512-token state | 27 | 0.243 | 0.430 | 0.441 | N/A | 3.140 / 4.111 / 4.205 |
| Token grid: 2,048-token state | 27 | 0.045 | 0.334 | 0.343 | N/A | 6.190 / 4.457 / 4.457 |
| Long unchanged synthetic reads | 6 | 0.174 | 0.543 | 0.546 | N/A | 3.057 / 4.457 / 4.456 |
| Short evolving states | 60 | 29.733 | 17.499 | 19.287 | 53.33 | 2.262 / 2.453 / 2.540 |
| Long evolving states | 8 | 2.127 | 3.368 | 3.550 | 75.00 | 2.514 / 4.283 / 4.287 |
| Expanded evolving states | 720 | 11.394 | 15.640 | 16.783 | 47.22 | 2.347 / 3.227 / 3.328 |
| Recurring queries | 192 | 4.624 | 8.086 | 8.871 | 50.00 | 2.359 / 3.830 / 3.891 |
| Candidate-text revisions | 12 | 21.320 | 9.617 | 10.836 | 100.00 | 2.257 / 2.392 / 2.485 |

On the 2,048-token grid, state-only sharing is **7.41×** and blind sharing **7.60×** the independent throughput, with peak allocated memory falling from 6.190 to about 4.457 GiB. On the 512-token grid the ratios are 1.77× and 1.81×. Long unchanged reads improve by about 3.1×. On the 720-request evolving stream the ratios are 1.37× and 1.47×; on recurring queries they are 1.75× and 1.92×.

Independent execution is faster on the public samples, the 64-token grid, short evolving states, and candidate-text revisions. Blind matching reuses at least as many tokens as state-only matching here, but the extra reuse does not imply a large throughput gain. These are measurements of this implementation and fixed cache policy; they do not establish a universal benefit from sharing.

## TODO: rerun candidate-text revisions with longer shared prefixes

- [ ] Rerun the candidate-text revision experiment on suitable longer-prefix workloads. The current 12-request fixture has only 133–134 tokens per candidate path: state-only reuses 78 tokens after the cold request; blind reuses 128–129 tokens on revision changes and 132–133 on unchanged reads. This is a short-input invalidation check, not evidence about long-prefix performance.
- Target actual shared-prefix lengths around 512, 2,048, and 4,096 model tokens, keeping candidate count and revision cadence controlled. Compare independent, state-only, and blind execution using throughput and labeled request accuracy, with per-path reused/computed token counts and output-equivalence checks.
- Size the common cache budget deliberately: it counts total retained token slots across paths, including duplicates. A 4,096-slot cache cannot retain four complete 4,096-token prefixes. Record both potential matching length and actual retained/reused length so capacity truncation does not confound prefix length.
- Preserve cross-request-only reuse: freeze history at request entry, execute unmatched suffixes independently, publish KV only after the whole request succeeds, and start each trajectory cold. Account for historical-KV copying and the current execution-layout difference (independent candidate batching versus private cached path forwards) when interpreting performance.

## Prompt-order comparison

Both prompt orders use the same requests and original decision heads. Cached execution passes numerical and decoded-answer equivalence against the independent reference at the **same order**. Equivalence across different prompt orders is not required.

| Workload | Independent state-first r/s | Blind state-first r/s | Independent question-first r/s | Blind question-first r/s | Accuracy % (state / question first) |
|---|---:|---:|---:|---:|---|
| Short evolving states | 29.733 | 19.287 | 29.779 | 19.193 | 53.33 / 53.33 |
| Long evolving states | 2.127 | 3.550 | 2.125 | 3.590 | 75.00 / 75.00 |
| Expanded evolving states | 11.394 | 16.783 | 11.400 | 16.966 | 47.22 / 47.78 |
| Recurring queries | 4.624 | 8.871 | 4.624 | 8.862 | 50.00 / 50.00 |
| Candidate-text revisions | 21.320 | 10.836 | 21.577 | 10.688 | 100.00 / 100.00 |

Question-first changes accuracy only on the expanded evolving stream: 47.22% to 47.78% (+0.56 percentage points). Its exploratory trajectory-cluster 95% interval is **−3.33 to +5.56 points**, so this does not establish an ordering advantage. The other four streams have equal aggregate accuracy across orders. Detailed phase/domain/representation/edit-region results and paired intervals are in the five [ordering comparison directories](artifacts/cross-request-study-20261031/results/ordering/).

## Allocator-budget sweep

Each cell is requests/s on the same 60-request short evolving stream. Every successful cell has 53.33% request accuracy, satisfies its allocator budget, and passes equivalence. Request grouping varies while `batch_questions=1` stays fixed; this is not a GPU microbatch-capacity experiment.

| Budget GiB | Independent batch 1 | Independent batch 2 | Independent batch 4 | Independent batch 8 | State-only batch 1 | Blind batch 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | OOM | OOM | OOM | OOM | OOM | OOM |
| 3 | 29.806 | 30.268 | 30.434 | 30.619 | 17.256 | 19.020 |
| 8 | 29.764 | 30.222 | 30.498 | 30.477 | 17.870 | 19.165 |
| 12 | 29.848 | 30.075 | 30.480 | 30.571 | 17.325 | 19.165 |
| 16 | 29.789 | 30.227 | 30.435 | 30.551 | 17.711 | 19.292 |
| 20 | 29.931 | 30.223 | 30.346 | 30.503 | 17.310 | 19.321 |

Peak allocated memory is approximately 2.262 GiB independently, 2.453 GiB with state-only sharing, and 2.540 GiB with blind sharing in successful sweep runs. The budget constrains **PyTorch allocator reserved capacity**, not total process or device memory. Process-memory samples and reserved/allocated peaks are retained in every replay. OOM cells have no throughput or accuracy values. Cached request batches 2/4/8 are unsupported at all six budgets (36 configurations).

## Workloads and measurement contract

The 12 streams contain **1,338 requests**, of which **1,251 are labeled**. Development and evaluation public streams each contain 64 ARC-Easy and 64 BoolQ examples from pinned sources. Each token-grid length contains nine question/candidate shapes (1/4/16 questions × 2/8/32 candidates) with three state samples, retaining all 81 original grid payloads across the three lengths. Long unchanged reads contain six whole requests with 2,048-token states and 4 questions × 8 candidates.

The 720-request evolving stream spans five domains, snapshot/history representations, three edit positions, two episodes, and twelve reads per episode. The 192-request recurring-query stream covers inventory/workflow with 128 records, two alternating questions, and writes every three reads. Candidate revisions keep the state, question instructions, candidate IDs/order, and gold fixed while changing candidate text every two reads. Generated labels are controlled fixtures; these streams are not collected application traces.

Every configuration uses FP32 parameter storage and computation, TF32 disabled, seed 0, one warm-up and five measured replays. Warm-up history is cleared before measurement; every trajectory starts cold. The cache holds at most **4,096 total retained token slots from the previous completed request**, admitted in input-path order; duplicate entries consume slots. The cache limit does not constrain private/transient KV memory. Every run gets a fresh worker process. Two workers use two RTX 3090s, one GPU and four CPU cores per run; every strategy/order/budget comparison for a workload stays on the same physical GPU, verified by UUID. Their throughputs are never summed.

Timing includes tokenization, lookup, historical-KV copying, GPU computation, decision heads, and CPU response conversion. Detailed component instrumentation is disabled consistently (`memory_components=false`); allocator peaks and NVML sampling remain enabled. Preliminary timings with per-layer component enumeration were superseded and deleted. State-only/blind execution forwards each current path independently from historical KV; independent execution uses the original candidate batching. These results compare the implemented executors and do not isolate cache lookup from execution-layout overhead.

Throughput intervals use whole-replay resampling. Accuracy counts unique requests in the first measured replay, not five repeated samples. Ordering intervals resample whole trajectory clusters; the smallest pilots have only one cluster. Grid throughput is per fixed-length stream and cannot provide per-shape-cell throughput or a winner map. Packed-tree execution and a planner are outside this implemented matrix.

## Acceptance and retained evidence

All 59 completed nonreference runs passed identical decoded answers and full candidate probabilities within `1e-5` against the same-order reference; the 17 reference runs have stable decoded answers across all five replays. The largest observed probability error was **2.9802322387695312e-6**. All **195 cached measured replays** passed the saved-provenance audit: strictly historical source request/sequence within each trajectory, zero reuse on cold reads, every path accounted for, and retained-slot budgets respected. Forward-level CUDA/unit tests independently check actual computation and immutable history.

Frozen source archive SHA256: `f52dc2cc149ce04937aa1a6d2d244e1b43040fe3b925fe5ebce57d4a73a200e0`. CUDA suite: 67 passed, 0 skipped, 87.275 seconds. See [test log](artifacts/cross-request-study-20261031/tests-final.log), [CUDA receipt](artifacts/cross-request-study-20261031/cuda-validation.json), [collection receipt](artifacts/cross-request-study-20261031/collection.json), and [audit](artifacts/cross-request-study-20261031/audit.json). The result bundle contains frozen workloads/manifests, token audits, all worker configs/logs/receipts, raw replay predictions, summaries, equivalence reports, and ordering analyses.

Superseded local demos, historical within-request/mixed-scope GPU outputs, prototype timing runs, old job logs, and the superseded 66-test CUDA results were deleted. Frozen input payloads were hash-checked and preserved before cleanup; model weights, tokenizer, source snapshots, dataset caches, and environments remain. Deletion receipts are in `artifacts/cross-request-study-20261031/cleanup-*.json`. No historical metric table is used as evidence for this study.
