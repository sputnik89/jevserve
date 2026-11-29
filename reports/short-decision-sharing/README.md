# Short-sequence sharing: completed evaluation

The original single-question short workloads were rerun with the current comparison scopes. RQ1 uses within-request sharing only; RQ2 adds historical sharing on top of the same within-request execution. All 30 conditions completed five measured replays and passed both on-node and local saved-evidence audits.

## Workloads and scope

| Workload | Requests | Role |
|---|---:|---|
| ARC-Easy + BoolQ | 128 (64 each) | Original public evaluation split, unchanged requests and order |
| Short evolving states | 60 | Original controlled state-update streams, unchanged episode boundaries |
| Candidate-text revisions | 12 | Original controlled candidate-revision stream |

Public development contains a separate 128 requests. Independent microbatch sizes 1/2/4/8 were compared there before evaluation. The selected size was 8. No performance tuning used evaluation outputs. Boolean questions retain their original head: one encoded path produces false/true probabilities, so within-request candidate-prefix savings are zero for these questions. Public and controlled sources are reported separately.

The original 64-token multi-question grid is outside this one-state, one-question comparison and was not rerun. No synthetic long workloads were measured. These results do not modify or replace historical cross-request-only results.

## What the short-workload results show

- **RQ1:** Within-request sharing is slower than independent full batching on all three short workloads at both prompt orders. In state-first runs, its throughput is 0.487× the independent rate on public questions, 0.710× on short evolving states, and 0.975× on candidate revisions. Avoiding tokens does not automatically repay the overhead of this shared execution backend.
- **RQ2:** Adding cross-request sharing at 8,192 slots changes state-first throughput relative to within-request-only by −8.1% on public questions, +16.5% on short evolving states, and +47.8% on candidate revisions. The public stream has little reusable prefix; the controlled streams have much more. Combined execution still trails independent full batching on public and evolving workloads, but exceeds it on candidate revisions. Predictions and accuracy are preserved within each prompt order.
- **RQ3:** Both 4,096 and 8,192 slots already retain every eligible prefix in these short workloads. At matched order they have identical reuse, computed tokens, and peak allocated memory. Measured throughput ratios range from 0.976× to 1.034×, but there is no extra retained work to explain a capacity benefit; these small differences do not establish that the larger limit helps. A lower-capacity sweep would be needed to locate the short-workload saturation point.
- **RQ4:** Changing prompt order changes 8/128 public predictions and moves public accuracy from 46.88% to 45.31%. Both controlled workloads keep the same decisions. More matching tokens under question-first does not consistently produce faster execution.

These are descriptive measurements on the frozen samples, with five timing replays per condition. The 12-request candidate-revision fixture is small and deliberately repeats a state; its gain is not evidence of general public-task performance. The RQ1 comparison measures complete SDPA versus paged-sharing implementations, not an isolated prefix-sharing operation.

## Throughput, memory, and accuracy

| Workload | Order | Execution | Requests/s | Peak allocated GiB | Accuracy | Maximum probability error |
|---|---|---|---:|---:|---:|---:|
| public-eval | state-first | Independent full batch | 42.8878 | 2.250 | 46.88% | 4.17e-07 |
| public-eval | state-first | Independent microbatch | 42.7210 | 2.250 | 46.88% | 4.17e-07 |
| public-eval | state-first | Within request | 20.9013 | 2.491 | 46.88% | 5.66e-07 |
| public-eval | state-first | Combined, 4096 | 18.5652 | 2.584 | 46.88% | 5.66e-07 |
| public-eval | state-first | Combined, 8192 | 19.2010 | 2.584 | 46.88% | 5.66e-07 |
| public-eval | question-first | Independent full batch | 42.8988 | 2.250 | 45.31% | 4.47e-07 |
| public-eval | question-first | Independent microbatch | 43.0130 | 2.250 | 45.31% | 4.47e-07 |
| public-eval | question-first | Within request | 20.8648 | 2.491 | 45.31% | 7.45e-07 |
| public-eval | question-first | Combined, 4096 | 18.7312 | 2.585 | 45.31% | 7.45e-07 |
| public-eval | question-first | Combined, 8192 | 18.9247 | 2.585 | 45.31% | 7.45e-07 |
| evolving-short | state-first | Independent full batch | 29.3111 | 2.262 | 53.33% | 8.2e-07 |
| evolving-short | state-first | Independent microbatch | 29.2690 | 2.262 | 53.33% | 8.2e-07 |
| evolving-short | state-first | Within request | 20.8209 | 2.454 | 53.33% | 8.94e-07 |
| evolving-short | state-first | Combined, 4096 | 24.2234 | 2.540 | 53.33% | 8.94e-07 |
| evolving-short | state-first | Combined, 8192 | 24.2600 | 2.540 | 53.33% | 8.94e-07 |
| evolving-short | question-first | Independent full batch | 29.2816 | 2.262 | 53.33% | 7.15e-07 |
| evolving-short | question-first | Independent microbatch | 29.2376 | 2.262 | 53.33% | 7.15e-07 |
| evolving-short | question-first | Within request | 20.6631 | 2.454 | 53.33% | 1.22e-06 |
| evolving-short | question-first | Combined, 4096 | 24.2768 | 2.540 | 53.33% | 1.25e-06 |
| evolving-short | question-first | Combined, 8192 | 23.6974 | 2.540 | 53.33% | 1.25e-06 |
| candidate-edits | state-first | Independent full batch | 21.0927 | 2.257 | 100.00% | 2.98e-07 |
| candidate-edits | state-first | Independent microbatch | 21.0903 | 2.257 | 100.00% | 2.98e-07 |
| candidate-edits | state-first | Within request | 20.5741 | 2.396 | 100.00% | 4.17e-07 |
| candidate-edits | state-first | Combined, 4096 | 29.7929 | 2.440 | 100.00% | 4.17e-07 |
| candidate-edits | state-first | Combined, 8192 | 30.4166 | 2.440 | 100.00% | 4.17e-07 |
| candidate-edits | question-first | Independent full batch | 21.0707 | 2.257 | 100.00% | 4.77e-07 |
| candidate-edits | question-first | Independent microbatch | 21.0278 | 2.257 | 100.00% | 4.77e-07 |
| candidate-edits | question-first | Within request | 20.5473 | 2.396 | 100.00% | 3.58e-07 |
| candidate-edits | question-first | Combined, 4096 | 29.5597 | 2.440 | 100.00% | 3.58e-07 |
| candidate-edits | question-first | Combined, 8192 | 30.5242 | 2.440 | 100.00% | 3.58e-07 |

## RQ comparisons

Ratios below use whole-workload throughput. Values below 1 mean slower execution. RQ1 compares the same within-request executor against each independent baseline; RQ2 compares combined against within-request-only. RQ3 compares the two retained-capacity limits.

| Workload | Order | RQ1: within / full batch | RQ1: within / microbatch | RQ2: combined4096 / within | RQ2: combined8192 / within | RQ3: 8192 / 4096 |
|---|---|---:|---:|---:|---:|---:|
| public-eval | state-first | 0.487× | 0.489× | 0.888× | 0.919× | 1.034× |
| public-eval | question-first | 0.486× | 0.485× | 0.898× | 0.907× | 1.010× |
| evolving-short | state-first | 0.710× | 0.711× | 1.163× | 1.165× | 1.002× |
| evolving-short | question-first | 0.706× | 0.707× | 1.175× | 1.147× | 0.976× |
| candidate-edits | state-first | 0.975× | 0.976× | 1.448× | 1.478× | 1.021× |
| candidate-edits | question-first | 0.975× | 0.977× | 1.439× | 1.486× | 1.033× |

## Token accounting

Counts are per complete replay and identical across all five measured replays. Historical reuse fraction uses the sum of one prefix per request as its denominator, including cold requests.

| Workload | Order | Execution | Computed tokens | Padded slots | Within-request tokens avoided | Historical tokens reused | Historical reuse / prefixes |
|---|---|---|---:|---:|---:|---:|---:|
| public-eval | state-first | Independent full batch | 24,317 | 24,569 | 0 | 0 | 0.00% |
| public-eval | state-first | Independent microbatch | 24,317 | 24,569 | 0 | 0 | 0.00% |
| public-eval | state-first | Within request | 16,082 | 16,334 | 8,235 | 0 | 0.00% |
| public-eval | state-first | Combined, 4096 | 15,819 | 16,071 | 8,235 | 263 | 2.13% |
| public-eval | state-first | Combined, 8192 | 15,819 | 16,071 | 8,235 | 263 | 2.13% |
| public-eval | question-first | Independent full batch | 24,317 | 24,569 | 0 | 0 | 0.00% |
| public-eval | question-first | Independent microbatch | 24,317 | 24,569 | 0 | 0 | 0.00% |
| public-eval | question-first | Within request | 16,082 | 16,334 | 8,235 | 0 | 0.00% |
| public-eval | question-first | Combined, 4096 | 15,082 | 15,334 | 8,235 | 1,000 | 8.09% |
| public-eval | question-first | Combined, 8192 | 15,082 | 15,334 | 8,235 | 1,000 | 8.09% |
| evolving-short | state-first | Independent full batch | 21,224 | 21,272 | 0 | 0 | 0.00% |
| evolving-short | state-first | Independent microbatch | 21,224 | 21,272 | 0 | 0 | 0.00% |
| evolving-short | state-first | Within request | 11,648 | 11,696 | 9,576 | 0 | 0.00% |
| evolving-short | state-first | Combined, 4096 | 5,186 | 5,234 | 9,576 | 6,462 | 62.28% |
| evolving-short | state-first | Combined, 8192 | 5,186 | 5,234 | 9,576 | 6,462 | 62.28% |
| evolving-short | question-first | Independent full batch | 21,224 | 21,272 | 0 | 0 | 0.00% |
| evolving-short | question-first | Independent microbatch | 21,224 | 21,272 | 0 | 0 | 0.00% |
| evolving-short | question-first | Within request | 11,648 | 11,696 | 9,576 | 0 | 0.00% |
| evolving-short | question-first | Combined, 4096 | 4,050 | 4,098 | 9,576 | 7,598 | 73.23% |
| evolving-short | question-first | Combined, 8192 | 4,050 | 4,098 | 9,576 | 7,598 | 73.23% |
| candidate-edits | state-first | Independent full batch | 6,396 | 6,432 | 0 | 0 | 0.00% |
| candidate-edits | state-first | Independent microbatch | 6,396 | 6,432 | 0 | 0 | 0.00% |
| candidate-edits | state-first | Within request | 2,292 | 2,328 | 4,104 | 0 | 0.00% |
| candidate-edits | state-first | Combined, 4096 | 1,038 | 1,074 | 4,104 | 1,254 | 91.67% |
| candidate-edits | state-first | Combined, 8192 | 1,038 | 1,074 | 4,104 | 1,254 | 91.67% |
| candidate-edits | question-first | Independent full batch | 6,396 | 6,432 | 0 | 0 | 0.00% |
| candidate-edits | question-first | Independent microbatch | 6,396 | 6,432 | 0 | 0 | 0.00% |
| candidate-edits | question-first | Within request | 2,292 | 2,328 | 4,104 | 0 | 0.00% |
| candidate-edits | question-first | Combined, 4096 | 1,038 | 1,074 | 4,104 | 1,254 | 91.67% |
| candidate-edits | question-first | Combined, 8192 | 1,038 | 1,074 | 4,104 | 1,254 | 91.67% |

## Cold requests and follow-ups

Values are the median across five replays of each phase’s mean per-request latency. Cold means the first request after an episode reset. The public workload retains its original single stream, so its one cold request and 127 follow-ups are stream positions, not a claim that those unrelated questions form one natural task.

| Workload | Order | Execution | Cold latency (ms) | Follow-up latency (ms) |
|---|---|---|---:|---:|
| public-eval | state-first | Independent full batch | 28.105 | 23.278 |
| public-eval | state-first | Independent microbatch | 28.080 | 23.371 |
| public-eval | state-first | Within request | 48.033 | 47.841 |
| public-eval | state-first | Combined, 4096 | 50.690 | 53.888 |
| public-eval | state-first | Combined, 8192 | 49.155 | 52.103 |
| public-eval | question-first | Independent full batch | 28.078 | 23.272 |
| public-eval | question-first | Independent microbatch | 28.113 | 23.210 |
| public-eval | question-first | Within request | 48.006 | 47.927 |
| public-eval | question-first | Combined, 4096 | 50.321 | 53.410 |
| public-eval | question-first | Combined, 8192 | 49.732 | 52.862 |
| evolving-short | state-first | Independent full batch | 34.042 | 34.131 |
| evolving-short | state-first | Independent microbatch | 34.088 | 34.184 |
| evolving-short | state-first | Within request | 48.061 | 48.021 |
| evolving-short | state-first | Combined, 4096 | 49.594 | 39.619 |
| evolving-short | state-first | Combined, 8192 | 49.640 | 39.536 |
| evolving-short | question-first | Independent full batch | 34.053 | 34.169 |
| evolving-short | question-first | Independent microbatch | 34.084 | 34.227 |
| evolving-short | question-first | Within request | 48.369 | 48.400 |
| evolving-short | question-first | Combined, 4096 | 49.636 | 39.527 |
| evolving-short | question-first | Combined, 8192 | 50.771 | 40.500 |
| candidate-edits | state-first | Independent full batch | 47.333 | 47.418 |
| candidate-edits | state-first | Independent microbatch | 47.287 | 47.418 |
| candidate-edits | state-first | Within request | 48.785 | 48.441 |
| candidate-edits | state-first | Combined, 4096 | 50.757 | 31.987 |
| candidate-edits | state-first | Combined, 8192 | 49.816 | 31.283 |
| candidate-edits | question-first | Independent full batch | 47.382 | 47.465 |
| candidate-edits | question-first | Independent microbatch | 47.392 | 47.604 |
| candidate-edits | question-first | Within request | 48.759 | 48.676 |
| candidate-edits | question-first | Combined, 4096 | 51.301 | 32.230 |
| candidate-edits | question-first | Combined, 8192 | 50.121 | 31.217 |

## Public sources separately

| Source | Order | Execution | Requests/s (source time) | Correct / total | Accuracy |
|---|---|---|---:|---|---:|
| arc-easy | state-first | Independent full batch | 40.2572 | 16 / 64 | 25.00% |
| boolq | state-first | Independent full batch | 45.8897 | 44 / 64 | 68.75% |
| arc-easy | state-first | Independent microbatch | 40.0893 | 16 / 64 | 25.00% |
| boolq | state-first | Independent microbatch | 45.7262 | 44 / 64 | 68.75% |
| arc-easy | state-first | Within request | 20.8985 | 16 / 64 | 25.00% |
| boolq | state-first | Within request | 20.9048 | 44 / 64 | 68.75% |
| arc-easy | state-first | Combined, 4096 | 18.5873 | 16 / 64 | 25.00% |
| boolq | state-first | Combined, 4096 | 18.5457 | 44 / 64 | 68.75% |
| arc-easy | state-first | Combined, 8192 | 19.2087 | 16 / 64 | 25.00% |
| boolq | state-first | Combined, 8192 | 19.1995 | 44 / 64 | 68.75% |
| arc-easy | question-first | Independent full batch | 40.2760 | 14 / 64 | 21.88% |
| boolq | question-first | Independent full batch | 45.8903 | 44 / 64 | 68.75% |
| arc-easy | question-first | Independent microbatch | 40.3233 | 14 / 64 | 21.88% |
| boolq | question-first | Independent microbatch | 46.0539 | 44 / 64 | 68.75% |
| arc-easy | question-first | Within request | 20.8720 | 14 / 64 | 21.88% |
| boolq | question-first | Within request | 20.8586 | 44 / 64 | 68.75% |
| arc-easy | question-first | Combined, 4096 | 18.7344 | 14 / 64 | 21.88% |
| boolq | question-first | Combined, 4096 | 18.7273 | 44 / 64 | 68.75% |
| arc-easy | question-first | Combined, 8192 | 18.9366 | 14 / 64 | 21.88% |
| boolq | question-first | Combined, 8192 | 18.9135 | 44 / 64 | 68.75% |

## Prompt-order differences

| Workload | Changed decoded decisions | Requests | State-first accuracy | Question-first accuracy |
|---|---:|---:|---:|---:|
| public-eval | 8 | 128 | 46.88% | 45.31% |
| evolving-short | 0 | 60 | 53.33% | 53.33% |
| candidate-edits | 0 | 12 | 100.00% | 100.00% |

## Protocol and acceptance

Pinned NanoJev model/tokenizer, FP32 with TF32 disabled, RTX 3090 on gpu33, and the same physical GPU for all tuning, references, and measured workers. Each measured condition ran in a fresh process with one warm-up and five replays. History was cleared after warm-up and at episode/replay boundaries. Whole-replay timing includes tokenization, inference, KV operations, decision heads, and cleanup. Independent execution uses SDPA; shared execution uses an SDPA trunk and paged FlexAttention private suffixes.

All measured conditions have zero decoded disagreements against their same-order independent reference; the maximum absolute probability error across the matrix is 1.2516975e-06. Eight local/remote forward tests passed. Full-checkpoint CUDA preflight passed with maximum error 4.172325134277344e-07. Source archives, workload hashes, model identities, exact token-prefix provenance, and repeat metrics were checked.

The source preparation initially omitted the model-release lock JSON. That first attempt stopped before evaluation; its source and failure evidence remain in the separate -01 run directory. The corrected -02 run is the evidence used here.

## Evidence

- [Run receipt](../../runs/short-decision-sharing/20261129-short-sharing-02/launch-receipt.json)
- [Frozen source](../../runs/short-decision-sharing/20261129-short-sharing-02/source.tar.gz)
- [Input identities](../../runs/short-decision-sharing/20261129-short-sharing-02/preparation.json)
- [Token-length audit](../../runs/short-decision-sharing/20261129-short-sharing-02/token-audit.json)
- [Complete matrix status](../../runs/short-decision-sharing/20261129-short-sharing-02/results/evaluation/status.json)
- [Development selection](../../runs/short-decision-sharing/20261129-short-sharing-02/results/evaluation/tuning/selection.json)
- [CUDA validation](../../runs/short-decision-sharing/20261129-short-sharing-02/results/gpu-validation.json)
- [Forward tests](../../runs/short-decision-sharing/20261129-short-sharing-02/results/tests.log)
- [public-eval, state-first: local audit](public-eval-state-first-audit.json)
- [public-eval, question-first: local audit](public-eval-question-first-audit.json)
- [evolving-short, state-first: local audit](evolving-short-state-first-audit.json)
- [evolving-short, question-first: local audit](evolving-short-question-first-audit.json)
- [candidate-edits, state-first: local audit](candidate-edits-state-first-audit.json)
- [candidate-edits, question-first: local audit](candidate-edits-question-first-audit.json)
