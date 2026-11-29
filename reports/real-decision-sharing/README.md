# Real-decision sharing: completed pilot

Both prompt-order evaluation matrices have finished. Results below use independently audited evidence; infeasible conditions retain their OOM outcomes.

## Performance and accuracy

| Prompt order | Execution | Requests/s | Peak allocated GiB | Accuracy | Maximum probability error | Status |
|---|---|---:|---:|---:|---:|---|
| state-first | Independent full batch | — | — | — | — | OOM |
| state-first | Independent microbatch (1) | 0.1454 | 2.644 | 40% | 0 | accepted |
| state-first | Within request | 0.3141 | 7.323 | 40% | 1.88e-06 | accepted |
| state-first | Combined, 4,096 slots | 0.3369 | 8.698 | 40% | 1.85e-06 | accepted |
| state-first | Combined, 8,192 slots | 0.3960 | 10.395 | 40% | 1.67e-06 | accepted |
| question-first | Independent full batch | — | — | — | — | OOM |
| question-first | Independent microbatch (1) | 0.1438 | 2.644 | 40% | 0 | accepted |
| question-first | Within request | 0.3115 | 7.323 | 40% | 2.38e-06 | accepted |
| question-first | Combined, 4,096 slots | 0.3348 | 8.698 | 40% | 2.03e-06 | accepted |
| question-first | Combined, 8,192 slots | 0.4033 | 10.395 | 40% | 2.5e-06 | accepted |

All accepted strategies have zero decoded-choice disagreements against the independent reference at the same prompt order, with probability error ≤ 10⁻⁵ across all five measured replays.

## Research questions

**state-first:** RQ1: within-request sharing provides **2.16×** throughput versus independent microbatching. RQ2: adding cross-request reuse changes within-request throughput by **+7.2%** at 4,096 slots and **+26.1%** at 8,192 slots; the paired accuracy difference between these execution strategies is zero for each source. RQ3: increasing capacity from 4,096 to 8,192 slots changes throughput by **+17.6%**. See memory and token counts for the associated cost and reuse.

**question-first:** RQ1: within-request sharing provides **2.17×** throughput versus independent microbatching. RQ2: adding cross-request reuse changes within-request throughput by **+7.5%** at 4,096 slots and **+29.5%** at 8,192 slots; the paired accuracy difference between these execution strategies is zero for each source. RQ3: increasing capacity from 4,096 to 8,192 slots changes throughput by **+20.5%**. See memory and token counts for the associated cost and reuse.

**RQ4:** changing from state-first to question-first changes 13/100 decoded choices. The paired accuracy difference is +0.0 percentage points (exploratory 95% trajectory-cluster bootstrap interval [-4.0, 4.0], 25 trajectories). Equal aggregate accuracy does not mean identical decisions.

| Matched execution | Question-first / state-first throughput |
|---|---:|
| Independent microbatch (1) | 0.989× |
| Within request | 0.992× |
| Combined, 4,096 slots | 0.994× |
| Combined, 8,192 slots | 1.019× |

## Per-source results

| Prompt order | Execution | Source | Requests/s | Correct / total | Accuracy |
|---|---|---|---:|---:|---:|
| state-first | Independent microbatch (1) | Nemotron-SFT-Agentic-v2 | 0.1001 | 12/52 | 23.08% |
| state-first | Independent microbatch (1) | Open-SWE-Traces | 0.2857 | 28/48 | 58.33% |
| state-first | Within request | Nemotron-SFT-Agentic-v2 | 0.2655 | 12/52 | 23.08% |
| state-first | Within request | Open-SWE-Traces | 0.3919 | 28/48 | 58.33% |
| state-first | Combined, 4,096 slots | Nemotron-SFT-Agentic-v2 | 0.2812 | 12/52 | 23.08% |
| state-first | Combined, 4,096 slots | Open-SWE-Traces | 0.4291 | 28/48 | 58.33% |
| state-first | Combined, 8,192 slots | Nemotron-SFT-Agentic-v2 | 0.3277 | 12/52 | 23.08% |
| state-first | Combined, 8,192 slots | Open-SWE-Traces | 0.5116 | 28/48 | 58.33% |
| question-first | Independent microbatch (1) | Nemotron-SFT-Agentic-v2 | 0.0990 | 12/52 | 23.08% |
| question-first | Independent microbatch (1) | Open-SWE-Traces | 0.2825 | 28/48 | 58.33% |
| question-first | Within request | Nemotron-SFT-Agentic-v2 | 0.2633 | 12/52 | 23.08% |
| question-first | Within request | Open-SWE-Traces | 0.3888 | 28/48 | 58.33% |
| question-first | Combined, 4,096 slots | Nemotron-SFT-Agentic-v2 | 0.2794 | 12/52 | 23.08% |
| question-first | Combined, 4,096 slots | Open-SWE-Traces | 0.4258 | 28/48 | 58.33% |
| question-first | Combined, 8,192 slots | Nemotron-SFT-Agentic-v2 | 0.3273 | 12/52 | 23.08% |
| question-first | Combined, 8,192 slots | Open-SWE-Traces | 0.5388 | 28/48 | 58.33% |

## Cold requests and follow-ups

Each cell reports the median across five replays of the mean request latency for that phase. Each replay contains 25 cold requests and 75 follow-ups.

| Prompt order | Execution | Cold latency (s) | Follow-up latency (s) |
|---|---|---:|---:|
| state-first | Independent microbatch (1) | 6.302 | 7.069 |
| state-first | Within request | 2.981 | 3.251 |
| state-first | Combined, 4,096 slots | 2.987 | 2.962 |
| state-first | Combined, 8,192 slots | 2.993 | 2.370 |
| question-first | Independent microbatch (1) | 6.377 | 7.144 |
| question-first | Within request | 3.006 | 3.278 |
| question-first | Combined, 4,096 slots | 3.012 | 2.980 |
| question-first | Combined, 8,192 slots | 3.017 | 2.300 |

## Token accounting

Counts are per complete 100-request replay and identical across measured replays. Computed tokens exclude padding; padded forward slots show the tensor positions submitted to the backbone. Historical reuse fraction divides historically reused tokens by the sum of one common trunk per request, including cold requests. It does not use all duplicated candidate paths as its denominator.

| Prompt order | Execution | Computed tokens | Padded forward slots | Within-request tokens avoided | Historical tokens reused | Historical reuse / request trunks | Peak retained slots |
|---|---|---:|---:|---:|---:|---:|---:|
| state-first | Independent microbatch (1) | 4,549,466 | 4,549,466 | 0 | 0 | 0.00% | 0 |
| state-first | Within request | 855,609 | 1,016,501 | 3,693,857 | 0 | 0.00% | 0 |
| state-first | Combined, 4,096 slots | 548,409 | 709,301 | 3,693,857 | 307,200 | 43.06% | 4,096 |
| state-first | Combined, 8,192 slots | 357,144 | 518,036 | 3,693,857 | 498,465 | 69.87% | 7,990 |
| question-first | Independent microbatch (1) | 4,549,466 | 4,549,466 | 0 | 0 | 0.00% | 0 |
| question-first | Within request | 855,609 | 1,016,501 | 3,693,857 | 0 | 0.00% | 0 |
| question-first | Combined, 4,096 slots | 548,409 | 709,301 | 3,693,857 | 307,200 | 43.06% | 4,096 |
| question-first | Combined, 8,192 slots | 330,351 | 491,243 | 3,693,857 | 525,258 | 73.63% | 7,990 |

## Scope, protocol, and provenance

This is a deliberately selected long-context pilot: 100 decisions from 25 real trajectories, comprising 52 Nemotron-SFT-Agentic-v2 and 48 Open-SWE-Traces decisions. Its reconstructed request SHA-256 is `cc2ae4dd3b2ca89526af617e8c2e388400a031e230d66ecb73dbd9b0c54b631f`. Development contains 16 decisions from four disjoint trajectories. Microbatch size 1 was frozen after comparing sizes 1/2/4/8 on development; all four passed output equivalence.

The model and tokenizer are pinned NanoJev; all runs use FP32 with TF32 disabled and the same physical RTX 3090. Each measured condition uses a fresh worker, one warm-up, and five measured replays. Throughput is the median whole-replay rate; memory is the maximum allocated peak. Timing includes tokenization, planning, KV operations, inference, decision heads, and cleanup. Independent execution uses SDPA; shared execution uses an SDPA trunk and the same paged FlexAttention candidate-suffix backend for within-request and combined sharing.

Candidate-private suffixes remain isolated. Combined sharing consults only the previous completed request, freezes lookup at request entry, publishes history only after success, and resets history at trajectory and replay boundaries. Historical capacity counts retained token slots, not total GPU memory. The synthetic fixtures validate correctness only; no synthetic performance result enters this pilot.

The original state-first allocation timed out after all four feasible workers saved five measured replays and full batching recorded OOM. Its evidence was subsequently recovered and independently accepted; the timeout receipt is preserved. Question-first workers ran in separate sequential allocations using the identical frozen source archive. An earlier tuning submission was rejected by the cluster quota, and that failure receipt is also retained. Frozen manifests and raw outputs were not rewritten.

The source archive SHA-256 is `bc269c3f57c60d517279027d088ec4e0ba8c7f2145bdab2bba207458f8ddc366`. Audits check hashes, model/runtime/GPU identities, full output probabilities, decoded choices, metrics, and historical-prefix provenance against the exact tokenized inputs. Performance comparisons are descriptive repeated measurements on this selected pilot; broader generalization requires a separately frozen trajectory-disjoint sample.

### Evidence

- [state-first-independent-audit.json](state-first-independent-audit.json)
- [question-first-independent-audit.json](question-first-independent-audit.json)
- [Paired prompt-order reference comparison](prompt-order-comparison-final.json)
- [source.tar.gz](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/source.tar.gz)
- [selection.json](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/selection.json)
- [status-final.json](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/status-final.json)
- [Final cluster accounting; no queued or running jobs](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/cluster-accounting.json)
- state-first, Independent full batch: [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-pipeline-01/evaluation-state-first/results/evaluation/experiments/full-path-batching/state-first/)
- state-first, Independent microbatch (1): [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-pipeline-01/evaluation-state-first/results/evaluation/experiments/full-path-microbatching/state-first/)
- state-first, Within request: [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-pipeline-01/evaluation-state-first/results/evaluation/experiments/within-request-sharing/state-first/)
- state-first, Combined, 4,096 slots: [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-pipeline-01/evaluation-state-first/results/evaluation/experiments/within-and-cross-request-sharing/cache-4096/state-first/)
- state-first, Combined, 8,192 slots: [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-pipeline-01/evaluation-state-first/results/evaluation/experiments/within-and-cross-request-sharing/cache-8192/state-first/)
- question-first, Independent full batch: [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/full-path-batching/results/worker/)
- question-first, Independent microbatch (1): [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/full-path-microbatching/results/worker/)
- question-first, Within request: [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/within-request-sharing/results/worker/)
- question-first, Combined, 4,096 slots: [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/combined-cache-4096/results/worker/)
- question-first, Combined, 8,192 slots: [saved worker evidence](../../runs/real-decision-sharing/20261127-real-sharing-question-first-02/combined-cache-8192/results/worker/)
