# Prefix sharing

The [synthetic experiment](synthetic/) measures when sharing a prefix becomes faster than batching.
The [short](short/) and [long](long/) experiments test how much additional work JevServe can save by reusing text across requests.
The short and long studies share a [runner](runner.py) and an [offline verifier](verify_saved.py).
The synthetic study varies only the state length and disables history.
See the [reproduction guide](../README.md#prefix-sharing).

## Reference metrics

| Reference | How to match a new run |
|---|---|
| [Synthetic](synthetic/metrics.json) | Match `cells` by `state_tokens` in `results.json`. Each cell pairs full batching with prefix sharing. |
| [Short](short/metrics.json) | Match `completed` entries by workload, order, strategy and cache size in `status.json`. Compare `audit.metrics` for all 15 configurations. |
| [Long](long/metrics.json) | Match the keys under `experiments` in `metrics.json`. Full batching ran out of memory on the RTX 3090. The other four conditions passed. |

The short and long references use state-first prompts. For each successful condition, `tokens` gives counts per replay. Historical reuse is `historical_reused_tokens / prefix_tokens`. The cold and follow-up latencies in `phase_mean_latency_seconds` are medians of five replay means.

For `public-eval`, rounding cold latencies directly to two decimal places gives 28.10 ms for full batching and 49.15 ms for combined sharing with 8,192 cache tokens. Use the full precision in the reference file to avoid rounding twice.

## Research questions

| RQ | Experiment and sharing scope | Short-sequence coverage | Real long-sequence coverage | Metrics |
|---|---|---|---|---|
| **RQ1: How much does within-request sharing help?** | Compare independent full batching, independent microbatching, and **within-request sharing only**. **Cross-request sharing is disabled in every condition.** | **Completed:** within-request-only sharing is slower than independent full batching on public questions, short evolving states, and candidate revisions at both prompt orders. | **Completed:** within-request sharing achieved **2.16 to 2.17× throughput** over independent microbatching; full independent batching ran out of memory. | Throughput, latency, peak GPU memory, computed tokens, output equivalence. |
| **RQ2: How much additional benefit does cross-request sharing provide?** | Compare **within-request sharing only** against **combined within- and cross-request sharing**. Both conditions share within each request; the second additionally reuses history across requests. | **Completed:** adding cross-request sharing improves the controlled evolving/revision workloads but slows public evaluation relative to within-request-only. Predictions and accuracy are preserved at fixed order. These are new combined-sharing measurements, not historical cross-request-only results. | **Completed:** adding cross-request sharing improved throughput **7.2% to 7.5%** at 4,096 retained slots and **26.1% to 29.5%** at 8,192 slots. | Incremental throughput gain, cold/follow-up latency, memory, historical reuse, accuracy, prediction equivalence. |
| **RQ3: How much history should we retain?** | Compare different retained KV capacities under **combined within- and cross-request sharing**, holding other settings fixed. | **Completed:** 4,096 and 8,192 slots retain identical history and have identical computed-token counts and peak memory. Both exceed all eligible short prefixes; no extra reuse benefit. | **Completed:** 4,096 → 8,192 slots improved throughput **17.6% to 20.5%**; peak memory increased **8.698 → 10.395 GiB**. | Throughput, historical reuse, retained KV size, peak GPU memory. |

The short matrix runs five modes on each of three streams
(128 public questions, 60 evolving requests and 12 candidate revisions). The long matrix uses
100 decisions from 25 trajectories, with 52 Nemotron-SFT-Agentic-v2 and 48 Open-SWE-Traces
decisions. The ranges above include exploratory question-first measurements.
The reference runs used microbatches of 8 for short inputs and 1 for long inputs. Check the size
chosen in each new tuning run before comparing performance.

**Required validation:** compare each condition with an independent reference at the same prompt order. Require zero decoded-choice disagreements and maximum absolute probability error ≤ 1e-5; equal aggregate accuracy alone is insufficient. Report per-source accuracy. Preserve complete candidate sets and candidate-private suffix isolation. For combined sharing, freeze historical lookup at request entry, publish history only after complete success, reset at trajectory/replay boundaries, and clean up failures. Validate actual forward computation and saved provenance. Small synthetic correctness fixtures remain separate from performance evidence.

**Measurement protocol:** pinned NanoJev checkpoint; FP32; TF32 disabled; one whole request at a time; matched comparisons on the same physical RTX 3090; fresh worker per condition; one warm-up and five measured replays. Throughput is the median whole-replay rate, and memory is the maximum allocated peak across measured replays. Clear historical caches after warm-up and at trajectory/replay boundaries. Include tokenization, planning, KV operations, inference, decision heads, and cleanup in timing. Record source-specific elapsed time for per-source throughput. Retained-token limits are not total GPU-memory limits.

**Interpretation:** this pilot deliberately selects long sequences. Report it as a long-context pilot, retain OOM outcomes without assigning speedups, and do not double-count historical reuse and within-request savings. Broader generalization requires a separately frozen, trajectory-disjoint sample selected without ranking by length or observed reuse.
