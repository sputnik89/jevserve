# Real-decision sharing experiment plan

This records the design of the completed real-decision pilot. The [original project plan](history/original-project-plan.md) is preserved as historical context. See [research questions](research-questions.md) for the presentation table.

## Scope and inputs

Evaluate independent full-path batching, memory-efficient independent microbatching, within-request sharing, and combined sharing on the same real decisions. Initially reuse the frozen 100-decision Nemotron/Open-SWE pilot, preserving its 25 four-decision trajectories. The reconstructed input bundle is available under `data/jev-decisions/reconstructed-20261127/` with its verified request hash. Report each source separately and combined; record per-source elapsed time. This pilot was selected for long contexts and does not represent a random sample.

## Implementation sequence

1. Recover and verify the frozen inputs; audit candidate counts, full path lengths, exact common prefixes, and historical overlap.
2. Implement the memory-efficient independent baseline. Run full candidate paths in bounded groups with unnecessary KV retention disabled, then apply the original decision head once to the complete candidate set. Select and freeze microbatch policy on disjoint development trajectories.
3. Generalize the existing synthetic within-request executor beyond four candidates and state-only sharing. Match actual encoded state/question prefixes and handle ragged suffixes. Preserve candidate-private storage.
4. Extend the same within-request implementation with retained common-prefix KV from the previous completed request. Freeze history at entry and publish only after full success. Test 4,096 and 8,192 physical retained slots; candidate-branch history is a later extension.
5. Add scope-aware forward tests and provenance validation without changing old cross-request-only acceptance semantics.
6. Run the five-experiment matrix on one physical GPU. Only accepted comparisons support performance claims.
7. Add prompt-order comparisons after the main matrix passes. Add a separately frozen, trajectory-disjoint sample selected without length/reuse ranking before broader generalization.

## Measurement and acceptance

Pin NanoJev and tokenizer identities, FP32, TF32 disabled, request batch size one, seed zero, one warm-up and five measured replays. Use fresh worker processes, seeded experiment order, and one physical RTX 3090 for matched comparisons. Compile before timing, record setup separately, and clear historical KV after warm-up and at trajectory/replay boundaries. Timing includes tokenization, planning, KV operations, inference, decision heads, response conversion, and cleanup.

Report throughput, maximum allocated peak memory, reserved memory separately, per-source accuracy, paired accuracy differences, cold/follow-up timing, actual computed tokens, and historical reuse. Do not add within-request savings and historical reuse without accounting for overlap. Require identical decoded choices and maximum absolute probability error at most 1e-5 against the independent same-order reference for every measured replay. Keep OOM outcomes and failed attempts visible; never assign an OOM baseline a speedup.

## Deliverables

- A validated five-experiment matrix on real requests, with raw predictions and provenance.
- Per-source and combined throughput/memory/accuracy tables.
- Figures for independent → within-request → combined execution, cold versus follow-up timing, and cache capacity.
- An explicit statement of statistical, implementation, and sample-selection limitations.

The [matrix specification](../experiments/real-decision-sharing/configs/experiment-matrix.json) records names and controls. Input reconstruction, development selection, CUDA validation, and the performance matrix are complete. See the [results](../reports/real-decision-sharing/README.md) and [reproduction commands](../experiments/README.md#real-long-sequence-sharing).
