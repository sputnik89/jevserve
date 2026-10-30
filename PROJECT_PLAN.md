# JevServe: Execution Planning for Structured Decision Inference

**Status:** Proposed course project; hypotheses and evaluation targets are not measured results.  
**Updated:** October 29, 2026.
**Starting point:** Fresh implementation and fresh experiments; all pre-existing project artifacts are obsolete.  
**Resources:** One RTX 3090 with 24 GB GPU memory, subject to confirmed course-cluster access.  
**Target completion:** December 17, 2026.

## 1. Project summary

This project has two stages:

1. **Benchmark and characterize different execution strategies** for structured decision-model inference. Establish how request structure affects request throughput and GPU memory cost while measuring request accuracy, and explain when each strategy performs well.
2. **Design and evaluate a lightweight execution planner based on those observations.** The planner selects an execution strategy and, if justified by the measurements, a microbatch configuration for each request.

NanoJev is the initial candidate implementation testbed. Select and independently verify its public source revision, checkpoint, and input/output contract during setup; previous local downloads and metadata are not authoritative. Its game application does not define the systems problem: the workload consists of states, questions, and candidate answers, regardless of domain. Once selected, keep model weights, decision heads, input semantics, and the output contract fixed across experiments.

Prefix sharing is an execution mechanism within the study. The proposed research contribution is an experimentally supported account of strategy trade-offs and a planner derived from those findings. A complex planner is warranted only if the benchmark reveals meaningful and predictable variation in the best execution strategy.

## 2. Motivation and research questions

A decision request provides a state, one or more questions, and the possible answers to each question. NanoJev encodes candidate paths and produces probabilities directly, without generating answer text token by token.

A request may contain substantial repeated input. Each candidate can share its state and question with other candidates. However, eliminating repeated tokens does not necessarily minimize execution time. GPU utilization, padding, attention kernels, cache handling, intermediate tensors, kernel launches, and CPU preparation can change the outcome.

For example, ordinary batching might be competitive on a short state with two candidates, while prefix reuse might help a long state with many candidate paths. These are hypotheses to test, not assumed facts.

### Primary research questions

**RQ1: How does request structure affect request throughput and GPU memory cost across execution strategies, and do those strategies preserve request accuracy?**

**RQ2: Can observations from RQ1 support a lightweight planner that improves request throughput under a memory budget while preserving request accuracy and model outputs on unseen requests?**

### Supporting questions

- Which features explain performance: state length, question count, candidate count, length variation, prefix reuse, or padding?
- When does the overhead of sharing outweigh the computation it saves?
- How much does microbatch selection matter relative to execution strategy?
- Does the best plan change under a tighter memory budget?
- How much of the available benefit can a simple rule capture?
- Does the planner preserve performance on workload shapes outside its profiling set?

### Working hypotheses

| ID | Hypothesis | Evidence needed |
|---|---|---|
| H1 | Different strategies win in different regions of the workload. | Reproducible changes in the winning strategy, with differences exceeding measurement noise. |
| H2 | Request structure predicts those changes sufficiently well. | Accurate selection on held-out shape combinations and real requests. |
| H3 | Planning produces a net benefit after its overhead is counted. | Higher request throughput than a development-selected, well-tuned fixed policy on the same complete workload. |
| H4 | A memory-aware policy respects capacity without reducing request accuracy. | Measured peak memory, complete replays under declared budgets, and preserved request accuracy/output equivalence. |

If H1 is unsupported, retain the characterization result and use a fixed strategy or simple fallback. Do not manufacture complexity to justify a planner.

## 3. Scope and correctness contract

### Core scope

- One GPU and one resident model checkpoint.
- A freshly verified NanoJev source/checkpoint pair, with exact revisions and file hashes recorded in new experiment metadata.
- Planning starts with independent requests, followed by bounded offline batches for the fixed-memory-budget experiment.
- Identical tokenized paths and candidate ordering across strategies.
- Original decision heads and complete output distributions.
- Ordinary path batching and cached-prefix execution as the minimum comparison.
- Packed-tree execution if implementation time and GPU support permit.
- A fixed precision policy for performance comparisons; separate FP32 and BF16 correctness checks.

### Deferred extensions

- Online arrival scheduling, asynchronous concurrent serving, and dynamic cross-request batching beyond the bounded offline experiment.
- Persistent prefix caches across independent requests or agent steps, except the separately scoped fixed-question/evolving-state experiment described below.
- A second compatible model or backbone.
- New custom GPU kernels.
- Multiple GPUs or model offloading.

### Outside the project

Model post-training, expert routing, candidate pruning, early exits, and approximate answer generation are outside this plan. They would introduce separate quality questions and obscure the execution-planning study.

Exact reuse requires compatible causal computation: the reused prefix must have the same tokens, positions, attention relationships, and model configuration. This project does not claim applicability to arbitrary bidirectional decision models or access to proprietary Jev internals.

The contract is mathematical equivalence up to declared floating-point tolerance, not guaranteed bitwise identity across kernels. Every strategy must return the same question IDs, candidate IDs, and probability-vector structure. All candidates must participate in the original decision head even if their backbone representations are computed in separate microbatches.

## 4. Fresh implementation and experiment foundation

Treat all pre-existing project code, configurations, dependency environments, adapters, dataset manifests, downloaded checkpoints, cached responses, test outputs, and benchmark results as obsolete. None is an accepted implementation dependency, baseline, or evidence for this plan. This document records the current agreed research design; the older proposal and implementation documents do not override it.

Create the implementation and experiments from a fresh, explicitly verified foundation:

1. Verify GPU access and establish a new reproducible software environment.
2. Select the model source and checkpoint from authoritative public releases; verify compatibility and record exact revisions, file hashes, tokenizer, and model configuration.
3. Define the request schema, tokenization rules, answer-decoding rules, and reference executor against that selected release.
4. Build new dataset loaders and synthetic generators, with fresh splits, manifests, provenance, and content hashes.
5. Implement correctness tests and the three-metric replay harness, including allocation and internal pool-occupancy accounting.
6. Implement the alternative executors and bounded offline request batching.
7. Collect fresh Stage 1 profiles, then design and evaluate the planner on new held-out workloads.

External libraries and upstream model implementations may be adopted after independent review and version pinning. This is not a requirement to reimplement a transformer or GPU library from scratch. It is a requirement to establish dependencies afresh rather than inheriting the obsolete checkout's assumptions or artifacts.

Write new run artifacts to clearly identified directories and record their provenance. Do not import prior results into the new benchmark. Keep saved-response caching outside timed execution so every measured request performs actual inference. Older files may remain on disk as historical material; their removal is not required by this plan.

**Implementation setup:** The fresh [benchmark harness](benchmark/README.md) supplies request validation, frozen workloads, the three-metric replay runner, memory-accounting hooks, and isolated batching sweeps. The [GPU quick start](benchmark/GPU_QUICKSTART.md) provides pinned NanoJev P0 and state-prefix P1 executors, a verified-release downloader, reproducible Linux environment, labeled dataset loaders, and token-calibrated synthetic generation. A P0 development pilot and the full-checkpoint CUDA tests have run on the course RTX 3090. P1 implements state-only sharing with reference-counted physical KV pages and compiled FlexAttention, and defaults to FP32. Its 46-test GPU suite and matched FP32 development/long-prefix pilots passed; the long pilot reduced allocated memory from 17.94 GiB for copied P1 to 4.08 GiB for paged P1. A historical copied-P1 BF16 development decision mismatch is retained as a failed acceptance case. Compare strategies only at matching precision after workload-specific equivalence checks. The CPU demo and tiny-model tests are integration checks; packed-tree execution and the planner remain to be implemented.

## 5. Stage 1: Execution strategies

**Additional controlled experiment:** [Prompt order and prefix sharing on evolving states](benchmark/ORDERING_EXPERIMENT.md) crosses state–question–candidate/question–state–candidate with independent execution/exact-prefix reuse across consecutive reads. Questions remain fixed while deterministic writes evolve states across five domains; optional query switching tests recurrence. Both cached conditions use the same bounded, single-entry policy and invalidate from the first token mismatch. Accuracy is scored against each read's current state, including first/later reads after answer changes and obsolete-answer errors. Different prompt orders may produce different answers; caching must preserve the same-order independent result. Two FP32 GPU pilots passed these cache gates; broader accuracy and performance studies remain outstanding.

### P0: Independent-path batching

Encode each state–question–candidate path independently using ordinary causal attention. Batch paths with padding and gather the final candidate representations for the original decision head.

This is both the reference behavior and a serious performance baseline. Study reasonable microbatch sizes and length bucketing; do not compare an optimized sharing implementation only against an unnecessarily slow default configuration.

### P1: Cached-prefix execution

Encode a state prefix once, retain its attention keys and values, then execute question and candidate suffixes against the appropriate cached prefixes. Preserve each path's positions and causal visibility.

Begin with the simplest correct implementation using supported attention operations. Include cache construction, expansion or copying, suffix execution, and gathering in the throughput measurement. Account for physical copies in the memory breakdown; logical reuse does not automatically imply physical memory sharing.

The current P1 uses 128-token pages: state prefix pages are immutable and shared, suffix pages are private, and each layer attends directly to physical KV storage. The pool retains its high-water capacity between requests while clearing page ownership and contents' visibility. One temporary prefill-to-pool copy remains; no prefix KV is duplicated per candidate. Full-workload warm-up includes compilation.

An initial implementation may share only state prefixes or complete state–question prefixes. Label its sharing level precisely. Add hierarchical state-and-question sharing only when justified by the experiment and schedule.

### P2: Packed-tree execution

Represent the request as a tree of shared prefixes and branches. Each token attends to its own causal predecessors and ancestors, never sibling branches. Position IDs follow the original path rather than the token's index in the packed array.

Use an efficient structured-mask implementation if available. A dense quadratic mask may serve as a small correctness reference, but its limitations must be visible in performance results. Packing, mask preparation, and leaf gathering are included in measured execution. Separate initial compilation/warm-up from steady-state runs using the common protocol.

### Configurations and fairness

A physical plan consists of an execution strategy plus a small set of supported settings, such as path microbatch size. The fixed-budget experiment also controls the number of independent requests in each offline batch. Request batch size and internal path microbatch size are different settings. Start with a bounded search rather than arbitrary tuning.

- Use the same checkpoint, token IDs, output heads, precision, and device.
- Select and document parameter-storage dtype and computation dtype in the fresh reference configuration. Apply the same policy to every strategy; do not infer it from an obsolete predictor or compare FP32 storage against BF16 storage without explicitly defining that experiment.
- Give each strategy the same development workload and a documented tuning budget.
- Include small microbatches that can serve as a conservative fallback.
- Restore original output ordering after sorting or grouping paths.
- Report unsupported shapes, compilation failures, and out-of-memory cases rather than silently dropping them.

## 6. Stage 1: Workload design

### Controlled synthetic requests

Begin with a 27-cell choice-question sweep:

| Feature | Initial values |
|---|---|
| State length | Approximately 64, 512, 2,048 tokens |
| Questions per state | 1, 4, 16 |
| Candidates per question | 2, 8, 32 |

Hold question and candidate lengths approximately constant during this first sweep. Measure actual lengths after the exact model tokenization and wrappers are applied. Use several payload seeds or templates per shape so conclusions do not depend on one content instance.

After the initial sweep, add targeted experiments:

- Longer states and wider candidate sets within the checkpoint's supported limits.
- Unequal question lengths and candidate lengths.
- Unequal candidate counts across questions.
- Boolean and ordered-score requests.
- Shapes with similar total token counts but different sharing opportunities.
- Shapes with similar reuse ratios but different absolute sizes.
- Feasible cases close to memory limits.

Expand around strategy crossover regions and observed failures. Avoid an exhaustive Cartesian product before determining which dimensions matter.

Synthetic workloads measure execution behavior and output equivalence. They do not establish task accuracy. Overlength requests must be marked invalid or rejected consistently; they must not be silently truncated.

### Real requests

Candidate datasets include ARC-Easy, BoolQ, SST-2, HellaSwag, and Banking77. Select the final suite after fresh checks of accessibility, licensing, labels, split definitions, and coverage of request shapes. Build new configurations and loaders; no previous preset or sample size is binding. Independently verified NanoJev test/OOD decision inputs may be included as an additional workload.

The selected real workloads should provide realistic content, lengths, and candidate distributions. Inspect their actual structure: many generic examples may not naturally contain several questions sharing one state. Report synthetic multi-question experiments separately and do not create apparent sharing by relabeling unrelated examples as one document.

Original game decision inputs are useful for output-equivalence checks. Full game trajectory replay is optional; a numerical change can affect a sampled action and an entire trajectory, so gameplay alone is not an adequate low-level correctness test.

### Structural features

Record the following for each request:

- State count and question count.
- Actual encoded path count and candidate counts per question.
- State, question, and suffix token-length statistics.
- Total tokens across independent paths.
- Unique tokens in the exact prefix-tree representation.
- Longest path, length variation, and padding introduced by each batching policy.
- Sharing ratio: total independent-path tokens divided by unique tree tokens.
- Question type and the active precision/memory configuration.

Count computation paths from the freshly verified tokenizer/executor output, not from the number of answer probabilities. Inspect the selected release's Boolean encoding explicitly; two output probabilities do not necessarily imply two encoded paths.

## 7. Benchmark metrics and implementation protocol

The benchmark reports **only three metrics: request throughput, GPU memory cost, and request accuracy**. All comparison tables, figures, and ablations use these metrics. Execution-equivalence tests and failure logs validate experiments; they are not additional benchmark metrics.

### Benchmark unit

One request is one frozen input payload containing its state or states, questions, and candidates. A request completes when every required answer is available in the original schema. Questions, candidate paths, and microbatches do not count as requests. Preserve input contents, request boundaries, and workload mixtures across strategies, even when several requests are processed in a batch.

### Metric 1: Request throughput

**Request throughput = completed requests / total measured wall-clock seconds.**

Replay a fixed workload with the model already loaded and requests continuously available. Measure from immediately before the first request enters tokenization until the last response is ready; synchronize GPU work at the boundaries. Include tokenization, packing, transfers, planning, execution, and response conversion. Exclude dataset loading, model loading, initial compilation, and warm-up from the steady-state measurement. Disable saved-response reuse.

A completion requires a valid, full response, independently of whether its answers are correct. Failed and partial responses do not count as completions; their execution and recovery time remains in the denominator. Mark incomplete runs and do not declare them winners over complete runs. Keep completed/attempted counts in experiment metadata.

Compute throughput from total elapsed time, not from an average of reciprocal per-request durations. Repeat complete replays and report median throughput with uncertainty. Batch size and concurrency are stated experimental settings, not extra metrics.

### Metric 2: GPU memory cost

Report **peak allocated GPU memory in GiB** as the main memory number, together with a breakdown explaining what occupies that memory. The breakdown must distinguish the memory acquired by the executor from the portion actively occupied by useful request data.

| Memory component | What to account for |
|---|---|
| Model and persistent execution buffers | Weights and required long-lived execution buffers, excluding request-cache pool capacity reported below |
| Request-state storage | Prefix KV tensors, candidate representations, and other retained request data; distinguish occupied storage from unused capacity in preallocated pools |
| Temporary execution storage | Input tensors, intermediate activations, attention masks, packing buffers, and workspace |

Use non-overlapping storage categories and count shared backing storage once. A tensor view does not constitute another allocation. Track allocations and releases over time; a memory breakdown at the overall peak must use simultaneous values. Do not add the independent peak of each component.

**Allocation footprint versus pool occupancy.** For an executor using PyTorch-managed storage, obtain the allocation high-water mark with `torch.cuda.max_memory_allocated()` after resetting peak statistics. Include pools and persistent buffers even when allocated before the measured replay. A preallocated tensor pool counts in full toward allocated memory, whether or not its slots contain request data. Instrument each custom pool separately to record occupied physical blocks/bytes, free capacity, and capacity unavailable because of padding or reservation. Do not assume that subtracting a post-warm-up baseline reveals request memory: it would hide an already allocated cache pool.

For example, an 8 GiB cache pool may hold 6 GiB of request data without sharing and 3 GiB with sharing. The allocation footprint stays at 8 GiB. Internal occupancy accounting reveals the saving, and a fixed-budget batching experiment tests whether the freed space supports more work. Pool occupancy is a breakdown of memory cost, not another overall score.

**Implementation lessons from PagedAttention.** Figure 2 separates useful KV token states from reservation and fragmentation; Figure 15 measures sharing savings by physical blocks avoided relative to execution without sharing. Adopt this distinction between useful storage and allocated capacity. For a matched request or batch, count shared physical blocks once and compare with the same logical data stored without sharing. Treat that comparison as a memory breakdown, not a substitute for total memory measurement. [PagedAttention paper, Figures 2 and 15](https://arxiv.org/html/2309.06180v1)

Do not assume that KV storage dominates decision inference. Temporary activations, padding, or tree masks may be the larger cost. Measure which component matters for each strategy.

**Capacity validation.** PyTorch allocation counters exclude some CUDA/runtime allocations. Record allocator-reserved memory and sampled process GPU usage to check the declared budget and account for storage outside PyTorch. Do not add these overlapping readings together, and do not equate allocator reservation with occupied KV blocks. Sampling can miss short peaks. If an executor uses substantial non-PyTorch storage, instrument it and disclose the accounting boundary instead of comparing a partial footprint against a complete one. Document this limitation beside the memory result. [PyTorch memory accounting](https://docs.pytorch.org/docs/2.14/notes/cuda.html#memory-management)

Use a fresh worker per strategy/configuration and the same warm-up policy. Release warm-up responses and request-specific cache contents while retaining required pools and execution buffers. Report the largest measured allocation peak across replays. An out-of-memory run is infeasible, not a missing row. CPU RAM and disk storage are outside this GPU-memory study; offloading remains outside scope.

### Metric 3: Request accuracy

**Request accuracy = labeled requests with every required answer correct / all labeled requests attempted.**

Use request-level exact match: every question must match its gold label. A one-question request reduces to ordinary classification accuracy. Failed, malformed, missing, and partially answered requests count as incorrect. Define answer decoding in the new benchmark: use argmax for choices and a documented Boolean threshold consistent with the selected task/model contract. Freeze that threshold and tie handling before evaluation.

Measure accuracy on unique held-out requests, without treating timing repetitions as independent accuracy samples. Report per dataset and question-count group, because all-answers-correct accuracy is stricter for larger requests. Any combined result uses a frozen workload mixture.

The initial labeled accuracy suite contains choice and Boolean tasks. Ordered-score inputs without an established discrete correctness rule remain outside that accuracy aggregate. Unlabeled synthetic requests have accuracy **N/A**. Do not substitute agreement with NanoJev for correctness against gold labels or introduce additional quality metrics into this benchmark.

### Two complementary experiments

| Experiment | Controlled conditions | Purpose |
|---|---|---|
| A. Fixed workload and batching | Same requests, order, batch size, precision, and device across strategies; begin with batch size 1 | Compare throughput, peak memory, and accuracy for identical work |
| B. Fixed GPU memory budget | Same workload and precision; every strategy receives the same declared budget and batch-size tuning allowance | Test whether more efficient memory use supports higher request throughput without changing accuracy |

For Experiment B, add a bounded offline request-batching sweep, initially trying batch sizes 1, 2, 4, and 8 where feasible. Process several independent requests in one batch while retaining their original identities and candidate groups. Use the same generic batching policy for all strategies. This requires no new arrival scheduler, persistent cross-request cache, or production server.

Choose feasible batch sizes and other settings on development workloads, then freeze them for held-out evaluation. Report the three metrics at each tested configuration; mark infeasible configurations. For each budget, compare development-selected configurations and plot request throughput against the budget, accompanied by measured memory and accuracy. Batch size is configuration metadata. Do not claim a device-wide maximum beyond the tested configurations.

Specify whether a budget caps allocator-managed storage or total process memory, and allow for runtime overhead. Validate it with the relevant measurements and actual execution. Merely setting a nominal pool size is not proof that total GPU usage fits. A serial-only experiment cannot establish that saved memory enables larger batches; do not make that claim without Experiment B.

### Common validation and reporting rules

Before benchmarking, test token paths, positions, candidate identities, and complete output distributions against the reference. Freeze FP32/BF16 tolerances using development cases. These are implementation acceptance tests: unchanged request accuracy alone can hide different probabilities or different mistakes. Keep diagnostic details in test logs rather than expanding the benchmark scorecard.

Use an exclusive GPU where possible, warm each execution path consistently, randomize or interleave replay order, and freeze the repetition protocol after a pilot. Clear request-specific cache contents between independent batches; do not flush the allocator inside the timed loop. Preserve failures and retry time. Record workload, precision, batch size, budget, and test status as experiment metadata.

### Standard result table

| Strategy / planner | Request throughput (requests/s) ↑ | Peak allocated GPU memory (GiB) ↓ | Request accuracy (%) ↑ |
|---|---:|---:|---:|
| Independent-path batching | measured | measured | measured or N/A |
| Cached-prefix execution | measured | measured | measured or N/A |
| Packed-tree execution, if implemented | measured | measured | measured or N/A |
| Observation-driven planner | measured | measured | measured or N/A |

Place the memory-component/pool-occupancy breakdown alongside this table when explaining memory behavior. State the workload, batching configuration, memory accounting boundary, completed/attempted counts, and correctness-test status in its caption. Do not add latency, kernel timing, oracle regret, or agreement-rate columns.

## 8. Stage 1 analysis and decision gate

Produce throughput winner maps over request shapes, throughput-versus-memory plots, and the three-metric table for each real workload. Explain memory behavior with occupied request storage, pool capacity, and temporary storage. Only strategies that pass implementation acceptance tests and complete the workload are eligible winners.

Investigate why crossovers occur. Candidate explanations include padding waste, prefix tensor copies, small kernels, launch overhead, memory pressure, and inefficient packed attention. Use code inspection and memory accounting to explain the measured throughput differences; no separate timing scorecard is required.

Define near-ties using uncertainty across repeated throughput measurements. Do not force a unique winner when differences are indistinguishable from noise.

At the end of Stage 1, choose the simplest justified Stage 2 design:

| Observation | Design implication |
|---|---|
| One strategy dominates | Fixed strategy with a conservative feasibility fallback |
| A stable one- or two-feature boundary exists | Threshold rule or small decision tree |
| Several structural features interact | Lightweight execution-cost and memory estimators |
| Microbatch choice dominates | Plan selection should include microbatch configuration |
| Winners are noisy and gains are tiny | Prefer a robust fixed policy and report the limitation |

This gate is mandatory. The planner architecture is intentionally not fixed in advance.

## 9. Stage 2: Observation-driven planner

### Inputs and outputs

The planner consumes structural features available before executing the model, the precision configuration, and the memory budget. It returns a supported strategy and configuration. In the bounded batching experiment, expose batch composition as an input and choose one strategy for the prepared batch. Initially select request batch size on development data; make it a planner-controlled choice only if Stage 1 justifies that extension.

It must not use gold labels, predictions from all strategies, or held-out measured runtimes at inference time.

### Candidate design

The planner objective is higher request throughput under a declared memory budget, subject to preserved request accuracy and output equivalence. At concurrency 1 with a fixed complete workload, maximizing throughput is equivalent to minimizing its total execution time. If Stage 1 supports cost modeling, estimate per-request execution time and peak memory for each plan and choose the fastest predicted feasible option using a development-selected safety margin. Runtime estimates may be internal planning tools; the external evaluation reports only request throughput, GPU memory cost, and request accuracy. For a multi-request batch, estimate the cost of the batch directly; do not assume it is the sum of isolated request costs. Memory feasibility must account for allocator/runtime overhead as described in Section 7. Use a conservative supported fallback or return an explicit feasibility failure when no plan is considered safe.

Start with a lookup rule, simple regression, or shallow decision tree. A learned estimator is justified only if it improves on a simple heuristic enough to offset its complexity and overhead. Fitting a performance estimator does not change or retrain the decision model.

Keep the plan space small and versioned. When execution backends, precision, or hardware change, the profile and planner version must change or be revalidated.

### Planning overhead

Include feature extraction, estimator evaluation, configuration selection, and fallback work in the throughput measurement window. Features requiring expensive tree construction must pay that cost even when the selected plan ultimately uses ordinary batching.

If runtime recovery from a wrong memory prediction is implemented, include the failed attempt and retry in elapsed time and peak memory. A request counts as completed only when its full response is available. Preserve failure annotations; do not time only the successful retry.

## 10. Stage 2 evaluation

### Profiling and evaluation separation

Divide workloads into profiling, development, and held-out evaluation sets before fitting the planner. Split by payload or source example and by shape combinations. Repetitions of one request must remain in the same partition.

Evaluate both interpolation to unseen combinations within the profiled range and a separately labeled extrapolation set beyond it. Preserve a real-workload evaluation set that is not used to select thresholds or tune the planner.

### Baselines

1. Each fixed execution strategy with development-tuned settings.
2. The best fixed policy selected using development data and frozen before testing.
3. A simple structural heuristic based on the Stage 1 findings.
4. The proposed planner.
5. An offline per-request oracle over the same feasible candidate plans.

The oracle selects retrospectively from measured runtimes. It is an optimistic diagnostic bound, not an executable competitor. Estimate its plan runtimes with repeated measurements and avoid choosing winners from a single noisy minimum. Include a conservative fallback policy in fixed baselines where appropriate, so memory adaptation is compared fairly.

### Main comparisons

Use the same three-metric scorecard as Stage 1:

1. **Request throughput:** compare the planner with fixed strategies, the development-selected best fixed policy, a simple heuristic, and the offline oracle. Report throughput improvement on identical complete replays, with planning overhead included.
2. **GPU memory cost:** compare peak allocated memory and the component/pool-occupancy breakdown. Use Experiment A for identical batching and Experiment B for a fixed memory budget with development-selected batch settings. Validate capacity using the declared accounting boundary.
3. **Request accuracy:** compare exact-match request accuracy on the same unique labeled requests. An exact executor is expected to preserve it; this project does not claim to improve the trained model's answer quality.

Show results per workload family and for a frozen mixed-workload replay. Calculate mixed throughput as total completed requests divided by total elapsed time, not an average of per-family throughput values. Shape-extrapolation and memory-constrained tests use these same metrics. Output-equivalence failures and incomplete replays invalidate winner claims and must be visible beside the results.

The oracle appears only as an optimistic throughput reference. For serial replay, derive it from measured feasible per-request plans. For a fixed batch composition, derive it from feasible per-batch plans. Do not sum isolated-request timings to estimate batched throughput, and do not claim an oracle over untested batch partitions. Its selection uses retrospective measurements and has no deployable planning overhead.

### Ablations

Use ablations that test specific explanations:

- Total token count alone versus structural sharing and length features.
- Fixed microbatch size versus joint strategy/configuration selection.
- Heuristic versus fitted cost model, if both are implemented.
- Memory-aware selection versus execution-cost-only selection on safely bounded cases.
- Fixed request batch size versus development-tuned batch size under the same memory budget. All throughput results include planner overhead.

If only two strategies are implemented, state that the oracle and conclusions cover those two. Do not imply optimality over unimplemented engines or kernels.

## 11. Related work and positioning

Prefix sharing and inference cost modeling are established ideas. The project must position itself against relevant work rather than claiming the first inference engine for decision workloads.

- [Hydragen: High-Throughput LLM Inference with Shared Prefixes](https://arxiv.org/abs/2402.05099), Juravsky et al., 2024, develops exact shared-prefix attention and supports hierarchical sharing. Tree-shaped reuse alone is not a novelty claim.
- [PrefillOnly: An Inference Engine for Prefill-only Workloads in Large Language Model Applications](https://arxiv.org/abs/2505.07203), Du et al., 2025, studies discriminative workloads, memory optimization, prefix caching, and scheduling. It is a central comparison for this project.
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), Kwon et al., 2023, motivates separate accounting of allocated capacity, useful request storage, and sharing, followed by a fixed-capacity throughput experiment.
- [NanoJev model release](https://huggingface.co/C-Tianyu/NanoJev) is a candidate source for the testbed; select and verify the exact source/checkpoint pair during fresh setup.

The tentative distinction is selecting a physical execution plan for an explicitly structured, multi-question, multi-candidate request. This is different from merely scheduling requests, but the distinction still requires a focused literature review and empirical evidence.

Where an external engine can execute the same backbone and decision head with matching semantics, compare it under equivalent conditions. If integration is infeasible, explain the limitation and use documented, reproducible strategy implementations. Comparisons against a different model, generated answers, or publicly reported latency are contextual references, not controlled speedup baselines.

One checkpoint and one GPU support conclusions about that evaluated configuration. Broader model or hardware claims require additional experiments.

## 12. Deliverables and tentative paper structure

### Deliverables

- A versioned request generator and frozen real-request manifests.
- Correct reference and alternative executors.
- A replay harness reporting the three metrics, with allocation/pool-occupancy accounting, raw elapsed-time records, and validation logs.
- Stage 1 characterization figures and observations.
- A planner whose design decisions trace to those observations.
- Held-out comparisons against fixed policies, a heuristic, and an oracle.
- Reproduction instructions and a final report.

### Main figures

1. Execution strategies on the same request tree.
2. Strategy winner map and magnitude of the advantage.
3. Throughput versus peak allocated GPU memory, with physical storage and pool-occupancy breakdowns.
4. Planner versus fixed policies and oracle on held-out workloads, using the three-metric scorecard.
5. Ablations and failure/regression cases, if space permits.

### Report outline

1. Introduction: request diversity and the execution-planning question.
2. Background: decision interface, causal sharing, and execution alternatives.
3. Benchmark methodology and correctness contract.
4. Characterization results and resulting design requirements.
5. Planner design derived from those requirements.
6. Held-out evaluation and ablations.
7. Related work, limitations, and conclusions.

The intended contributions are characterization, an observation-driven planner, and reproducible evidence of its benefits and limits. No speedup or universal applicability should be claimed before measurement.

## 13. Course timeline and checkpoints

The dates below are tentative targets for the agreed course scope, not claims of existing progress or commitments to results. Budget for fresh setup and verification. Aim for an early progress milestone around November 2, subject to the confirmed course schedule.

| Period | Work | Exit criterion |
|---|---|---|
| Oct 27–Nov 2 | Establish a fresh environment, verify source/checkpoint, implement reference requests and a minimal harness | Verified provenance, real responses, and an initial reproducible run |
| Nov 3–9 | Implement cached-prefix executor and development correctness tests | Equivalent outputs on diagnostic and sampled real requests |
| Nov 10–16 | Run initial 27-shape study; inspect representative profiles | Winner/gap maps and an evidence-based decision about planner value |
| Nov 17–23 | Run fixed-budget offline batching sweep; add packed tree only if feasible; design planner | Memory/throughput observations, frozen plan space, and planner specification |
| Nov 24–30 | Fit/tune the simplest justified planner and freeze evaluation protocol | Development results and locked held-out splits |
| Dec 1–7 | Held-out evaluation, ablations, and failure analysis | Complete result tables and figures with provenance |
| Dec 8–17 | Reproduction check, report, and presentation | Reproducible repository and final write-up |

Prioritize two correct executors and a reliable benchmark over three incomplete implementations. If GPU access is delayed, local work can prepare requests, manifests, feature extraction, and plotting, but cannot establish GPU performance.

## 14. Risks and decision rules

| Risk | Response |
|---|---|
| No meaningful strategy crossover | Report the finding; use a fixed policy or simple fallback rather than an unnecessary learned planner. |
| A simple heuristic matches the planner | Adopt or highlight the heuristic; complexity is not itself a contribution. |
| Packed-tree backend is slow or difficult to compile | Keep it optional; finish the two-strategy study. |
| Cached execution introduces numerical or masking errors | Stop accepting its performance results until correctness is established. |
| Real tasks are mostly short, single-question requests | Report this honestly; separate stress-test benefits from real-workload benefits. |
| Memory estimates fail on unfamiliar shapes | Use conservative margins/fallbacks and report failures and retry cost. |
| Profiling overhead is large | Report the profiling budget and how much deployment work is needed to amortize it. |
| Prior work already covers the proposed planner | Narrow the contribution to the supported decision-workload findings and compare directly. |
| Scope exceeds course time | Remove concurrent serving, cross-request caches, additional models, and custom kernels first. |

### Success criteria

The characterization stage succeeds when it establishes a trustworthy explanation of performance differences, including cases where sharing is unhelpful.

The planning claim succeeds when a frozen policy improves request throughput over a well-tuned fixed policy on the same held-out workloads, respects the declared GPU memory budget, and preserves request accuracy and output equivalence. Report uncertainty and regression cases; do not select a target throughput improvement after seeing test results.

If planning provides little benefit, that is a valid experimental outcome. The final claim should reflect it, and the project should emphasize what the measurements establish about the workload and execution strategies.

## 15. Immediate next actions

1. Confirm access to the RTX 3090 and record the GPU/software environment.
2. Establish a fresh environment; independently select, download, and verify a compatible model source/checkpoint pair.
3. Define the request contract and executor interface; create new diagnostic examples and run a small fresh smoke test.
4. Select labeled datasets and create new configurations, loaders, splits, manifests, and reference output records.
5. Implement the three-metric replay harness, including allocated-memory and internal pool-occupancy accounting; add the bounded offline batching sweep after serial execution is validated.
6. Generate the initial synthetic shape grid and freeze its manifests.
7. Implement cached-prefix execution, validate it, and produce the first strategy comparison.

The first research artifact is a reliable strategy comparison and winner map. The planner follows from that evidence.
