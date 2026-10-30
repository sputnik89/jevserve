# Fixed questions over evolving states: order and prefix reuse

This experiment asks how response accuracy and execution cost change when a question stays fixed while the state changes. It crosses prompt order with cache reuse, keeping NanoJev weights, candidate order, decision heads, precision, and workload fixed.

| Condition | Token order | Execution |
|---|---|---|
| A | State → question → candidate | Independent full candidate paths |
| B | State → question → candidate | Exact-prefix KV reuse across consecutive reads |
| C | Question → state → candidate | Independent full candidate paths |
| D | Question → state → candidate | Exact-prefix KV reuse across consecutive reads |

**C versus A measures prompt-order effects. B versus A and D versus C check whether caching preserves the same-order outputs and changes cost. D versus B compares cached orders; D versus A compares the combined approach.** Exact KV reuse is expected to preserve predictions at a given order. An accuracy difference caused by changing prompt order must not be attributed to caching itself.

The executor permutes the original state and question token segments, retaining their wrappers. Candidate text, `Decision:`, and EOS remain last. Boolean criteria remain with the question. Both orders have identical complete-path token counts, and overlength inputs are rejected without truncation.

## Read/write trajectories

Every read supplies the full current state and one question. A deterministic simulator applies writes before selected reads and derives the correct answer from that state; model outputs never drive state evolution. Questions and candidate ordering remain fixed by default.

For example, with `--reads-per-write 2`:

| Read | Event before read | Question | Correct answer |
|---|---|---|---|
| 0 | Initial state: k = blue | Current value of k? | blue |
| 1 | No write | Current value of k? | blue |
| 2 | Write k = amber | Current value of k? | amber |
| 3 | No write | Current value of k? | amber |
| 4 | Write an unrelated key | Current value of k? | amber |
| 5 | No write | Current value of k? | amber |

Exact values depend on the seed. Writes alternate between an answer-changing update to the currently queried entity and an update to an unrelated entity. Multiple writes can precede one read. This supplies first and later reads after changes, unchanged-state reads, and answer-preserving writes.

| Domain | State | Repeated question / oracle |
|---|---|---|
| `key-value` | Key assignments | Current value of a named key; four choices |
| `inventory` | Stock and reserved units | Can this item fulfill six units? `stock - reserved >= 6`; Boolean |
| `workflow` | Test and review outcomes | Is this task ready? Tests passed AND review approved; Boolean |
| `sensors` | Temperature readings | Is this sensor at least 25°C? Boolean |
| `documents` | Delivery-city statements and revisions | Current city for a named expedition; four choices |

These are controlled, generated workloads with deterministic labels, not collected application traces. The inventory and workflow tasks require combining facts. Instructions specify that the latest statement about an entity takes precedence.

Controls:

- `--representations snapshot` (default) renders current facts; `history` appends revisions. Run history separately when interpreting state growth.
- `--edit-regions front,middle,end` places queried entities and a distractor in the corresponding region. History revisions always append; region affects initial facts only.
- `--records` controls initial entity count, not token length. The audit records actual complete-path lengths.
- `--steps` is reads per trajectory, including the initial read; `--episodes` is trajectories per domain/representation/region.
- `--reads-per-write` controls reads between write bursts; `--writes-per-update` controls writes per burst.
- `--detailed-instructions` lengthens the fixed question instructions without exposing the answer.
- `--query-count N --query-switch-every K` optionally cycles through N stable questions every K reads. Defaults are one question and no switching.
- `--seed` and `--partition profile|dev|eval` select deterministic generated episodes. These are not public dataset splits.

Defaults produce **360 reads**: five domains × one representation × three regions × two episodes × twelve reads. Underlying initial values and writes are matched across representation/region variants. Labels, write events, state versions, episode boundaries, and analysis metadata never enter model tokenization.

## Cache and forward-pass policy

A and C recompute each complete candidate path through SDPA with KV caching disabled. B and D maintain one context-cache entry for the most recent read. Context means the complete state/question segments in the selected order, excluding candidates.

For each cached read:

1. Find the exact longest common token prefix between the retained context and the new context.
2. Crop cached KV at the first mismatch. Recompute all subsequent context tokens through SDPA, using the retained prefix and correct positions.
3. Stage the completed context once into the existing paged pool. Candidate suffixes attend to those shared physical pages and private suffix pages. Apply the original decision heads.
4. Retain at most the first `--cache-tokens` context tokens for the next read. Release candidate page ownership and recompute candidates and answers on every read.

Both orders use this same policy. Question-first can retain the question when the state changes. State-first can retain unchanged state tokens before the first edit; its question KV is invalidated when preceding state tokens change. Unchanged reads can reuse the entire retained context in either order. Matching text after a mismatch cannot be reused as if it had unchanged causal context.

The default capacity is **4096 retained context tokens in one entry**, not a total GPU-memory limit. Each read replaces that entry; there is no multi-query LRU cache. A query that returns later only benefits from matching the most recent retained prefix. KV entries reset at every trajectory and replay boundary, including after warm-up. The first read of every trajectory is cold.

The retained context uses a Transformers `DynamicCache`. Completed context KV is copied once per read into the paged candidate pool; this implementation does not keep cross-read KV exclusively in the page pool. Both allocations, pool high-water capacity, copying, and cleanup are included in measurements. Cached execution also shares context among candidates within a read, so its total speedup does not isolate cross-read savings alone. Per-read reuse traces expose actual cross-read reuse.

## Run

From `benchmark/`, using the pinned GPU environment and downloaded NanoJev bundle:

```sh
# 60 reads: five domains, front/end edits, six reads per trajectory.
.venv-gpu/bin/python -m jevbench evolving \
  --records 8 --steps 6 --episodes 1 --edit-regions front,end \
  --reads-per-write 2 --writes-per-update 1 \
  --out artifacts/evolving-dev

# Audit and run all four conditions in separate processes.
.venv-gpu/bin/python -m jevbench ordering-experiment \
  --workload artifacts/evolving-dev \
  --executor-config configs/nanojev-ordering.json \
  --cache-tokens 4096 --warmup 1 --repeats 5 \
  --out artifacts/evolving-experiment
```

The supplied configuration uses FP32 and one question per microbatch. Trajectory replay requires request batch size 1. Condition launch order is deterministically shuffled using the experiment's `--seed`; read order within a trajectory is never shuffled. Each condition runs in a fresh process. Full-workload warm-up includes all shapes and is discarded before measured replays.

Use `--by-family` to run four workers per domain/representation/region family for separate performance measurements. Without it, performance describes the full mixed stream; accuracy is still broken down by domain, representation, region, and read phase. Do not infer family throughput from aggregate elapsed time.

Example with longer states and recurring questions:

```sh
.venv-gpu/bin/python -m jevbench evolving \
  --domains inventory,workflow --representations snapshot --edit-regions front \
  --records 128 --steps 24 --episodes 4 --reads-per-write 3 \
  --query-count 2 --query-switch-every 6 --detailed-instructions \
  --partition eval --seed 1 --out artifacts/evolving-eval
```

For dependency-free plumbing checks:

```sh
python3 -m jevbench evolving --domains sensors --records 6 --steps 6 \
  --episodes 1 --edit-regions front --out artifacts/evolving-demo-input
python3 -m jevbench ordering-experiment --workload artifacts/evolving-demo-input \
  --device cpu --demo --warmup 0 --repeats 1 --out artifacts/evolving-demo
```

The CPU demo always chooses the first candidate and performs no real KV reuse. It is marked `demo_only` and is not model evidence.

## Outputs and acceptance

```text
experiment.json                         condition launch order, exits, completion, cache gate
token-audit.json                         both orders' complete-path lengths (real runs)
scorecard.md                            three headline metrics per condition
group-000/workload/                      frozen chronological reads and labels
group-000/A-state-first-independent/     run, replay, and summary artifacts
group-000/B-state-first-prefix/
group-000/C-question-first-independent/
group-000/D-question-first-prefix/
group-000/*.json, *.log                  executor configs and worker logs
group-000/comparison.json                accuracy slices, paired deltas, per-read outcomes
group-000/comparison-*-equivalence.json   B versus A and D versus C checks
```

The three headline metrics remain **requests/s, peak allocated GPU GiB, and request accuracy**. Each read is one request. Timing includes tokenization, matching and updating caches, inference, heads, CPU response conversion, and cache cleanup. Model loading, warm-up, simulated writes, scoring, and artifact writes are outside the timed replay. This measures read inference over evolving inputs, not database transaction throughput.

`comparison.json` reports accuracy by domain, representation, edit region, family, and phase: initial reads, unchanged states, first reads after answer changes, and reads after answer-preserving writes. Additional `post_answer_change:first_read` and `later_reads` slices track response accuracy immediately after an answer change and on subsequent reads. Obsolete-answer errors count incorrect predictions equal to the answer from before the most recent answer change, including later reads. These are diagnostics, not additional headline metrics.

Paired accuracy deltas bootstrap whole trajectory clusters, keeping matched representation/region variants together. Reads are correlated and are never bootstrapped as independent observations. One cluster has no confidence interval. Accuracy counts each read once using the first measured replay; additional replays test decision stability and timing.

**Cache acceptance requires matching decoded answers and complete probability distributions within `--atol` (default `1e-5`) at the same prompt order.** Both runs must be complete and stable across repeats. Different prompt orders may produce different answers; their quality is judged against ground truth. A cache-equivalence failure is not evidence of an accuracy improvement from valid reuse.

Reanalyze saved runs without loading the model:

```sh
python3 -m jevbench compare-experiment \
  --workload artifacts/evolving-experiment/group-000/workload \
  --group artifacts/evolving-experiment/group-000 \
  --out artifacts/evolving-experiment/rechecked-comparison.json
```

Comparisons reject mismatched workloads, model identities, precision, cache capacities, and replay settings. Failed workers retain logs and failure artifacts; incomplete matrices receive no comparison. Output files/directories are not overwritten.

## Implementation and validation

- [evolving_workloads.py](jevbench/evolving_workloads.py): state simulator, oracle labels, rendering, trajectory validation, read phases.
- [ordering.py](jevbench/ordering.py): original token-segment permutation and independent execution; dispatches cached execution.
- [ordered_prefix.py](jevbench/ordered_prefix.py): exact-prefix matching, bounded retention, shared candidate execution, reuse traces.
- [runner.py](jevbench/runner.py): explicit `--episode-stream` lifecycle. Ordinary runs continue clearing caches after each batch.
- [ordering_experiment.py](jevbench/ordering_experiment.py): isolated four-condition runs, equivalence gates, paired reports.
- [test_ordering.py](tests/test_ordering.py): oracle/rendering checks, trajectory resets, reporting, cache capacity/invalidation, and original-head equivalence.

```sh
python3 -m unittest discover -s tests -v
JEVBENCH_CUDA_TEST=1 .venv-gpu/bin/python -m unittest discover -s tests -p test_ordering.py -v
```

On October 30, 2026, the uploaded 13-test ordering suite passed on an RTX 3090, including full-checkpoint CUDA equivalence. A subsequent dependency-free reporting test covers obsolete answers on later reads. Two real FP32 pilots (60 short reads across five domains; eight longer key-value reads) passed both cache gates. Accuracy was identical across conditions in each pilot: 53.33% short and 75% long. Cached execution was slower on short inputs and approximately 2.35× faster on the long inputs, with higher peak allocation. These pilots validate implementation and expose overhead; they do not establish an accuracy benefit or a preferred prompt order.

See [evaluated workloads](EVALUATED_WORKLOADS.md#current-v2-experiment-fixed-questions-evolving-states-prefix-reuse) for complete scorecards and limitations. [Saved artifacts](artifacts/remote-20261030-ordering-v2/remote/results/artifacts/) retain original GPU reports; `analysis-v2.json` adds the latest first/later-read reporting from those same predictions. [Artifact validation](artifacts/remote-20261030-ordering-v2/artifact-validation.json) distinguishes executed source from subsequent analysis-only changes. Historical v1 results without caching remain archived separately.
