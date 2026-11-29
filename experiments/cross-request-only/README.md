> **Historical study scope:** this protocol remains cross-request-only. The active within-request and combined study is [defined separately](../real-decision-sharing/README.md). Commands below run from `benchmark/` unless stated otherwise. Frozen evidence is indexed in [reports](../../reports/README.md).

# Execution-planning benchmark harness

**Prefix sharing is exclusively across different completed requests.** No state,
question, candidate, or path may consume KV newly computed by another path of
its own request. The corrected executors use cache semantics version **3**.

The harness freezes inputs, replays an executor, and reports request throughput,
peak allocated GPU memory, and request accuracy. The current comparison uses
independent P0, state-only cross-request caching, and boundary-blind cross-request
caching. Throughput and accuracy are the primary outcomes of this prefix study;
memory remains recorded for feasibility and accounting.

Earlier copied/paged P1 shared within requests. Earlier cached ordering conditions
mixed cross-request and within-request sharing. **Those historical performance
results are ineligible for this study and have been deleted.** The corrected
FP32 GPU matrix is complete: 82 configurations attempted, 76 accepted, and six
infeasible at a 2 GiB allocator limit; 36 unsupported configurations are recorded.
See [EVALUATED_WORKLOADS.md](../../reports/cross-request-only/evaluated-workloads.md) for throughput, accuracy,
memory, acceptance evidence, and cleanup records.

[GPU setup](../../docs/cluster-guide.md) pins the model/runtime. The
[ordering experiment](ordering.md) runs chronological evolving-state
requests with explicit cache resets. The model/source/tokenizer are hash-verified;
no decision-model training or saved-output reuse is performed.

## 1. Run the local demo

From the repository root:

```sh
cd benchmark
python3 -m venv .venv
.venv/bin/python -m unittest discover -s tests -v

.venv/bin/python -m jevbench prepare \
  --input examples/requests.jsonl \
  --provenance examples/provenance.json \
  --out ../runs/cross-request-only/demo-workload

.venv/bin/python -m jevbench run \
  --workload ../runs/cross-request-only/demo-workload \
  --executor jevbench.executors:demo --device cpu \
  --batch-size 1 --warmup 1 --repeats 3 \
  --out ../runs/cross-request-only/demo-reference

.venv/bin/python -m jevbench run \
  --workload ../runs/cross-request-only/demo-workload \
  --executor jevbench.executors:demo --device cpu \
  --batch-size 2 --warmup 1 --repeats 3 \
  --out ../runs/cross-request-only/demo-batched

.venv/bin/python -m jevbench verify \
  --reference ../runs/cross-request-only/demo-reference \
  --candidate ../runs/cross-request-only/demo-batched \
  --atol 0 --out ../runs/cross-request-only/demo-equivalence.json
```

The venv is already created in this workspace. No `pip install` is needed to run these commands from `benchmark/`. Use a new output directory each time: the commands deliberately refuse to overwrite experiments.

Expected: three requests, request accuracy **1/3**, GPU memory **N/A**, equivalence **PASS**. One example has two questions, only one of which the demo answers correctly; the entire request is incorrect. Demo throughput has no research meaning.

Read `../runs/cross-request-only/demo-reference/scorecard.md` for the compact result. Read `summary.json` for counts and validation, and `replay-000.json` for the individual predictions and memory details.

## 2. Sweep bounded request batch sizes

```sh
.venv/bin/python -m jevbench sweep \
  --workload ../runs/cross-request-only/demo-workload \
  --executor jevbench.executors:demo --device cpu \
  --batch-sizes 1,2,4,8 --warmup 1 --repeats 3 --seed 0 \
  --out ../runs/cross-request-only/demo-sweep
```

Each configuration runs in a fresh child process. The seed randomizes configuration order, and `sweep.json` includes every configuration and exit code. Batch size counts **whole requests**, not paths or questions. Batches preserve order and do not merge requests.

On CUDA, `--budgets-gib` adds a comma-separated allocator-budget sweep. A single `run` accepts `--budget-gib`. A budget limits PyTorch's caching allocator, including reserved capacity; it is not a total-process memory cap. Budget setup occurs before model construction. CPU mode rejects GPU budgets. Development data selects configurations; the harness does not automatically crown the fastest configuration or tune against held-out data.

## 3. Freeze workloads

`prepare` imports JSONL, validates it, and creates `requests.jsonl` plus a SHA-256 manifest. Supply source/split/license/selection details in the provenance JSON. Use independently sourced data; nothing is imported from the old project. Freeze profiling, development, and evaluation directories separately, with no repeated source examples across splits. The harness records supplied provenance but cannot establish dataset licensing, split independence, or label quality for you.

Each JSONL line has this shape:

```json
{
  "id": "example-001",
  "family": "my-task",
  "states": [{
    "id": "s0",
    "text": "A square has four sides.",
    "questions": [{
      "id": "q0",
      "kind": "choice",
      "instructions": "How many sides does it have?",
      "candidates": [
        {"id": "three", "text": "Three"},
        {"id": "four", "text": "Four"}
      ]
    }]
  }],
  "gold": {"s0": {"q0": "four"}},
  "metadata": {"source_example_id": "001"}
}
```

Multiple states and questions are supported. IDs must be unique within their parent. All questions need at least two candidates. `gold` must label every question, or be omitted/null for an unlabeled request. `boolean` questions must have candidates with IDs `false`, `true`, in that order. Choice decoding uses maximum probability, breaking ties by candidate input order. Boolean decoding uses `p(true) >= 0.5`. These are harness v1 rules to verify against the selected model/task adapter before real evaluation. Ordered scores are outside this accuracy contract.

The executor receives only `id` and `states`: labels, dataset family, and metadata are withheld. It returns a CPU JSON dictionary:

```json
{"example-001": {"s0": {"q0": {"three": 0.1, "four": 0.9}}}}
```

Every candidate must be present; probabilities must be finite, within [0, 1], and sum to one within 1e-5. Missing answers and malformed distributions are failures.

Create unlabeled synthetic fixtures with:

```sh
.venv/bin/python -m jevbench synthetic \
  --state-words 64,512,2048 --questions 1,4,16 --candidates 2,8,32 \
  --samples 3 --seed 0 --out ../runs/cross-request-only/synthetic-words
```

This creates 27 shapes × 3 samples. **These lengths are whitespace words, not model tokens.** For actual profiling, use the new `token-grid` command described in [GPU_QUICKSTART.md](../../docs/cluster-guide.md); it checks exact state-prefix token lengths and records complete path/sharing features using the pinned tokenizer. Synthetic accuracy remains N/A. The harness never fabricates labels from its own outputs.

## 4. The three metrics

| Metric | Definition and reporting |
|---|---|
| Request throughput | Valid complete requests / whole measured replay seconds; report the median across replays. Questions and paths do not inflate the numerator. |
| GPU memory cost | Largest `max_memory_allocated()` peak across measured replays, in GiB; retain simultaneous component and pool-occupancy breakdowns when the executor supplies them. CPU runs report null/N/A. |
| Request accuracy | Fraction of unique labeled requests whose **every** answer is correct. Use the first measured replay; repeated timing samples do not multiply the denominator. Failures are incorrect. |

The measured interval includes executor tokenization, planning, packing, transfer, inference, CPU response conversion, and request-cache cleanup. GPU synchronization brackets execution. Model/dataset loading, full-workload warm-up replays, scoring, JSON validation, and artifact writes are outside timing. Executors must do all request work within `predict_batch`, with no saved predictions or pretokenized-work bypass. Ordinary runs clear request-specific caches between batches while retaining model buffers and allocated pools. The explicit `--episode-stream` mode used by the evolving-state experiment instead clears at trajectory/replay boundaries, preserving eligible KV between consecutive reads. Do not call `empty_cache()` in the timed loop.

Raw replay durations and completed/attempted counts are diagnostic inputs to throughput, not additional scorecard metrics. A bootstrap interval is provided for median throughput; a few local repetitions cannot establish reliable performance differences. Accuracy is also grouped by family and number of questions.

If execution raises, its elapsed time remains measured, unreturned requests are failed, the replay is incomplete, and subsequent replays stop. Setup/warm-up failures produce `failure.json` with null metrics. Sweeps retain failed rows. An incomplete run is never a winner. The runner performs no automatic recovery; any executor fallback must happen inside the measured call.

## 5. Memory accounting

The CUDA monitor resets peak statistics after warm-up, retaining live weights and pools in the starting allocation. It records allocated and reserved peaks separately; it never subtracts the warm-up baseline to estimate request memory. A preallocated 8 GiB pool counts as 8 GiB even if only 3 GiB is occupied. This follows [PyTorch's distinction between allocated and reserved storage](https://docs.pytorch.org/docs/2.14/notes/cuda.html#memory-management).

When the optional NVIDIA Python NVML binding (`nvidia-ml-py`, imported as `pynvml`) is available, a background sampler records this worker PID's GPU footprint every 100 ms and at replay boundaries. It maps the CUDA device by UUID, so a remapped `CUDA_VISIBLE_DEVICES` ordinal is not confused with a physical GPU index. Missing support is explicitly unavailable. The [NVML process query](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) supplies per-process GPU memory; these samples may miss short peaks. Use the same sampling environment across comparisons. The sampler does not account for child processes or enforce a process-wide cap.

Allocated memory, reserved memory, and sampled process memory overlap: **never add them**. For the fixed-budget experiment, `budget_satisfied` applies only to the declared allocator boundary. Substantial custom non-PyTorch allocation needs its own instrumentation before claiming a complete footprint.

Detailed component accounting is opt-in with executor configuration `"memory_components": true`. Headline throughput/accuracy runs use `false` (the default) for every strategy; allocator peaks and optional NVML sampling remain enabled. Run detailed accounting separately because per-layer storage enumeration can dominate execution time. With accounting disabled, component breakdowns are `not_instrumented`, not zero.

Executors receive a `MemoryLedger`. At allocation/release and occupancy transitions, report a snapshot of **all simultaneously live owned physical storage**:

```python
ledger.capture(
    storages=[
        {"storage_id": "weights", "category": "model_and_persistent", "bytes": weight_bytes},
        {"storage_id": "kv-pool", "category": "request_state", "bytes": pool_bytes},
        {"storage_id": "mask", "category": "temporary", "bytes": mask_bytes},
    ],
    pools=[{
        "storage_id": "kv-pool",
        "capacity_bytes": pool_bytes,
        "occupied_bytes": occupied_physical_block_bytes,
        "useful_bytes": useful_unique_token_bytes,
        "bytes_without_sharing": corresponding_unshared_token_bytes,
    }],
)
```

Derive IDs and sizes from real backing allocations; aliases/views use the same ID. Do not use guessed tensor dimensions as a complete memory measurement. Categories are non-overlapping. Pool capacity already belongs to request-state storage and is not added twice. Useful bytes exclude padding and count shared tokens once; occupied bytes include assigned blocks/reservations. The ledger computes free capacity and assigned padding/reservation, records the simultaneous peak snapshot, and separately records the snapshot at maximum pool occupancy. `bytes_without_sharing` is optional and must describe the same logical data.

The ledger's reported-storage peak is **not necessarily the PyTorch allocator peak**: unreported library workspace can be missing. Its output labels this boundary. No independent component maxima are summed. Without hooks, the breakdown is `not_instrumented`, not zero. Before interpreting a real memory comparison, verify that the executor hooks cover the allocations in question.

## 6. Cross-request executors

| Factory | Eligible prefix from earlier completed requests |
|---|---|
| `jevbench.nanojev:p0` | None; independent full paths |
| `jevbench.cached_prefix:p1` | Exact leading tokens, capped at the state boundary |
| `jevbench.cached_prefix:blind` | Exact leading tokens of full paths, including question/candidate tokens; no boundary awareness |

Both cached strategies use the same SDPA execution and cache policy. Each call
accepts exactly one whole request (multiple states/questions remain supported).
Paths execute independently; `batch_questions` groups original decision heads,
not shared backbone prefills. Use matching FP32 configs initially. P0's original
configuration defaults to BF16 and must not be used as the FP32 comparator.

At request entry the preceding completed request's cache is frozen. Each path
looks up its longest eligible exact token prefix and clones historical KV into
private working storage. Every unmatched token is computed separately per path.
The final token is always recomputed to obtain its hidden representation; all
candidates reach the original head together. New entries become visible only
after the entire response validates. Failure clears all cache state.

`cache_tokens` defaults to 4096 and caps the **sum of retained physical token
slots across path entries**, including duplicate prefixes. Entries from the
previous request are replaced at commit; admission follows input path order.
This is a deliberately simple bounded policy, not an LRU or a shared trie.
Historical KV clones, private execution, admission, lookup, and response
conversion are timed. Pending and historical caches can coexist transiently;
the retention limit is not a peak-memory cap. This correctness-first SDPA
implementation has no current-request shared-page pool.

Use `--episode-stream --batch-size 1` with a frozen chronological workload from
`evolving`. The runner clears caches at trajectory/replay boundaries and after
warm-up. Ordinary independent runs still clear per batch. Do not relabel paths
or questions as separate requests to manufacture reuse.

```sh
python -m jevbench evolving --domains key-value --records 8 --steps 6 \
  --episodes 2 --edit-regions front --out ../runs/cross-request-only/cross-request-input

# Run each command in a fresh process, using new output directories.
python -m jevbench run --workload ../runs/cross-request-only/cross-request-input \
  --executor jevbench.nanojev:p0 --executor-config ../experiments/cross-request-only/configs/nanojev-p0-fp32.json \
  --device cuda:0 --episode-stream --batch-size 1 --warmup 1 --repeats 5 \
  --out ../runs/cross-request-only/cross-p0
python -m jevbench run --workload ../runs/cross-request-only/cross-request-input \
  --executor jevbench.cached_prefix:p1 --executor-config ../experiments/cross-request-only/configs/nanojev-p1.json \
  --device cuda:0 --episode-stream --batch-size 1 --warmup 1 --repeats 5 \
  --out ../runs/cross-request-only/cross-state
python -m jevbench run --workload ../runs/cross-request-only/cross-request-input \
  --executor jevbench.cached_prefix:blind --executor-config ../experiments/cross-request-only/configs/nanojev-p1.json \
  --device cuda:0 --episode-stream --batch-size 1 --warmup 1 --repeats 5 \
  --out ../runs/cross-request-only/cross-blind
python -m jevbench verify --reference ../runs/cross-request-only/cross-p0 \
  --candidate ../runs/cross-request-only/cross-state --atol 0.00001 --out ../runs/cross-request-only/cross-state-equivalence.json
python -m jevbench verify --reference ../runs/cross-request-only/cross-p0 \
  --candidate ../runs/cross-request-only/cross-blind --atol 0.00001 --out ../runs/cross-request-only/cross-blind-equivalence.json
```

State-only requires state-first prompts: state tokens after a preceding changed
question cannot be treated as an independent causal prefix. Blind supports both
orders. Keep order fixed when comparing state-only against blind.

## 7. Acceptance and validation

A complete real cached run must declare `sharing_scope: cross_request_only`,
`within_request_prefix_reuse: false`, and `cache_semantics_version: 3`. Per-path
traces record source request ID/sequence, eligible/reused/computed tokens, and
retained capacity. The runner checks origins and cold trajectory boundaries for
every measured replay, outside timing. `verify` also requires these gates plus
probability tolerance, identical answers, stable repeats, and matching model,
tokenizer, precision and workload. Older cached runs are rejected, not relabeled.

Forward-level tests check full computation on cold requests, independent
unmatched suffixes, immutable historical storage, publication after complete
success, total retention budgets, candidate-token matches, and failure cleanup.
Numerical tests compare original heads for mixed Boolean/choice and ragged paths.

```sh
python3 -m unittest discover -s tests -v
.venv-model-test/bin/python -m unittest discover -s tests -v
JEVBENCH_CUDA_TEST=1 .venv-gpu/bin/python -m unittest discover -s tests -v
```

The tiny CPU model is a semantic check, not checkpoint accuracy or GPU evidence.
Run the opt-in CUDA suite and fresh stream comparisons before accepting GPU
results. `paged_attention.py` remains a historical primitive with reference tests;
no current prefix executor uses it. Packed-tree execution and a planner are not
part of this cross-request-only fix.

## 8. Complete implemented experiment matrix

`../experiments/cross-request-only/scripts/run_cross_request_study.py` freezes and runs the current study in fresh
workers: smoke examples, 64 ARC-Easy plus 64 BoolQ requests in each of development
and evaluation, all 81 token-grid requests, six unchanged long synthetic reads,
short/long evolving-state pilots, all five domains with snapshot/history and
front/middle/end edits, recurring queries, and candidate-text edits. Whole token-grid
requests are grouped by their original identical state/sample; paths are never
redefined as requests. Three 27-request streams, one per prefix length, keep
workers within the cluster allocation limit. Each score describes its fixed
length-specific mixture, not an individual shape cell.

Each workload compares independent, state-only and blind execution at state-first
order. Generated labeled streams additionally compare independent and blind
question-first execution. A common short stream runs allocator-budget tests at
2, 3, 8, 12, 16 and 20 GiB; the independent baseline also tests request batches
1, 2, 4 and 8. Cached batches above one are explicitly unsupported, with no
performance value fabricated for them. The 2 GiB boundary may fail before model
construction completes; failed configurations remain in the report.

The protocol uses FP32, `batch_questions=1`, `memory_components=false`, one warm-up, five measured replays,
4096 total retained token slots, seed 0, and absolute equivalence tolerance
`1e-5`. These are declared fixed settings, not development-selected winners.
The driver writes `plan.json`, incremental `metrics.json`, `scorecard.md`, worker
logs/configs, raw replays and equivalence reports. It reuses completed receipts
when resumed; never overwrite an interrupted worker directory without retaining
that failed attempt separately. Every source/checkpoint/workload identity remains
in the individual run artifacts. This matrix does not implement the future planner
or establish a per-shape winner map from aggregate length-stream throughput.
When `JEVBENCH_ALLOCATION_DEADLINE` is set, it exits with checkpoint code 75 before
starting a worker whose conservative time reserve exceeds the remaining allocation.

Independent workload queues may run on separate allocated GPUs. Every individual
run uses one GPU; all strategies for a workload are pinned to the same queue/card.
CPU affinities, device IDs and allocation IDs are recorded. Rates are never summed
across concurrent workers. Per-layer component profiling is excluded consistently;
allocator peak memory remains measured.

## Long Jev Decisions pilot

From `benchmark/` with the pinned GPU environment, prepare the held-out workload
and run the matrix inside one single-GPU Slurm allocation. Preparation can run
on a CPU machine with the pinned tokenizer bundle, PyArrow and tokenizers.

```sh
python -m jevbench prepare-jev-decisions --checkpoint models/nanojev --workers 4 \
  --out ../runs/cross-request-only/jev-decisions-100/frozen
python ../experiments/cross-request-only/scripts/run_decisions_study.py --checkpoint models/nanojev \
  --workload ../runs/cross-request-only/jev-decisions-100/frozen --out ../runs/cross-request-only/jev-decisions-100/results
```

The importer verifies the published test shard from
[samatv256/jev-decisions-v1](https://huggingface.co/datasets/samatv256/jev-decisions-v1/tree/c12aadf1f01c72616bfab0b02480e21806397669).
Supply `--shard PATH` to use a local copy. Each source decision becomes one
Choice request. The pilot ranks each trajectory's best four consecutive
eligible decisions by the sum of their longest complete candidate-path lengths.
Every candidate must fit the checkpoint's 8,192-token limit. The manifest lists
the selected windows, source revision, exclusion counts and attribution.
Each request carries its source coordinates and path lengths outside model input.

The study runs independent and blind execution in both prompt orders, plus
state-only sharing in state-first order. Both cached policies use 4,096 and
8,192 total retained slots. Each of the 25 trajectories starts cold. The
scorecard reports potential, reused and computed path tokens over its 75
follow-ups, alongside throughput, peak memory, and request accuracy. Potential
counts use exact matches against the previous completed request before applying
the retention budget and reserve the final token for execution. The raw replays,
token audit, equivalence checks and worker logs accompany the scorecard. Use
`--resume` with the same workload, result directory and GPU after an interrupted
allocation. A partial worker starts over in a fresh process.

If a timed independent baseline exhausts GPU memory, run its separate
correctness reference after all eight attempts on the same GPU. The reference
executes one unpadded candidate at a time with KV caching disabled, then supplies
all candidate features to the pinned model's original set head. The verification
report compares every measured cached replay to its same-order reference. The
timed OOM receipt stays in the study scorecard.

```sh
python ../experiments/cross-request-only/scripts/verify_decisions_references.py --workload ../runs/cross-request-only/jev-decisions-100/frozen \
  --study ../runs/cross-request-only/jev-decisions-100/results --out ../runs/cross-request-only/jev-decisions-100/correctness
```
