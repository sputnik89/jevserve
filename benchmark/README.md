# Execution-planning benchmark harness

Fresh implementation of the measurement protocol in [PROJECT_PLAN.md](../PROJECT_PLAN.md), independent of the obsolete root package, tests, datasets, environments, and model downloads.

The harness is a runner around an **executor**: an executor takes complete decision requests and returns candidate probabilities. P0 and P1 implement this interface; a future planner can use it too. The runner freezes inputs, replays them, measures the three agreed metrics, and saves enough information to compare runs.

[Evaluated workloads](EVALUATED_WORKLOADS.md) documents the current real and synthetic inputs, concrete state/question/candidate examples, replay settings, results, and remaining evaluation coverage.

[Prompt-order and prefix-sharing experiment](ORDERING_EXPERIMENT.md) evaluates fixed questions over evolving states in key-value, inventory, workflow, sensor, and document domains. Four conditions cross state-first/question-first with independent execution/exact-prefix reuse across reads. It separates prompt-order accuracy effects from cache correctness and performance, with explicit trajectory boundaries.

**GPU entry point: [GPU_QUICKSTART.md](GPU_QUICKSTART.md).** Real NanoJev P0 and state-prefix P1 executors, a pinned model downloader, hashed Linux dependency lock, GPU setup/launch scripts, labeled ARC-Easy/BoolQ loaders, and a token-calibrated shape generator are included. Model weights and datasets download on demand. Local tests exercise the pinned tokenizer and source with a tiny CPU model; full-checkpoint CUDA validation must run on the GPU host. P1 defaults to FP32; BF16 has a known development-set decision mismatch. Packed-tree execution and the planner remain future work.

The dependency-free CPU demo below remains available with Python 3.9+. It always picks the first candidate and tests the harness without measuring AI performance.

## 1. Run the local demo

From the repository root:

```sh
cd benchmark
python3 -m venv .venv
.venv/bin/python -m unittest discover -s tests -v

.venv/bin/python -m jevbench prepare \
  --input examples/requests.jsonl \
  --provenance examples/provenance.json \
  --out artifacts/demo-workload

.venv/bin/python -m jevbench run \
  --workload artifacts/demo-workload \
  --executor jevbench.executors:demo --device cpu \
  --batch-size 1 --warmup 1 --repeats 3 \
  --out artifacts/demo-reference

.venv/bin/python -m jevbench run \
  --workload artifacts/demo-workload \
  --executor jevbench.executors:demo --device cpu \
  --batch-size 2 --warmup 1 --repeats 3 \
  --out artifacts/demo-batched

.venv/bin/python -m jevbench verify \
  --reference artifacts/demo-reference \
  --candidate artifacts/demo-batched \
  --atol 0 --out artifacts/demo-equivalence.json
```

The venv is already created in this workspace. No `pip install` is needed to run these commands from `benchmark/`. Use a new output directory each time: the commands deliberately refuse to overwrite experiments.

Expected: three requests, request accuracy **1/3**, GPU memory **N/A**, equivalence **PASS**. One example has two questions, only one of which the demo answers correctly; the entire request is incorrect. Demo throughput has no research meaning.

Read `artifacts/demo-reference/scorecard.md` for the compact result. Read `summary.json` for counts and validation, and `replay-000.json` for the individual predictions and memory details.

## 2. Sweep bounded request batch sizes

```sh
.venv/bin/python -m jevbench sweep \
  --workload artifacts/demo-workload \
  --executor jevbench.executors:demo --device cpu \
  --batch-sizes 1,2,4,8 --warmup 1 --repeats 3 --seed 0 \
  --out artifacts/demo-sweep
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
  --samples 3 --seed 0 --out artifacts/synthetic-words
```

This creates 27 shapes × 3 samples. **These lengths are whitespace words, not model tokens.** For actual profiling, use the new `token-grid` command described in [GPU_QUICKSTART.md](GPU_QUICKSTART.md); it checks exact state-prefix token lengths and records complete path/sharing features using the pinned tokenizer. Synthetic accuracy remains N/A. The harness never fabricates labels from its own outputs.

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

## 6. Add alternative executors

The supplied P0 executor is `jevbench.nanojev:p0`, configured by `configs/nanojev-p0.json`. It verifies source, tokenizer, configuration, and weight hashes before loading the upstream model. Its question microbatch limit preserves whole candidate sets, including the original attention-based choice head. The P1 factory is `jevbench.cached_prefix:p1`, configured by `configs/nanojev-p1.json`. It prefills each state once, stores state KV once in reference-counted pages read directly by compiled FlexAttention for every candidate, and applies the original decision-head modules. Its complete-question microbatch limit applies within each state; states and requests execute serially. The default is FP32: compare against `configs/nanojev-p0-fp32.json`. Explicit BF16 remains available for investigation, but a near-tied development answer changed, so BF16 has not passed the acceptance gate. See the [P1 instructions](GPU_QUICKSTART.md#cached-prefix-p1) for validation and invocation. Future P2/planner executors use the same interface below.

Provide an importable factory `module:factory(config, ledger)` returning an object with:

- `metadata()`: name, `demo_only: false`, exact `device` string (e.g. `cuda:0`), `source_revision`, `checkpoint_sha256`, `tokenizer_sha256`, and `precision`. Record parameter dtype and computation dtype explicitly within precision metadata. Use a deterministic bundle manifest if there are multiple checkpoint/tokenizer files.
- `predict_batch(requests)`: actual tokenization through complete detached CPU probabilities for every request; preserve candidate identities and original decision heads. Do not mutate input requests or previously returned outputs. Do not retain output tensors after return.
- `clear_request_cache()`: remove all request-specific content without freeing required pools or persistent execution buffers.

Load and validate the model in the factory, using the CUDA device selected by the runner. Set evaluation/inference mode and deterministic decision decoding. Reject overlength or unsupported inputs explicitly; do not silently truncate, drop candidates, or move work to CPU to evade a GPU budget. Include any internal microbatching and planner logic inside `predict_batch`.

`--executor-config` takes a JSON file for model paths, dtype, seed, microbatch size, and other implementation-specific settings. The harness records it verbatim; keep secrets out of it. The harness checks required provenance fields but does not independently verify a factory's claims. Record the actual source revision and hash actual files when implementing the adapter. The runner also hashes its own source files and the factory's defining source file, and records installed package versions, workload hashes, configuration, and device information.

`scripts/setup_gpu.sh` establishes the pinned GPU environment and verifies the downloaded release. Core harness tests require none of those packages; model-integration tests require the pinned libraries and tokenizer. Use the same single-process, single-GPU execution boundary for all strategies. Construct a fresh worker per configuration using `sweep`, or a separate CLI `run` invocation; repeated in-process `run()` calls are for local tests, not GPU comparisons.

## 7. Acceptance tests and research readiness

`verify` compares saved distributions at a declared absolute tolerance **and** requires identical decoded answers for every candidate replay, relative to the first reference replay. It checks matching workload, checkpoint, tokenizer, and precision, plus complete runs and stable decisions across repetitions. Choose tolerances on development data separately for each precision before evaluating held-out requests.

This comparison is an acceptance test, not request accuracy. It cannot detect a bug shared by both executors. P1 includes model-specific tests for token paths, positions, padding masks, branch isolation, candidate mapping, decision heads, and cleanup on failure. Run them with the pinned libraries and the opt-in CUDA suite, then verify distributions on the chosen workload. The harness never automatically marks a run `winner_eligible`; retain the separate verification file with the experimental results and review these acceptance gates before making winner claims.

The following remain before the full Stage 1 characterization:

1. Reproduce the supplied GPU setup and opt-in CUDA tests on each measurement host; inspect actual counters and NVML sampling. The course RTX 3090 passed all 46 tests with the paged P1 backend, including compiled attention and the full checkpoint. Retain the log for the exact executor version.
2. Freeze profiling/development/evaluation workloads with `tasks`, and synthetic shapes with `token-grid`; the loaders are implemented, but the final experimental sample sizes remain a research choice.
3. Compare P0 and P1 at matching precision and pass complete-distribution and decoded-answer checks on each workload. The current P1 is state-only sharing through physical KV pages; characterize its overhead and capacity before selecting winners.

The planner follows observations from that comparison. The local demo is solely a reproducible check that the measurement pipeline works.

## Files

| Path | Purpose |
|---|---|
| `jevbench/contract.py` | Request validation, probability decoding, label-free model inputs |
| `jevbench/workloads.py` | New imports, content hashes, synthetic fixtures |
| `jevbench/executors.py` | Executor interface and explicit CPU demo |
| `jevbench/cached_prefix.py` | P1 state-prefill, paged suffix execution, original decision heads |
| `jevbench/paged_attention.py` | Reference-counted KV pool, physical-page causal mask, compiled FlexAttention |
| `tests/test_paged_attention.py` | Page ownership, boundary masks, branch isolation, CPU/CUDA attention checks |
| `tests/test_cached_prefix.py` | Tiny-model semantic tests and full-checkpoint CUDA acceptance |
| `jevbench/runner.py` | Warm-up, timed replay, scoring, three-metric artifacts |
| `jevbench/memory.py` | CUDA counters and physical-storage/pool accounting |
| `jevbench/process_memory.py` | Optional per-process NVML sampling |
| `jevbench/cli.py` | Preparation, replay, isolated sweeps, equivalence checks |
| `tests/test_harness.py` | Measurement, failure, accounting, and CLI integration tests |

Artifacts and the local environment are ignored by Git. No old results or downloaded models are consumed.

The decision-head adaptation in `jevbench/cached_prefix.py` derives from the pinned OpenJev source. Its MIT notice is preserved in [NANOJEV_LICENSE.txt](jevbench/NANOJEV_LICENSE.txt).
