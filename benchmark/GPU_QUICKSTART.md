> **Scope correction:** All current prefix-sharing experiments are cross-request-only.
> Earlier GPU tests/results describe superseded implementations and do not validate
> the corrected executors. Setup and P0 instructions remain applicable.

# Run the real NanoJev benchmark on a GPU

This path loads the trained NanoJev checkpoint and executes **P0: independent candidate paths**. It reports request throughput, allocated GPU memory, and request accuracy. It does not use the first-candidate CPU demo. State-prefix P1 is available below. Packed-tree execution and the observation-driven planner remain subsequent work.

## Requirements

- Linux x86_64, glibc 2.28+, Python **3.12** with `venv`, and an NVIDIA GPU. The intended target is the course RTX 3090.
- A driver compatible with the locked PyTorch/CUDA runtime. This lock resolves PyTorch 2.14.0 with CUDA 13 libraries; NVIDIA lists **R580 or newer** as the CUDA 13.x compatibility baseline, with limitations on minor-version compatibility. The actual CUDA/Qwen3 kernel preflight is the compatibility check for this host. [NVIDIA compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/610/minor-version-compatibility.html)
- Internet during setup and dataset preparation. Model inference is local/offline.
- Disk for the 2.39 GB checkpoint plus Python/CUDA packages and caches. Model construction also needs several GB of host RAM. Start with the small smoke workload before large shapes.

The Linux dependency lock includes transitive versions and package hashes. It was resolved for Python 3.12; do not install it into the earlier Python 3.9 CPU-demo environment. The scripts install into `benchmark/.venv-gpu`. They do not change system drivers or install a system CUDA toolkit.

## First run

Copy this repository to the GPU machine, then run:

```sh
cd benchmark
bash scripts/setup_gpu.sh
bash scripts/run_gpu.sh smoke
```

`setup_gpu.sh` installs `requirements-gpu.txt`, checks package consistency, executes small CUDA and Qwen3 operations, then downloads and verifies the full model bundle. The default Python executable is `python3.12`; use `PYTHON_BIN=/path/to/python3.12 bash scripts/setup_gpu.sh` if needed. If the driver fails preflight, fix the GPU environment before downloading/running the checkpoint; no CPU fallback is performed.

`run_gpu.sh smoke` freezes the three provided labeled examples, validates their actual encoded paths, loads the real model, warms it with one replay, and measures five replays. Outputs go into a new timestamped `artifacts/gpu-smoke-*/` directory:

```text
hardware.json          CUDA/kernel preflight and process-sampling support
workload/              requests and content-hashed manifest
token-audit.json        actual encoded path counts, lengths, and prefix sharing
p0/run.json            model/source hashes, hardware, dependencies, configuration
p0/replay-*.json        predictions and per-replay measurements
p0/summary.json        the three metrics and validation details
p0/scorecard.md         readable results
```

Unlike the CPU fixture, there is **no predetermined expected accuracy** for this real-model smoke test. Three handwritten examples check integration and are insufficient for research claims. A successful smoke run must complete all requests with finite distributions and nonzero measured GPU memory.

For the full-checkpoint CUDA acceptance test:

```sh
JEVBENCH_CUDA_TEST=1 .venv-gpu/bin/python -m unittest discover -s tests -p test_cuda.py -v
```

This compares adapter outputs with the unwrapped upstream predictor and checks that a measured replay records real allocated/reserved memory. For P1, also run the complete suite described below; this P0-only test does not establish P1 equivalence.

## Run labeled tasks

```sh
bash scripts/run_gpu.sh tasks
```

This downloads pinned ARC-Easy and BoolQ releases and evaluates a deterministic sample of **64 requests per task**. Each source example remains one request. It does not manufacture shared states between unrelated questions. The resulting accuracy measures this checkpoint's performance on these tasks; no generic-task post-training is performed here.

Configure sample sizes/partition without editing code:

```sh
PARTITION=dev LIMIT_PER_TASK=200 REPEATS=5 bash scripts/run_gpu.sh tasks artifacts/gpu-dev-200
```

| Dataset | Profiling | Development | Evaluation | Source/license |
|---|---|---|---|---|
| ARC-Easy | train | validation | test | [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc), CC-BY-SA-4.0 |
| BoolQ | fixed hash half of train | other hash half of train | validation (labeled) | [google/boolq](https://huggingface.co/datasets/google/boolq), CC-BY-SA-3.0 |

The fixed BoolQ split is independent of sampling seed. Within each partition, selection ranks IDs by SHA256(seed:ID); the mixed replay order uses the same recorded seed. Full source rows are hashed, and source revisions, licenses, literal split names, partition rules, and selected counts are recorded. Upstream split definitions are preserved; semantic duplicates across published splits are not audited by this loader.

Use profiling/development data to select microbatch sizes, tolerances, and policies. Freeze those settings before evaluating the held-out partition.

## Run the token-calibrated synthetic grid

```sh
bash scripts/run_gpu.sh synthetic
```

This creates the 27 combinations of state-prefix tokens {64, 512, 2048}, questions {1, 4, 16}, and candidates {2, 8, 32}, with three state samples each. Lengths are checked by the pinned tokenizer. The state-length boundary includes the exact `State:\n` wrapper and trailing newline; complete path lengths additionally include the question, candidate, and EOS segments.

All 81 requests are unlabeled, so accuracy is N/A. Actual path count, path lengths, total independent-path tokens, unique prefix-tree tokens, sharing ratio, and all-path padding are saved as **workload metadata**, not extra scorecard metrics. Boolean questions in real workloads have one encoded path despite returning two probabilities.

The script reports one scorecard for this fixed mixed grid. To study a specific shape/crossover, freeze a separate cell and run it independently, for example:

```sh
.venv-gpu/bin/python -m jevbench token-grid \
  --state-tokens 512 --questions 4 --candidates 8 --samples 10 \
  --out artifacts/shape-t512-q4-c8

.venv-gpu/bin/python -m jevbench run \
  --workload artifacts/shape-t512-q4-c8 \
  --executor jevbench.nanojev:p0 --executor-config configs/nanojev-p0.json \
  --device cuda:0 --batch-size 1 --warmup 1 --repeats 5 \
  --out artifacts/p0-t512-q4-c8
```

Overlength requests fail before GPU inference in the script's audit. There is no silent truncation. The released training configuration permits paths up to 8192 tokens; the configuration can specify a smaller `max_length` if desired. Large configurations may run out of GPU memory; that is recorded as infeasible rather than dropped from the experiment.

## Batch sizes and fixed allocator budgets

The two batch settings mean different things:

- CLI `--batch-size`: independent requests passed to the executor together.
- Config `batch_questions`: maximum complete questions per native forward. Default **4**, and **0** means all questions in the request batch. Every choice candidate remains in its original decision head. This is question microbatching, not arbitrary path pruning.

After preparing a workload, replay it with a bounded request-batch sweep:

```sh
.venv-gpu/bin/python -m jevbench sweep \
  --workload artifacts/shape-t512-q4-c8 \
  --executor jevbench.nanojev:p0 --executor-config configs/nanojev-p0.json \
  --device cuda:0 --batch-sizes 1,2,4,8 \
  --budgets-gib 8,12,16,20 --warmup 1 --repeats 5 --seed 0 \
  --out artifacts/p0-budget-sweep
```

Each configuration gets a new process, with the budget applied before model construction. Failed configurations remain in `sweep.json` with logs. The budgets cap the **PyTorch allocator's reserved capacity**, not total GPU process memory. Allocated/reserved peaks and NVML process samples overlap and are never summed. NVML may be unavailable on a host or miss brief peaks; its status and boundary are recorded.

When `memory_components=true` is explicitly enabled for a separate diagnostic run, P0 reports deduplicated physical model storage and other live allocator storage at model/backbone boundaries. It has no retained request-prefix pool. The residual category includes temporary/unattributed allocator storage, and these coarse snapshots may miss a transient internal peak; the allocator high-water mark remains the headline memory measurement. In that diagnostic mode, corrected cached executors report historical, pending, private working KV, and retained candidate features separately from the allocator residual. There is no current-request shared-page pool. The retained-cache limit does not cap transient execution memory. Headline timing uses `memory_components=false` consistently; allocator peaks and NVML sampling remain available, and component breakdowns are marked not instrumented.

A request batch larger than the question microbatch limit can require multiple forwards. Do not interpret it as one giant GPU forward or assume larger request batches must improve throughput. Tune both settings on development workloads using the same tuning allowance for every strategy.

## Cross-request-only cached execution

The current `jevbench.cached_prefix:p1` and `jevbench.cached_prefix:blind`
executors implement **only cross-request reuse**, using private SDPA forwards.
They replace historical within-request copied/paged P1 and mixed-scope ordering
execution. Historical measurements are ineligible for this implementation. The
completed corrected FP32 matrix and its acceptance evidence are reported in
[EVALUATED_WORKLOADS.md](EVALUATED_WORKLOADS.md).

Follow [README section 6](README.md#6-cross-request-executors) for the complete
P0/state-only/blind comparison commands. Both cached executors require one request
per call and `--episode-stream` so cache resets are explicit. They consume only
KV from the previous completed request, frozen at request entry; current-request
paths independently compute every unmatched token. Publication occurs after the
whole response validates. The blind matcher operates over complete token paths
and can extend into candidate tokens. The final token and decision heads are
always recomputed.

The default cache budget is 4096 total retained token slots across entries,
including duplicate prefixes. It is not a GPU-memory cap. Source/destination KV
copies, cache admission, private suffixes, and temporary coexistence are included
in timing and memory. Both strategies use the same backend and admission policy.

Run the **current** opt-in full-checkpoint suite before fresh measurements:

```sh
JEVBENCH_CUDA_TEST=1 .venv-gpu/bin/python -m unittest discover -s tests -v
```

Use matching FP32 configurations and development-fixed tolerances. Historical
BF16 acceptance does not carry over to this executor. Numerical agreement alone
does not establish correct sharing scope: per-path provenance and cold-request
forward tests are mandatory. See [ordering experiments](ORDERING_EXPERIMENT.md).

## Pinned model and execution policy

The [public model release](https://huggingface.co/C-Tianyu/NanoJev/tree/047b927b30882a1138fc504821b82ac145a4b81a) supplies both weights and the matching inference source. `jevbench/nanojev-release.json` records the selected file sizes/hashes, verified against the release manifest:

- Repository: `C-Tianyu/NanoJev`.
- Immutable revision: `047b927b30882a1138fc504821b82ac145a4b81a` (`unified-games-v1`).
- Weight SHA256: `f68c47d66998231b86b7e91b4ed5e82ae23acf104c8b7cd6d165c3ac7b7ffe1b`.
- Original tokenizer, `DecisionPredictor`, `DecisionModel`, and attention-based choice head.
- P0 default: FP32 parameter storage, BF16 forward autocast, TF32 disabled, temperature 1, no prefix cache, no output-token generation.
- P1 default: FP32 parameter storage and computation, TF32 disabled, temperature 1, cross-request-only state-prefix KV reuse, no output-token generation.

The downloader selects only the required ten inference files (about 2.40 GB total), including the upstream MIT license. It does not restore the deleted historical checkout, download training packages, or reuse old results. The adapter verifies every selected file before importing the source and loading weights. It checks all state/question/candidate IDs through the harness response validator. Boolean probabilities use the original model; the harness applies its frozen `p(true) >= 0.5` rule rather than the upstream convenience `value` field's tie behavior.

For matching FP32 acceptance runs, use `configs/nanojev-p0-fp32.json` and `configs/nanojev-p1.json`. Do not compare FP32 and BF16 performance as if they were identical execution settings. Use `--atol` chosen on development cases for any saved-distribution comparison; no universal BF16 tolerance is asserted here.

## Validation status

The corrected cross-request-only implementation passed all 67 tests with no
skips, including all six opt-in CUDA tests, on the course RTX 3090 (`gpu33`),
Slurm job 23183. The run took 87.275 seconds and covered both allocator-only
headline measurement and detailed diagnostic instrumentation. The study uses
FP32; diagnostic BF16 fixtures do not establish BF16 acceptance on full workloads.

The frozen tested Python source matches the local implementation. Test log,
source SHA256 and validation receipt are in
`artifacts/cross-request-study-20261031/` (`tests-final.log` and
`cuda-validation.json`). Current performance experiments
are documented in [EVALUATED_WORKLOADS.md](EVALUATED_WORKLOADS.md).

The workstation has no usable CUDA. The cluster's node-local Python 3.12 runtime
and checkpoint are reused; shared-home quota is too small for those dependencies.
No historical within-request or mixed-scope timings are accepted as current
cross-request-only evidence.
