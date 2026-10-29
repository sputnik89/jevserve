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

P0 reports deduplicated physical model storage and other live allocator storage at model/backbone boundaries. It has no retained request-prefix pool. The residual category includes temporary/unattributed allocator storage, and these coarse snapshots may miss a transient internal peak; the allocator high-water mark remains the headline memory measurement. P1 reports prefix/branch KV backing storage and retained candidate features separately from the allocator residual. Its dynamic caches have no preallocated pool.

A request batch larger than the question microbatch limit can require multiple forwards. Do not interpret it as one giant GPU forward or assume larger request batches must improve throughput. Tune both settings on development workloads using the same tuning allowance for every strategy.

## Cached-prefix P1

`jevbench.cached_prefix:p1` implements **state-only sharing**. It tokenizes through the pinned upstream adapter, prefills each state once, then executes question/candidate suffixes against independent, physically copied KV branches. The original normalization, scalar head, attention-based choice head, Boolean encoding, and candidate ordering are preserved. Suffix position IDs start after the state prefix, and masks cover both prefix and suffix. All candidates of a question reach the decision head together.

`batch_questions` caps complete questions **within one state**; `0` means all questions of that state. States and requests execute serially, even in a larger CLI request batch. There is no question-prefix sharing, cross-request reuse, preallocated pool, or CPU fallback. Caches and candidate features are released on success and failure. Copying, tokenization, heads, memory hooks, and cleanup all remain inside the timed call. Large fan-outs can exhaust memory because KV branches are physically copied; no memory or throughput improvement is assumed.

**Use matching FP32 configurations for acceptance.** P1 defaults to FP32, unlike P0's original BF16 configuration. BF16 diagnostics pass on the small fixture, but the 128-request development pilot changed one ARC-Easy answer while leaving aggregate accuracy unchanged. Increasing the probability tolerance cannot fix a decoded-answer mismatch. Explicit BF16 remains an experimental setting and is not accepted for strategy comparisons on that workload.

```sh
JEVBENCH_CUDA_TEST=1 .venv-gpu/bin/python -m unittest discover -s tests -v

.venv-gpu/bin/python -m jevbench tasks --partition dev --limit 64 \
  --out artifacts/p1-dev-workload

.venv-gpu/bin/python -m jevbench run --workload artifacts/p1-dev-workload \
  --executor jevbench.nanojev:p0 --executor-config configs/nanojev-p0-fp32.json \
  --device cuda:0 --batch-size 1 --warmup 1 --repeats 5 --out artifacts/p0-fp32

.venv-gpu/bin/python -m jevbench run --workload artifacts/p1-dev-workload \
  --executor jevbench.cached_prefix:p1 --executor-config configs/nanojev-p1.json \
  --device cuda:0 --batch-size 1 --warmup 1 --repeats 5 --out artifacts/p1-fp32

.venv-gpu/bin/python -m jevbench verify --reference artifacts/p0-fp32 \
  --candidate artifacts/p1-fp32 --atol 0.00001 --out artifacts/p1-equivalence.json
```

The FP32 absolute tolerance above is the development acceptance threshold, not a guarantee for every shape or future backend. The verifier also requires identical decoded answers. Tiny CPU tests exercise ragged candidate sets, mixed Boolean/choice questions, repeated IDs, multiple states, exact prefix/suffix tokens and positions, cache isolation, nonzero attention-head weights, and cleanup after injected failure. The CUDA test compares full-checkpoint distributions in FP32/BF16 on diagnostics and checks real request-storage accounting. Broader workload equivalence remains a separate gate.

On the course RTX 3090, all 42 tests passed. Matched FP32 P0/P1 runs passed `verify` on the 128-request development workload (five measured replays) and a 2,048-token state with four questions and eight candidates each (two measured replays). Maximum probability differences were below `6e-7`, with identical decoded answers. The initial P1 was slower on the short real requests and faster on that long synthetic request, while using more memory: the long P1 run peaked at 17.94 GiB allocated versus 5.53 GiB for P0. These are small development pilots, not a winner map or a tuned-policy comparison. Raw runs and the failed BF16 check are in the ignored `artifacts/remote-20261029-p1/` directory when available in this workspace.

## Pinned model and execution policy

The [public model release](https://huggingface.co/C-Tianyu/NanoJev/tree/047b927b30882a1138fc504821b82ac145a4b81a) supplies both weights and the matching inference source. `jevbench/nanojev-release.json` records the selected file sizes/hashes, verified against the release manifest:

- Repository: `C-Tianyu/NanoJev`.
- Immutable revision: `047b927b30882a1138fc504821b82ac145a4b81a` (`unified-games-v1`).
- Weight SHA256: `f68c47d66998231b86b7e91b4ed5e82ae23acf104c8b7cd6d165c3ac7b7ffe1b`.
- Original tokenizer, `DecisionPredictor`, `DecisionModel`, and attention-based choice head.
- P0 default: FP32 parameter storage, BF16 forward autocast, TF32 disabled, temperature 1, no prefix cache, no output-token generation.
- P1 default: FP32 parameter storage and computation, TF32 disabled, temperature 1, state-prefix KV reuse, no output-token generation.

The downloader selects only the required ten inference files (about 2.40 GB total), including the upstream MIT license. It does not restore the deleted historical checkout, download training packages, or reuse old results. The adapter verifies every selected file before importing the source and loading weights. It checks all state/question/candidate IDs through the harness response validator. Boolean probabilities use the original model; the harness applies its frozen `p(true) >= 0.5` rule rather than the upstream convenience `value` field's tie behavior.

For matching FP32 acceptance runs, use `configs/nanojev-p0-fp32.json` and `configs/nanojev-p1.json`. Do not compare FP32 and BF16 performance as if they were identical execution settings. Use `--atol` chosen on development cases for any saved-distribution comparison; no universal BF16 tolerance is asserted here.

## Validation status

- GPU dependency resolution and hashes for Linux/Python 3.12.
- Fresh download and hash verification of the pinned source, tokenizer, and configurations.
- Real tokenizer/path construction, including Boolean path semantics and overlength rejection.
- Original prediction/head code executing on a tiny random Qwen3 CPU backbone, including question microbatch equivalence.
- Fresh public dataset download/conversion and synthetic token-grid generation.
- Harness measurement/scoring/accounting tests and shell syntax.

The local workstation has no usable CUDA. On October 29, 2026, the course `gpu33` RTX 3090 ran the pinned full checkpoint, CUDA/Qwen3 preflight, NVML sampling, and P0 smoke/development pilot successfully. The remote node has Python 3.12 but lacks `ensurepip`; its environment was bootstrapped in node-local `/tmp` because shared-home quota is too small for the runtime and weights. These are pilot checks, not capacity guarantees for the full grid. P1 validation and the known BF16 limitation are described above.
