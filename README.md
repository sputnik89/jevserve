# JevServe & JevSched

## Project Overview

Structured LLM decision models—such as [`C-Tianyu/NanoJev`](https://huggingface.co/C-Tianyu/NanoJev)—score multiple candidate actions or Boolean choices against a shared prompt state. In multi-step agent workflows, two forms of repeated prefix computation appear at once:

1. **Within a single request**, every candidate answer shares the same state and question prefix.
2. **Across consecutive steps of an agent trajectory**, each new step shares a large prefix of its growing context with the previous step from that same trajectory.

Standard serving approaches struggle when short standalone questions and long multi-step trajectories share a single GPU. Re-encoding full candidate paths independently wastes compute and runs out of memory on long contexts, whereas forcing paged KV-cache sharing onto every request adds bookkeeping overhead that slows down short single-step questions—and naive scheduling policies either thrash the KV cache or starve long requests behind short ones.

This project addresses both execution and scheduling on a single GPU in two stages:

- **Stage 1 — Prefix-Sharing Serving Backend (`src/backend/`)**: We built a paged KV-cache execution engine (`PagedKV`) supporting four execution modes for structured choice and Boolean requests:
  - `full-path-batching` and `full-path-microbatching` (no KV sharing)
  - `within-request-sharing` (computes the shared prompt/question prefix once across all candidates in a request)
  - `within-and-cross-request-sharing` (also reuses cached KV blocks from the previous step of the same trajectory)

  Our benchmarks on a 24 GiB NVIDIA RTX 3090 show a clear crossover by prompt length: short single-step requests run fastest with `full-path-batching`, while long-context multi-step requests achieve **2.16×** higher throughput from within-request sharing alone and up to **29.5%** further throughput gain from cross-request KV reuse (where full-path batching runs out of memory).

- **Stage 2 — Trajectory-Aware Request Scheduler (`src/scheduler/`, JevSched)**: Guided by Stage 1, we designed **JevSched**, a non-preemptive single-GPU scheduler that jointly decides:
  1. **How to execute each request** — choosing among full-path batching, microbatching, within-request sharing, or combined sharing (at 4,096- or 8,192-token retention limits) based on prompt length, whether more steps remain in the trajectory, and available KV-cache memory.
  2. **Which ready request to run next** — rescuing waiting short requests before they stall behind long ones, continuing trajectories whose KV prefix is already resident in GPU memory, preferring cold admissions that do not evict active trajectories, and enforcing an emergency maximum-wait cap.

  Across short, long, and mixed workloads, JevSched delivers **2.12×** higher throughput on short traffic and **26.7%** higher throughput on mixed traffic than FIFO with fixed sharing, while keeping p95 latency low and preserving exact numerical equivalence against an unshared reference (`0` decoded answer disagreements, maximum probability difference $\le 2.33 \times 10^{-6}$).

## Repository Layout

| Directory | Contents |
|---|---|
| `src/backend/` | Serving backend (`execution.py`), paged attention (`attention/paged_attention.py`), `NanoJev` model adapter (`model/`), workload loaders (`workloads/`), and CLI (`cli.py`) |
| `src/scheduler/` | **JevSched** request scheduler (`scheduler.py`, `policy.py`, `history.py`, `backend.py`, `replay.py`, `audit.py`) and CLI tools (`cli/run.py`, `cli/verify.py`, `cli/gpu_validate.py`) |
| `benchmarks/sharing/` | Stage 1 prefix-sharing experiments (`synthetic/`, `short/`, `long/`), shared runner, offline verifier, and reference `metrics.json` files |
| `benchmarks/scheduling/` | Stage 2 scheduler evaluation & ablation scripts (`run_e2e.sh`, `run_execution_ablation.sh`, `run_ordering_ablations.sh`, `run_history_sweep.sh`), matrix driver (`benchmark.py`), offline result verifier (`verify_results.py`), and reference `metrics.json` |
| `benchmarks/common/` | SHA-256 verification for all 16 workload streams (`inputs.py`) and source snapshot helpers (`provenance.py`) |
| `tests/` | Automated unit, layout, and CPU tiny-transformer forward-pass tests (`backend/`, `scheduler/`, `benchmarks/`, `fixtures/`) |
| `scripts/` | Automated setup (`setup_gpu.sh`, `setup_model.sh`, `setup_dataset.sh`), path configuration (`benchmark_env.sh`), GPU smoke test (`smoke_test.sh`), and local test runner (`test_local.sh`) |
| `requirements/` | Pinned Python dependencies (`gpu.in` and hash-locked `gpu.txt` for Linux `x86_64` / Python 3.12) |
| `asset/`, `benchmarks/data/`, `local/` | Downloaded `NanoJev` checkpoint (`asset/nanojev/`), prepared workloads (`benchmarks/data/`), and local run outputs (`local/`); git-ignored and created automatically during setup |

## Step-by-Step Reproduction Guide

Run all commands below from the repository root (`jevserve/`).

### Step 1: System Requirements & Connecting to a GPU

- **CPU unit & forward tests**: Python 3.12 on Linux or macOS (no GPU required).
- **Full GPU reproduction**: Linux `x86_64`, Python 3.12, an NVIDIA CUDA GPU with at least **24 GiB VRAM** (reference measurements used an NVIDIA RTX 3090), and internet access during initial setup to download Python wheels, `C-Tianyu/NanoJev` weights, and public datasets from Hugging Face.

If you are using a remote GPU server or a Slurm cluster, SSH into the login node and allocate a dedicated single-GPU session (keep paired runs on the same physical GPU model/node for consistent timing):

```sh
# 1. Connect to your GPU cluster or workstation
ssh <username>@<cluster-host>

# 2. If the cluster uses Slurm, request an interactive 1-GPU session
#    (adjust --partition / --account / --nodelist for your environment)
srun --gres=gpu:1 --cpus-per-task=4 --time=02:00:00 --pty /bin/bash

# 3. Confirm the GPU is visible and idle
nvidia-smi

# 4. Clone the repository and enter the project root
git clone <repository-url> jevserve
cd jevserve
```

*(Optional — Shared Storage)*: By default, model weights are stored in `asset/nanojev/` and datasets in `benchmarks/data/`. To place them on a shared filesystem instead, export `JEV_CHECKPOINT` and `JEV_DATA_DIR` before running Step 2:

```sh
export JEV_CHECKPOINT="/path/to/shared/nanojev"
export JEV_DATA_DIR="/path/to/shared/benchmarks-data"
```

### Step 2: Environment, Model & Dataset Setup

#### Option A: Full GPU Setup (Linux `x86_64` + NVIDIA GPU)

Run the three setup scripts in order:

```sh
bash scripts/setup_gpu.sh
bash scripts/setup_model.sh
bash scripts/setup_dataset.sh
```

What each script does:
1. `scripts/setup_gpu.sh`: Creates `.venv-gpu` with Python 3.12, installs the hash-locked dependencies from `requirements/gpu.txt`, installs `jevserve` (`backend` and `scheduler` packages) in editable mode, and verifies CUDA access (`python -m backend check-gpu`).
2. `scripts/setup_model.sh`: Downloads [`C-Tianyu/NanoJev`](https://huggingface.co/C-Tianyu/NanoJev) into `asset/nanojev/` and checks every file against its pinned SHA-256 hash in `src/backend/model/nanojev-release.json`.
3. `scripts/setup_dataset.sh`: Builds and SHA-256-verifies all 16 benchmark request streams under `benchmarks/data/`:
   - `short/`: [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) and [BoolQ](https://huggingface.co/datasets/google/boolq) splits (`public-dev`, `public-eval`), `evolving-short`, and `candidate-edits`.
   - `long/`: [Jev Decisions v1](https://huggingface.co/datasets/samatv256/jev-decisions-v1) multi-step trajectories (16-request `development` set for tuning and disjoint 100-request `pilot` evaluation set across 25 trajectories).
   - `synthetic/`: Seven prompt lengths (`64` to `4,096` state tokens) tokenized with the pinned `NanoJev` tokenizer.
   - `scheduling/`: Combined scheduler workloads (`short`, `long`, and 228-request `mixed`) plus the 29-configuration evaluation plan and timing parameters.

#### Option B: CPU-Only Setup (Local Testing Without a GPU)

If you want to run the complete CPU test suite locally (for example on macOS or a CPU-only Linux machine) without downloading full model weights:

```sh
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
pip install --upgrade pip
pip install torch==2.14.0 transformers==5.17.0 safetensors==0.8.0 numpy==2.5.3 "huggingface-hub>=1.5,<2" datasets==5.1.0
pip install --no-deps -e .

# Download only the NanoJev tokenizer and model config metadata
PYTHON_BIN=python bash scripts/setup_model.sh --metadata-only
```

### Step 3: Run the Automated Test Suite (146 Tests)

Run all unit, layout, and CPU tiny-transformer forward-pass tests with `scripts/test_local.sh`:

```sh
# Using the GPU virtual environment
PYTHON_BIN="$PWD/.venv-gpu/bin/python" bash scripts/test_local.sh

# Or using the CPU virtual environment
PYTHON_BIN="$PWD/.venv-cpu/bin/python" bash scripts/test_local.sh
```

This discovers and runs 146 tests across `tests/backend/`, `tests/scheduler/`, and `tests/benchmarks/`, checking paged KV allocation and prefix isolation, choice and Boolean output equivalence on a tiny CPU Qwen3 backbone, scheduler policy and mode-selection logic, offline replay verification, and benchmark configuration hashes. (Full-checkpoint CUDA tests skip automatically unless `JEVBENCH_CUDA_TEST=1` is set on a GPU host.)

### Step 4: Initialize Your Shell & Run GPU Smoke Checks

Before running any GPU benchmarks, activate `.venv-gpu` and load the benchmark paths in your shell (keep using this same shell for Steps 4–7):

```sh
source .venv-gpu/bin/activate
source scripts/benchmark_env.sh
export JEV_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-repro"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
```

Run a quick end-to-end GPU smoke test for both the serving backend and the scheduler:

```sh
bash scripts/smoke_test.sh smoke

python -m scheduler.cli.gpu_validate \
  --checkpoint "$JEV_CHECKPOINT" \
  --workload "$JEV_LONG_INPUTS/development" \
  --out "local/runs/adaptive-scheduling/$JEV_RUN_ID-cuda"
```

### Step 5: Reproduce Stage 1 — Prefix-Sharing Experiments

Each Stage 1 experiment runs a full-checkpoint CUDA validation check first, then executes 1 warm-up replay and 5 measured replays per configuration in isolated worker processes, verifying zero decoded disagreements and maximum probability error $\le 10^{-5}$ against an unshared reference.

#### 5a. Synthetic Prompt-Length Crossover (7 Lengths, 14 Configurations)

Measures where within-request prefix sharing overtakes full-path batching as prompt state length grows from 64 to 4,096 tokens:

```sh
export SYNTHETIC="$PWD/local/runs/sharing/synthetic/$JEV_RUN_ID"

python -m benchmarks.sharing.synthetic.gpu_validate \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "$SYNTHETIC/preflight.json"

python -m benchmarks.sharing.synthetic.run run \
  --checkpoint "$JEV_CHECKPOINT" \
  --inputs "$JEV_SYNTHETIC_INPUTS" \
  --out "$SYNTHETIC"
```

Output summary: `$SYNTHETIC/results.json` (compare against `benchmarks/sharing/synthetic/metrics.json`).

#### 5b. Short-Request Prefix Sharing (15 Configurations)

Evaluates all five execution settings across `public-eval` (128 ARC-Easy and BoolQ questions), `evolving-short` (60 evolving-state requests), and `candidate-edits` (12 candidate-revision requests), after selecting the candidate microbatch size on `public-dev`:

```sh
python -m benchmarks.sharing.short.gpu_validate \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "local/runs/sharing/short/$JEV_RUN_ID-cuda.json"

python -m benchmarks.sharing.short.matrix \
  --workloads "$JEV_SHORT_INPUTS" \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "local/runs/sharing/short/$JEV_RUN_ID"
```

Output summary: `local/runs/sharing/short/$JEV_RUN_ID/status.json` (compare against `benchmarks/sharing/short/metrics.json`).

#### 5c. Long-Context Multi-Step Prefix Sharing (5 Configurations)

Tunes the candidate microbatch size on the disjoint 16-request `development` trajectories, then evaluates all five execution settings on the 100-request long-context evaluation set (`$JEV_LONG_INPUTS/pilot`, spanning 25 four-step Nemotron and Open-SWE trajectories; note that `full-path-batching` is expected to record an `oom` outcome on a 24 GiB GPU):

```sh
python -m benchmarks.sharing.long.gpu_validate \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "local/runs/sharing/long/$JEV_RUN_ID-cuda.json"

python -m benchmarks.sharing.long.run tune \
  --development "$JEV_LONG_INPUTS/development" \
  --evaluation "$JEV_LONG_INPUTS/pilot" \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "local/runs/sharing/long/$JEV_RUN_ID-tuning"

python -m benchmarks.sharing.long.run matrix \
  --workload "$JEV_LONG_INPUTS/pilot" \
  --checkpoint "$JEV_CHECKPOINT" \
  --selection "local/runs/sharing/long/$JEV_RUN_ID-tuning/selection.json" \
  --orders state-first \
  --out "local/runs/sharing/long/$JEV_RUN_ID"
```

Output summary: `local/runs/sharing/long/$JEV_RUN_ID/metrics.json` and `scorecard.md` (compare against `benchmarks/sharing/long/metrics.json`).

### Step 6: Reproduce Stage 2 — JevSched Scheduler & Ablations

Stage 2 evaluates **29 unique configurations** (145 measured replays across 5 paired trajectory seeds, 16 concurrent closed-loop sessions, 20 GiB GPU allocator budget). Point all four scripts at a single `RUN_ROOT` so shared baseline runs and unshared reference outputs are reused rather than recomputed:

```sh
export CHECKPOINT="$JEV_CHECKPOINT"
export SMOKE_WORKLOAD="$JEV_LONG_INPUTS/development"
export RUN_ROOT="$PWD/local/runs/adaptive-scheduling/$JEV_RUN_ID-eval"
export PYTHON_BIN="$PWD/.venv-gpu/bin/python"

# 1. End-to-end comparison: FIFO, SJF, Cache-First, and JevSched on short, mixed, and long (2 GiB history)
bash benchmarks/scheduling/run_e2e.sh

# 2. Execution-mode vs. queue-ordering ablation on mixed (2 GiB history)
bash benchmarks/scheduling/run_execution_ablation.sh

# 3. Single-rule queue-ordering ablations on mixed (disabling one rule at a time)
bash benchmarks/scheduling/run_ordering_ablations.sh

# 4. KV history-budget sweep on mixed across 0, 0.5, 2, and 4 GiB
bash benchmarks/scheduling/run_history_sweep.sh
```

**Running under cluster time limits:** You can list the individual configuration IDs in any script without a GPU, and run one configuration per GPU allocation into the same `RUN_ROOT` (on the same physical GPU):

```sh
bash benchmarks/scheduling/run_e2e.sh --list
bash benchmarks/scheduling/run_e2e.sh --only mixed/adaptive/prefix-adaptive/2gib
```

**Running JevSched standalone on a single workload:** You can also invoke the scheduler CLI directly (`jevsched` or `python -m scheduler.cli.run`):

```sh
python -m scheduler.cli.run \
  --workload "$INPUTS/workloads/mixed" \
  --checkpoint "$JEV_CHECKPOINT" \
  --policy prefix-adaptive \
  --gpu-budget-gib 20 \
  --history-budget-gib 2 \
  --active-sessions 16 \
  --trajectory-seeds 0 1 2 3 4 \
  --timing-profile "$INPUTS/timing.json" \
  --out "local/runs/adaptive-scheduling/$JEV_RUN_ID-single"
```

### Step 7: Offline Verification & Reference Comparison

After all four Stage 2 scripts finish, run the offline verifier (no GPU required) to re-audit every saved replay's dispatch decisions, KV-cache provenance, and numerical equivalence against the unshared references, and produce a consolidated metrics file:

```sh
python -m benchmarks.scheduling.verify_results \
  --campaign "$RUN_ROOT" \
  --inputs "$INPUTS" \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "local/results/$JEV_RUN_ID/scheduling.json"
```

Compare your generated outputs against the reference metrics committed in `benchmarks/`:

| Experiment | Reference Metrics File | Fresh Reproduction Output |
|---|---|---|
| Stage 1 — Synthetic length crossover | `benchmarks/sharing/synthetic/metrics.json` | `local/runs/sharing/synthetic/$JEV_RUN_ID/results.json` |
| Stage 1 — Short-request sharing | `benchmarks/sharing/short/metrics.json` | `local/runs/sharing/short/$JEV_RUN_ID/status.json` |
| Stage 1 — Long-context sharing | `benchmarks/sharing/long/metrics.json` | `local/runs/sharing/long/$JEV_RUN_ID/metrics.json` |
| Stage 2 — JevSched & ablations (29 configs) | `benchmarks/scheduling/metrics.json` | `local/results/$JEV_RUN_ID/scheduling.json` |

Every accepted configuration requires `0` decoded answer disagreements and maximum probability error $\le 10^{-5}$ against the independent unshared reference.
