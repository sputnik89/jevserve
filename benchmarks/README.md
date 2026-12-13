# Reproduce the experiments

Run from the repository root on Linux x86_64 with Python 3.12 and a CUDA GPU. We measured the reference results on a 24 GiB RTX 3090. On Slurm, use the same physical GPU across paired runs. Each run creates fresh measurements and audits without reading any previous results.

[Inputs](#setup-and-inputs) · [Sharing](#prefix-sharing) · [Scheduling](#scheduling) · [Verify the campaign](#verify-the-campaign)

## Setup and inputs

Run these commands once from the repository root. The first setup needs network access for Python packages and Hugging Face downloads. It creates the input directories automatically.

By default, the checkpoint lives in `asset/nanojev/` and the prepared workloads live in `benchmarks/data/`. Git ignores the generated files. Measurements and summaries go under `local/`. If you use [shared storage](#shared-storage), set those paths first.

```sh
bash scripts/setup_gpu.sh
bash scripts/setup_model.sh
bash scripts/setup_dataset.sh
```

- [GPU setup](../scripts/setup_gpu.sh) creates `.venv-gpu`, installs the locked dependencies and checks CUDA.
- [Model setup](../scripts/setup_model.sh) downloads the full [NanoJev](https://huggingface.co/C-Tianyu/NanoJev) checkpoint to `asset/nanojev/` and verifies the files against the [release hashes](../src/backend/model/nanojev-release.json).
- [Dataset setup](../scripts/setup_dataset.sh) prepares the inputs below and verifies all 16 request streams against the [expected hashes](common/inputs.py). It also checks the scheduler plan and timing settings. It runs on CPU and needs the model tokenizer and configuration.

| Inputs | Source | Default directory under `benchmarks/data/` |
|---|---|---|
| Short | [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc), [BoolQ](https://huggingface.co/datasets/google/boolq) and generated edits | `short/` |
| Long | [Jev Decisions v1](https://huggingface.co/datasets/samatv256/jev-decisions-v1) test shard | `long/` |
| Synthetic | Seven lengths generated with the pinned tokenizer | `synthetic/` |
| Scheduling | 128 short questions, 100 long decisions and a mix of all 228 requests | `scheduling/` |

Dataset setup verifies and reuses existing directories. Synthetic plans identify the expected weights by SHA-256. If a source change invalidates a plan, set `JEV_SYNTHETIC_INPUTS` to a fresh directory and rerun dataset setup.

For CPU-only preparation, use the [CPU environment](../README.md#run-the-cpu-tests) and run `PYTHON_BIN=python bash scripts/setup_dataset.sh` after model metadata setup. GPU inference needs the full checkpoint.

### Shared storage

To share a checkpoint and datasets across checkouts, set these variables before setup and in each job. Use absolute paths accessible on the GPU node.

```sh
export JEV_CHECKPOINT="/shared/$USER/jevserve/asset/nanojev"
export JEV_DATA_DIR="/shared/$USER/jevserve/benchmarks/data"
```

You can also set individual input directories with `JEV_SHORT_INPUTS`, `JEV_LONG_INPUTS`, `JEV_SYNTHETIC_INPUTS` and `INPUTS` (scheduling). Set `HF_HOME` to reuse an existing Hugging Face cache.

For existing shared stores, setting `JEV_HOME` retains the previous `models/nanojev/`, `data/experiment-inputs/{short,long}/` and `data/{synthetic,scheduling}/paper-inputs/` layout. Leave it unset for the new defaults.

### Start a measurement run

Run this block in each new shell, then use the same shell for the remaining commands. The [environment file](../scripts/benchmark_env.sh) sets the model and dataset paths. A fresh run ID keeps measurements separate while reusing the same inputs.

```sh
source .venv-gpu/bin/activate
source scripts/benchmark_env.sh
export JEV_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-repro"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
```

## CUDA checks

The smoke script writes its workload to `benchmarks/data/smoke/` and the corresponding audit and measurements to `local/runs/smoke/`.

```sh
bash scripts/smoke_test.sh smoke
python -m scheduler.cli.gpu_validate \
  --checkpoint "$JEV_CHECKPOINT" \
  --workload "$JEV_LONG_INPUTS/development" \
  --out "local/runs/adaptive-scheduling/$JEV_RUN_ID-cuda"
```

## Prefix sharing

### Synthetic state-length crossover

```sh
export SYNTHETIC="$PWD/local/runs/sharing/synthetic/$JEV_RUN_ID"
python -m benchmarks.sharing.synthetic.gpu_validate --checkpoint "$JEV_CHECKPOINT" --out "$SYNTHETIC/preflight.json"
python -m benchmarks.sharing.synthetic.run run --checkpoint "$JEV_CHECKPOINT" --inputs "$JEV_SYNTHETIC_INPUTS" --out "$SYNTHETIC"
```

### Short-sequence sharing

```sh
python -m benchmarks.sharing.short.gpu_validate \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "local/runs/sharing/short/$JEV_RUN_ID-cuda.json"
python -m benchmarks.sharing.short.matrix \
  --workloads "$JEV_SHORT_INPUTS" \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "local/runs/sharing/short/$JEV_RUN_ID"
```

### Real long-sequence sharing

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

## Scheduling

Dataset setup prepares all 29 scheduler configurations. The four scripts share reference runs and reuse overlapping conditions in one `RUN_ROOT`. Each condition has one warm-up and five paired seeds. Each replay must match
the reference decisions with maximum probability error at most `1e-5`.

```sh
export CHECKPOINT="$JEV_CHECKPOINT"
export SMOKE_WORKLOAD="$JEV_LONG_INPUTS/development"
export RUN_ROOT="$PWD/local/runs/adaptive-scheduling/$JEV_RUN_ID-eval"
export PYTHON_BIN="$PWD/.venv-gpu/bin/python"

bash benchmarks/scheduling/run_e2e.sh
bash benchmarks/scheduling/run_execution_ablation.sh
bash benchmarks/scheduling/run_ordering_ablations.sh
bash benchmarks/scheduling/run_history_sweep.sh
```

To list individual condition IDs or run one condition under a GPU time limit, use the same campaign variables.

```sh
bash benchmarks/scheduling/run_e2e.sh --list
bash benchmarks/scheduling/run_e2e.sh --only mixed/adaptive/prefix-adaptive/2gib
```

## Verify the campaign

Recompute scheduler decisions, cache provenance, output equivalence and metrics from the saved replays. The verifier needs the model metadata, frozen inputs and complete campaign directory. It runs without CUDA and refuses to overwrite a previous report.

```sh
python -m benchmarks.scheduling.verify_results --campaign "$RUN_ROOT" --inputs "$INPUTS" \
  --checkpoint "$JEV_CHECKPOINT" --out "local/results/$JEV_RUN_ID/scheduling.json"
```

| Reference metrics | Expected coverage | New run output |
|---|---|---|
| [Synthetic](sharing/synthetic/metrics.json) | Seven paired lengths, 14 conditions | `$SYNTHETIC/results.json` |
| [Short](sharing/short/metrics.json) | 15 accepted conditions, 75 measured replays | `local/runs/sharing/short/$JEV_RUN_ID/status.json` |
| [Long](sharing/long/metrics.json) | Five conditions, including full batching which may run out of memory | `local/runs/sharing/long/$JEV_RUN_ID/metrics.json` |
| [Scheduling](scheduling/metrics.json) | 29 conditions, 145 replays, 28,500 request evaluations | `local/results/$JEV_RUN_ID/scheduling.json` |

Check for zero decoded disagreements and maximum probability error ≤ `1e-5`. A long full-batch OOM has no speedup and makes `all_accepted` false. Check each row's status. Other failures stop the run. Compare throughput and latency as medians across five replays. They can vary with hardware and load.

See the [sharing protocol](sharing/) and [scheduler evaluation plan](scheduling/) for details on the settings held constant across runs.
