# Run the experiments

The sharing studies answer [RQ1 to RQ4](../docs/research-questions.md). The scheduler benchmarks evaluate the implementation in `src/jevserve/` with a fixed combined-sharing backend.

| Study | Workload and comparison | Completed results |
|---|---|---|
| Short-sequence sharing | 128 public ARC-Easy/BoolQ questions, 60 controlled evolving-state requests, and 12 candidate revisions; five execution settings at both prompt orders | [30 accepted conditions](../reports/short-decision-sharing/README.md) |
| Real long-sequence sharing | 100 Jev Decisions requests from 25 Nemotron/Open-SWE trajectories; the same execution settings and prompt orders | [Eight accepted conditions and two full-batch OOMs](../reports/real-decision-sharing/README.md) |
| Scheduler policy and cache pressure | FIFO, cache-first, SJF, and adaptive; short, long, and mixed workloads | [28 accepted conditions, 140 measured replays](../reports/adaptive-scheduling/20261129-benchmark-performance-01/chunk-13/README.md) |

For RQ1, compare independent full batching and microbatching with **within-request sharing only**. Cross-request sharing is disabled. RQ2 compares within-request sharing against **combined within- and cross-request sharing**. RQ3 varies retained history between 4,096 and 8,192 slots; RQ4 changes prompt order. Candidate suffixes stay private in every shared execution.

## Setup and inputs

Run all commands from the repository root, in the same shell. Use Linux x86_64, Python 3.12, and an allocated NVIDIA GPU. Published measurements used an RTX 3090 with 24 GiB. Keep tuning, references, and evaluation on the same physical GPU. Setup needs internet access and downloads the pinned model and hash-locked dependencies.

```sh
bash scripts/setup_gpu.sh
source .venv-gpu/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export JEV_CHECKPOINT="$PWD/models/nanojev"
export JEV_SHORT_INPUTS="$PWD/data/short-decision-sharing"
export JEV_LONG_INPUTS="$PWD/data/jev-decisions/reconstructed-20261127"
export JEV_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-reproduction"
```

Workloads and model weights are git-ignored. If the frozen inputs are absent, follow [input reconstruction](../docs/reproducing-experiment-inputs.md), which sets new input paths and checks the request hashes. Short inputs must contain `public-dev`, `public-eval`, `evolving-short`, and `candidate-edits`; long inputs must contain `pilot` and trajectory-disjoint `development` directories.

The commands below create new output directories. Use a new `JEV_RUN_ID` for a fresh attempt. The study-specific `run_gpu.sh` files contain historical cluster paths; use the Python entry points below on another machine.

## Short-sequence sharing

```sh
python -m unittest discover -s tests/short-decision-sharing -p 'test_*.py' -v
python experiments/short-decision-sharing/gpu_validate.py \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "runs/short-decision-sharing/$JEV_RUN_ID-cuda.json"
python experiments/short-decision-sharing/matrix.py \
  --workloads "$JEV_SHORT_INPUTS" --checkpoint "$JEV_CHECKPOINT" \
  --out "runs/short-decision-sharing/$JEV_RUN_ID"
```

The matrix selects a candidate microbatch size from 1/2/4/8 on public development data, creates independent references, and runs all 30 conditions. Each condition has one warm-up and five measured replays. Read `status.json` for acceptance and each condition's `summary.json` and `*-audit.json` for metrics and verification.

## Real long-sequence sharing

```sh
python -m unittest discover -s tests/real-decision-sharing -p 'test_*.py' -v
python experiments/real-decision-sharing/gpu_validate.py \
  --checkpoint "$JEV_CHECKPOINT" \
  --out "runs/real-decision-sharing/$JEV_RUN_ID-cuda.json"
python experiments/real-decision-sharing/run.py tune \
  --development "$JEV_LONG_INPUTS/development" --evaluation "$JEV_LONG_INPUTS/pilot" \
  --checkpoint "$JEV_CHECKPOINT" --out "runs/real-decision-sharing/$JEV_RUN_ID-tuning"
python experiments/real-decision-sharing/run.py matrix \
  --workload "$JEV_LONG_INPUTS/pilot" --checkpoint "$JEV_CHECKPOINT" \
  --selection "runs/real-decision-sharing/$JEV_RUN_ID-tuning/selection.json" \
  --orders state-first question-first --out "runs/real-decision-sharing/$JEV_RUN_ID"
```

Tuning uses 16 decisions from four separate trajectories. Evaluation runs ten conditions with one warm-up and five measured replays each, then writes `metrics.json` and `scorecard.md` in the run directory. Full independent batching ran out of memory in the published run; retain OOM records as outcomes. The pilot selects long contexts, so its results do not describe the full Jev Decisions dataset.

## Scheduler benchmarks

The policy comparison uses a 2 GiB global history budget on short, long, and mixed workloads. Cache pressure uses 0.5/2/4 GiB on long and mixed workloads, sharing the 2 GiB results with the first comparison. All policies use combined sharing, 8,192 retained slots per trajectory, 16 active sessions, and the same initial timing estimates. A successor becomes ready after its predecessor finishes; history stays isolated by trajectory. Public questions become independent one-request sessions.

```sh
python -m unittest discover -s tests/scheduler -p 'test_*.py' -v
python src/jevserve/gpu_validate.py \
  --checkpoint "$JEV_CHECKPOINT" --workload "$JEV_LONG_INPUTS/development" \
  --out "runs/adaptive-scheduling/$JEV_RUN_ID-cuda"
python experiments/scheduler-benchmarks/benchmark.py prepare \
  --short-workload "$JEV_SHORT_INPUTS/public-eval" --long-workload "$JEV_LONG_INPUTS/pilot" \
  --out "runs/adaptive-scheduling/$JEV_RUN_ID-inputs"
python experiments/scheduler-benchmarks/benchmark.py run \
  --plan "runs/adaptive-scheduling/$JEV_RUN_ID-inputs/plan.json" \
  --checkpoint "$JEV_CHECKPOINT" --out "runs/adaptive-scheduling/$JEV_RUN_ID" \
  --report-out "reports/adaptive-scheduling/$JEV_RUN_ID"
```

This runs 28 unique conditions with five paired seeds each, plus warm-ups and independent references. Read the generated report's `README.md` and `metrics.json` for throughput, queue wait, end-to-end latency, memory, reuse, and output accuracy, including separate short/long latency in the mixed workload. No deadlines are assigned.

For limited GPU allocations, add `--max-conditions 2` to `run`. Continue with the same command plus `--resume` and a fresh `--report-out` path on the same physical GPU. A partial matrix exits nonzero and reports pending conditions. Resume preserves failed attempts; it does not retry them.

Re-audit saved scheduler results without GPU execution:

```sh
python experiments/scheduler-benchmarks/benchmark.py report \
  --plan "runs/adaptive-scheduling/$JEV_RUN_ID-inputs/plan.json" \
  --run "runs/adaptive-scheduling/$JEV_RUN_ID" --checkpoint "$JEV_CHECKPOINT" \
  --out "reports/adaptive-scheduling/$JEV_RUN_ID-audit"
```

## Interpreting a run

All comparisons use FP32 with TF32 disabled and fresh workers. Acceptance requires complete coverage, zero decoded disagreements against the same-order independent reference, and maximum absolute probability error at most `1e-5`. Audits also check identities and reuse provenance. Equal aggregate accuracy alone does not establish correctness.

Keep raw evidence under `runs/` and readable reports under `reports/`. Preserve frozen inputs, manifests, and failed attempts. To reproduce a historical implementation exactly, use that run's frozen source archive and recorded environment; current-code runs record new source identities. Historical [cross-request-only](cross-request-only/README.md) and [synthetic state-length](intra-request-state-length/README.md) studies have separate scopes. Retired snapshots are under `archive/`.
