#!/usr/bin/env bash
set -Eeuo pipefail
work="$1"
mode="$2"
order="${3:-state-first}"
results="$work/results"
mkdir "$results"
finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" > "$results/exit-code.txt"
  tar -czf "$work/results.tar.gz" -C "$work" results
  printf '\nJEVSERVE_RESULTS_BASE64_BEGIN\n'
  base64 -w 76 "$work/results.tar.gz"
  printf 'JEVSERVE_RESULTS_BASE64_END\n'
  exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM
runtime=/tmp/jevserve-intra-runtime-kwzheng26-f2e65ed3b07a
checkpoint=/tmp/jevserve-intra-26048-gHFcXh/offline-model
python_bin="$runtime/.venv-gpu/bin/python"
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache" HF_HOME="$runtime/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/inductor" TRITON_CACHE_DIR="$runtime/cache/triton"
export CUDA_CACHE_PATH="$runtime/cache/cuda" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
printf 'WORK=%s\nJOB=%s\nMODE=%s\n' "$work" "$SLURM_JOB_ID" "$mode" | tee "$results/job.txt"
sha256sum "$work/source.tar.gz" > "$results/source-sha256.txt"
cd "$work"
mkdir -p models
ln -s "$checkpoint" models/nanojev
export PYTHONPATH="$work/src"
"$python_bin" -c 'from jevbench.nanojev import verify_bundle; import sys; verify_bundle(sys.argv[1])' "$checkpoint"
if [[ "$mode" == prepare ]]; then
  "$python_bin" experiments/real-decision-sharing/prepare.py --shard "$work/test.parquet" --checkpoint "$checkpoint" --out "$results/prepared" --workers 4
  exit 0
fi
"$python_bin" -m unittest discover -s tests/real-decision-sharing -p 'test_*.py' -v > "$results/tests.log" 2>&1
"$python_bin" experiments/real-decision-sharing/gpu_validate.py --checkpoint "$checkpoint" --out "$results/gpu-validation.json"
dataset="$work/data/jev-decisions/reconstructed-20261127"
if [[ "$mode" == tune ]]; then
  "$python_bin" experiments/real-decision-sharing/run.py tune --development "$dataset/development" --evaluation "$dataset/pilot" --checkpoint "$checkpoint" --out "$results/microbatch-selection"
elif [[ "$mode" == evaluation ]]; then
  cp "$work/selection.json" "$results/selection.json"
  "$python_bin" experiments/real-decision-sharing/run.py matrix --workload "$dataset/pilot" --checkpoint "$checkpoint" --selection "$work/selection.json" --out "$results/evaluation" --orders "$order"
fi
