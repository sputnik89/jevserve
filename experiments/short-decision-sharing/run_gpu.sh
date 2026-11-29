#!/usr/bin/env bash
set -Eeuo pipefail
work="$1"
mkdir "$work/results"
finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" > "$work/results/exit-code.txt"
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
printf 'WORK=%s\nJOB=%s\n' "$work" "$SLURM_JOB_ID" | tee "$work/results/job.txt"
sha256sum "$work/source.tar.gz" > "$work/results/source-sha256.txt"
cd "$work"
mkdir -p models
ln -s "$checkpoint" models/nanojev
export PYTHONPATH="$work/src"
"$python_bin" -c 'from jevbench.nanojev import verify_bundle; import sys; verify_bundle(sys.argv[1])' "$checkpoint"
"$python_bin" -m unittest discover -s tests/short-decision-sharing -p 'test_*.py' -v > results/tests.log 2>&1
"$python_bin" experiments/short-decision-sharing/gpu_validate.py --checkpoint "$checkpoint" --out results/gpu-validation.json
"$python_bin" experiments/short-decision-sharing/matrix.py --workloads "$work/workloads" --checkpoint "$checkpoint" --out "$work/results/evaluation"
