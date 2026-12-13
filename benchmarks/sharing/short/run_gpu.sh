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
source "$work/scripts/benchmark_env.sh"
checkpoint=$JEV_CHECKPOINT
python_bin="${PYTHON_BIN:-python3}"
runtime="$work/runtime"
mkdir -p "$runtime/tmp" "$runtime/cache"
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache"
export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/inductor" TRITON_CACHE_DIR="$runtime/cache/triton"
export CUDA_CACHE_PATH="$runtime/cache/cuda" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
printf 'WORK=%s\nJOB=%s\n' "$work" "$SLURM_JOB_ID" | tee "$work/results/job.txt"
sha256sum "$work/source.tar.gz" > "$work/results/source-sha256.txt"
cd "$work"
export PYTHONPATH="$work/src:$work"
"$python_bin" -c 'from backend.model.nanojev import verify_bundle; import sys; verify_bundle(sys.argv[1])' "$checkpoint"
"$python_bin" -m unittest discover -t . -s tests/benchmarks/sharing/short -p 'test_*.py' -v > results/tests.log 2>&1
"$python_bin" -m benchmarks.sharing.short.gpu_validate --checkpoint "$checkpoint" --out results/gpu-validation.json
workloads=$JEV_SHORT_INPUTS
if [[ -d "$work/workloads" ]]; then workloads="$work/workloads"; fi
"$python_bin" -m benchmarks.sharing.short.matrix --workloads "$workloads" --checkpoint "$checkpoint" --out "$work/results/evaluation"
