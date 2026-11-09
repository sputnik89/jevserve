#!/usr/bin/env bash
# Invoked inside one Slurm GPU allocation; no shared home mount is required.
set -Eeuo pipefail
work="$(cd "$1" && pwd)"
experiment="$work/experiments/intra-request-state-length"
results="$work/results"
mkdir "$results"
finish() {
  result=$?
  trap - EXIT
  printf '%s\n' "$result" > "$results/exit-code.txt"
  tar -czf "$work/results.tar.gz" -C "$work" results
  printf '\nJEVSERVE_RESULTS_BASE64_BEGIN\n'
  base64 -w 76 "$work/results.tar.gz"
  printf 'JEVSERVE_RESULTS_BASE64_END\n'
  exit "$result"
}
trap finish EXIT
trap 'exit 143' TERM
printf 'SLURM_JOB_ID=%s\nSLURM_JOB_NODELIST=%s\n' "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" | tee "$results/job.txt"
sha256sum "$work/source.tar.gz" > "$results/source-sha256.txt"
if [[ -f "$work/offline-assets.json" ]]; then
  cp "$work/offline-assets.json" "$results/offline-assets.json"
fi
lock_hash="$(sha256sum "$work/benchmark/requirements-gpu.txt" | cut -c1-12)"
runtime="/tmp/jevserve-intra-runtime-${USER}-${lock_hash}"
mkdir -p "$runtime/cache" "$runtime/tmp"
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache" HF_HOME="$runtime/cache/huggingface"
export PIP_CACHE_DIR="$runtime/cache/pip" TORCH_HOME="$runtime/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/inductor" TRITON_CACHE_DIR="$runtime/cache/triton"
export CUDA_CACHE_PATH="$runtime/cache/cuda"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
printf 'RUNTIME=%s\nWORK=%s\n' "$runtime" "$work" | tee "$results/paths.txt"
nvidia-smi -q > "$results/nvidia-before.txt"
python_bin="$runtime/.venv-gpu/bin/python"
offline_options=()
if [[ -d "$work/offline-wheels" ]]; then
  offline_options=(--no-index --find-links "$work/offline-wheels")
fi
if [[ ! -f "$runtime/environment-ready.txt" ]]; then
  printf '%s\n' 'STAGE: install hash-locked CUDA dependencies'
  python3.12 -m venv --without-pip "$runtime/.venv-gpu"
  # The pinned installer lives outside the measured Python environment. Parallel
  # wheel downloads avoid the serial campus-proxy bottleneck; compute dependency
  # versions and their required hashes still come solely from the existing lock.
  bootstrap="$runtime/bootstrap-uv-0.12.13"
  if [[ ! -f "$bootstrap/uv/__main__.py" ]]; then
    python3.12 -m pip install --target "$bootstrap" --only-binary=:all: --progress-bar=off \
      "${offline_options[@]}" uv==0.12.13
  fi
  export UV_CACHE_DIR="$runtime/cache/uv" UV_CONCURRENT_DOWNLOADS=16
  PYTHONPATH="$bootstrap" python3.12 -m uv --version > "$results/bootstrap-tool.txt"
  PYTHONPATH="$bootstrap" python3.12 -m uv --system-certs --no-config pip install \
    --python "$python_bin" --require-hashes --only-binary=:all: --strict \
    "${offline_options[@]}" -r "$work/benchmark/requirements-gpu.txt"
  PYTHONPATH="$bootstrap" python3.12 -m uv --no-config pip check --python "$python_bin"
  printf '%s\n' "$lock_hash" > "$runtime/environment-ready.txt"
fi
cd "$work/benchmark"
printf '%s\n' 'STAGE: CUDA and Qwen3 preflight'
"$python_bin" -m jevbench check-gpu --out "$results/hardware.json"
checkpoint="$runtime/models/nanojev"
if [[ -d "$work/offline-model" ]]; then
  checkpoint="$work/offline-model"
fi
if ! "$python_bin" -c 'from jevbench.nanojev import verify_bundle; import sys; verify_bundle(sys.argv[1])' "$checkpoint"; then
  printf '%s\n' 'STAGE: download and verify pinned NanoJev model'
  "$python_bin" -m jevbench download-model --out "$checkpoint"
fi
mkdir -p "$work/benchmark/models"
ln -s "$checkpoint" "$work/benchmark/models/nanojev"
cd "$work"
printf '%s\n' 'STAGE: experiment semantic tests'
"$python_bin" -m unittest discover -s "$experiment" -p 'test_*.py' -v 2>&1 | tee "$results/tests.log"
printf '%s\n' 'STAGE: full-checkpoint CUDA executor preflight'
"$python_bin" "$experiment/gpu_validate.py" --checkpoint "$checkpoint" --out "$results/gpu-validation.json"
printf '%s\n' 'STAGE: prepare exact token-length controls'
"$python_bin" "$experiment/run.py" prepare --checkpoint "$checkpoint" --out "$results/sweep"
printf '%s\n' 'STAGE: run 14 isolated CUDA trials'
"$python_bin" "$experiment/run.py" run --out "$results/sweep" --device cuda:0
nvidia-smi -q > "$results/nvidia-after.txt"
