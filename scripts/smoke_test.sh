#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd -P)/.."

source scripts/benchmark_env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

mode="${1:-smoke}"
case "$mode" in
  smoke|tasks|synthetic) ;;
  *) printf '%s\n' 'Usage: bash scripts/smoke_test.sh [smoke|tasks|synthetic] [new-output-directory]' >&2; exit 2 ;;
esac
out="${2:-local/runs/smoke/gpu-${mode}-$(date -u +%Y%m%dT%H%M%SZ)}"
workload="${SMOKE_INPUTS:-$JEV_DATA_DIR/smoke/$(basename "$out")}"
if [[ -e "$out" ]]; then
  printf 'Output already exists: %s\n' "$out" >&2
  exit 2
fi
if [[ -e "$workload" ]]; then
  printf 'Workload already exists: %s\n' "$workload" >&2
  exit 2
fi
python_bin="${PYTHON_BIN:-.venv-gpu/bin/python}"
device="${GPU_DEVICE:-cuda:0}"
config="${EXECUTOR_CONFIG:-scripts/configs/nanojev-smoke.json}"
mkdir -p "$out"
checkpoint="$("$python_bin" -c 'import json,os,sys; print(json.load(open(sys.argv[1])).get("checkpoint_dir", os.environ["JEV_CHECKPOINT"]))' "$config")"
max_length="$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("max_length") or "")' "$config")"
audit_options=()
if [[ -n "$max_length" ]]; then
  audit_options=(--max-length "$max_length")
fi
"$python_bin" -m backend check-gpu --device "$device" --out "$out/hardware.json"
case "$mode" in
  smoke)
    "$python_bin" -m backend prepare --input tests/fixtures/requests.jsonl --provenance tests/fixtures/provenance.json --out "$workload"
    ;;
  tasks)
    "$python_bin" -m backend tasks --partition "${PARTITION:-eval}" --limit "${LIMIT_PER_TASK:-64}" --out "$workload"
    ;;
  synthetic)
    "$python_bin" -m backend token-grid --checkpoint "$checkpoint" --out "$workload"
    ;;
esac
"$python_bin" -m backend audit --workload "$workload" --checkpoint "$checkpoint" \
  "${audit_options[@]}" --out "$out/token-audit.json"
"$python_bin" -m backend run --workload "$workload" --executor backend.model.nanojev:p0 \
  --executor-config "$config" --device "$device" --batch-size "${REQUEST_BATCH_SIZE:-1}" \
  --warmup 1 --repeats "${REPEATS:-5}" --out "$out/p0"
printf 'Workload: %s\nResults: %s/p0/scorecard.md\n' "$workload" "$out"
