#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd -P)/.."

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

mode="${1:-smoke}"
case "$mode" in
  smoke|tasks|synthetic) ;;
  *) printf '%s\n' 'Usage: bash scripts/run_gpu.sh [smoke|tasks|synthetic] [new-output-directory]' >&2; exit 2 ;;
esac
out="${2:-runs/smoke/gpu-${mode}-$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ -e "$out" ]]; then
  printf 'Output already exists: %s\n' "$out" >&2
  exit 2
fi
python_bin=.venv-gpu/bin/python
device="${GPU_DEVICE:-cuda:0}"
config="${EXECUTOR_CONFIG:-scripts/configs/nanojev-smoke.json}"
checkpoint="$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("checkpoint_dir", "models/nanojev"))' "$config")"
max_length="$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("max_length") or "")' "$config")"
audit_options=()
if [[ -n "$max_length" ]]; then
  audit_options=(--max-length "$max_length")
fi
mkdir -p "$out"
"$python_bin" -m jevbench check-gpu --device "$device" --out "$out/hardware.json"
case "$mode" in
  smoke)
    "$python_bin" -m jevbench prepare --input tests/fixtures/requests.jsonl --provenance tests/fixtures/provenance.json --out "$out/workload"
    ;;
  tasks)
    "$python_bin" -m jevbench tasks --partition "${PARTITION:-eval}" --limit "${LIMIT_PER_TASK:-64}" --out "$out/workload"
    ;;
  synthetic)
    "$python_bin" -m jevbench token-grid --checkpoint "$checkpoint" --out "$out/workload"
    ;;
esac
"$python_bin" -m jevbench audit --workload "$out/workload" --checkpoint "$checkpoint" \
  "${audit_options[@]}" --out "$out/token-audit.json"
"$python_bin" -m jevbench run --workload "$out/workload" --executor jevbench.nanojev:p0 \
  --executor-config "$config" --device "$device" --batch-size "${REQUEST_BATCH_SIZE:-1}" \
  --warmup 1 --repeats "${REPEATS:-5}" --out "$out/p0"
printf 'Results: %s/p0/scorecard.md\n' "$out"
