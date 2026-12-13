#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd -P)/.."
source scripts/benchmark_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

python_bin="${PYTHON_BIN:-.venv-gpu/bin/python}"
if [[ -z "${PYTHON_BIN:-}" && ! -x "$python_bin" ]]; then python_bin=python3; fi
if (( $# )); then
  echo 'Usage: bash scripts/setup_dataset.sh' >&2
  exit 2
fi

"$python_bin" -c 'from backend.model.nanojev import verify_bundle; import sys; verify_bundle(sys.argv[1], metadata_only=True)' \
  "$JEV_CHECKPOINT" || { echo 'Run bash scripts/setup_model.sh first.' >&2; exit 1; }

if [[ ! -e "$JEV_SHORT_INPUTS" ]]; then
  "$python_bin" -m benchmarks.sharing.short.prepare --out "$JEV_SHORT_INPUTS"
fi
if [[ ! -e "$JEV_LONG_INPUTS" ]]; then
  "$python_bin" -m benchmarks.sharing.long.prepare --checkpoint "$JEV_CHECKPOINT" \
    --out "$JEV_LONG_INPUTS" --workers 4
fi
if [[ ! -e "$JEV_SYNTHETIC_INPUTS" ]]; then
  "$python_bin" -m benchmarks.sharing.synthetic.run prepare --checkpoint "$JEV_CHECKPOINT" \
    --out "$JEV_SYNTHETIC_INPUTS"
fi
"$python_bin" -m benchmarks.common.inputs --short "$JEV_SHORT_INPUTS" --long "$JEV_LONG_INPUTS" \
  --synthetic "$JEV_SYNTHETIC_INPUTS"

if [[ ! -e "$INPUTS" ]]; then
  "$python_bin" -m benchmarks.scheduling.benchmark prepare --paper \
    --short-workload "$JEV_SHORT_INPUTS/public-eval" --long-workload "$JEV_LONG_INPUTS/pilot" \
    --out "$INPUTS"
fi
"$python_bin" - <<'PY'
import os
from pathlib import Path

from backend.contract import read_json
from benchmarks.common.inputs import SCHEDULING, verify_inputs
from benchmarks.scheduling.matrix import paper_conditions
from benchmarks.sharing.synthetic.run import check_prepared

check_prepared(Path(os.environ['JEV_SYNTHETIC_INPUTS']))
inputs = Path(os.environ['INPUTS'])
verify_inputs(inputs / 'workloads', SCHEDULING)
if (read_json(inputs / 'plan.json')['conditions'] != list(paper_conditions()) or
        read_json(inputs / 'timing.json') != read_json('benchmarks/scheduling/configs/benchmark.json')['timing']):
    raise SystemExit('Scheduler plan differs from the paper. Set INPUTS to a fresh path.')
print('Verified 3 scheduling streams and the 29-condition paper plan.')
PY
