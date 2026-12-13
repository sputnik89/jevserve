#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd -P)/.."
source scripts/benchmark_env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python_bin="${PYTHON_BIN:-.venv-gpu/bin/python}"
if [[ -z "${PYTHON_BIN:-}" && ! -x "$python_bin" ]]; then python_bin=python3; fi
exec "$python_bin" -m backend download-model --out "$JEV_CHECKPOINT" "$@"
