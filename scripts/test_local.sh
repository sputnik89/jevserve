#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd -P)/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
python_bin="${PYTHON_BIN:-python3}"

# Separate processes keep the two studies' local run/executor modules isolated.
for suite in jevbench short-decision-sharing real-decision-sharing scheduler; do
  "$python_bin" -m unittest discover -s "tests/$suite" -p 'test_*.py' -v
done
