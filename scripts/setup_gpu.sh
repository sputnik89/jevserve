#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd -P)/.."

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# This environment is separate from the dependency-free local demo environment.
python_bin="${PYTHON_BIN:-python3.12}"
"$python_bin" -c 'import platform,sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"; assert platform.system() == "Linux" and platform.machine() == "x86_64", "GPU lock targets Linux x86_64"'
"$python_bin" -m venv .venv-gpu
.venv-gpu/bin/python -m pip install --require-hashes --only-binary=:all: -r requirements/gpu.txt
.venv-gpu/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv-gpu/bin/python -m pip check
.venv-gpu/bin/python -m backend check-gpu
printf '%s\n' 'GPU environment ready. Next, run bash scripts/setup_model.sh and bash scripts/setup_dataset.sh.'
