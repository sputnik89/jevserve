# GPU setup

Run from the repository root on Linux x86_64 with Python 3.12 and an allocated NVIDIA GPU:

```sh
bash scripts/setup_gpu.sh
source .venv-gpu/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
bash scripts/run_gpu.sh smoke
```

Setup installs the hash-locked dependencies from `requirements/requirements-gpu.txt`, checks CUDA kernels, and downloads the pinned NanoJev model into `models/nanojev/`. The smoke run writes to a new directory under `runs/smoke/`.

Follow the [experiment README](../experiments/README.md) for the sharing studies and scheduler benchmarks. Published measurements used an RTX 3090 with 24 GiB; keep matched comparisons on one physical GPU. CUDA validation must pass before performance measurement.

[Saved cluster access commands](history/gpu-remote-access.md) describe the original course environment. Cluster access was not tested during this reorganization. Historical cross-request-only instructions remain in their [study README](../experiments/cross-request-only/README.md).
