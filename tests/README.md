# Local tests

Run from the repository root with the pinned runtime and model tokenizer available:

```sh
PYTHON_BIN="$PWD/.venv-model-test/bin/python" bash scripts/test_local.sh
```

On a GPU host, use `.venv-gpu/bin/python`. The script runs each suite in a separate process so study-local modules cannot collide.

| Suite | Coverage |
|---|---|
| `jevbench/` | Model contracts, workload preparation, measurement, cross-request-only sharing, and paged attention |
| `short-decision-sharing/` | Choice/Boolean forwards, within-request and combined sharing, provenance, and failure cleanup |
| `real-decision-sharing/` | Real-decision executor forwards and history isolation |
| `scheduler/` | Readiness, policy choices, replay audits, forwards, benchmark preparation, reporting, and resume |

CPU transformer fixtures test correctness. CUDA-only tests may be skipped locally; follow the experiment README for full-checkpoint GPU validation.
