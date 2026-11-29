# JevServe

JevServe executes structured decision requests with shared prefixes and schedules ready requests across independent trajectories. The scheduler uses a fixed backend with within-request sharing and historical reuse from the same trajectory.

- [Run the experiments](experiments/README.md): setup, inputs, commands, and acceptance checks.
- [Research questions](docs/research-questions.md): short- and real long-sequence sharing comparisons.
- [Scheduler design](docs/adaptive-scheduling-design.md): request selection, reuse, and timing estimates.
- [Results](reports/README.md): completed studies and their frozen evidence.

| Directory | Contents |
|---|---|
| `src/jevserve/` | Shared choice/Boolean executor, scheduler, replay driver, and auditor |
| `src/jevbench/` | Model adapters, workload utilities, measurement, and historical cross-request-only executors |
| `experiments/` | Sharing studies and scheduler benchmark drivers/configurations; older studies retain their separate contracts |
| `tests/` | Shared-runtime, sharing, and scheduler correctness suites |
| `scripts/` | GPU setup, smoke runs, and local test runner |
| `requirements/` | Pinned GPU dependencies and hash lock |
| `data/`, `models/` | Local frozen workloads and model assets; git-ignored |
| `runs/`, `reports/` | Raw run evidence and readable results |
| `docs/` | Research questions, design, and reproduction guides |
| `archive/` | Superseded artifacts and verified migration checkpoints |

`benchmark/` now contains compatibility links for historical commands and installed environments. Current code uses `src/`; new commands run from the repository root. See the [layout migration record](docs/history/workspace-layout-20261129.md).

With the model-test environment available, run the CPU suites with:

```sh
PYTHON_BIN="$PWD/.venv-model-test/bin/python" bash scripts/test_local.sh
```

The GPU setup in the experiment README creates `.venv-gpu/`. Use its Python for the same test command on a GPU host. Frozen runs retain their original source archives and hashes; reproduce historical implementations from those archives.
