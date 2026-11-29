# Compatibility paths

Current code and assets have moved:

| Previous path | Canonical location |
|---|---|
| `benchmark/jevbench/` | `src/jevbench/` |
| `benchmark/tests/`, `benchmark/examples/` | `tests/jevbench/`, `tests/fixtures/` |
| `benchmark/scripts/`, `benchmark/configs/` | `scripts/`, `scripts/configs/` |
| `benchmark/requirements-gpu.*` | `requirements/requirements-gpu.*` |
| `benchmark/models/` | `models/` |
| `benchmark/.venv*`, `benchmark/.cache/` | Root-level environments and cache |

The links preserve old imports, commands, and absolute paths embedded in existing virtual environments. New work should use the canonical locations and the [experiment README](../experiments/README.md). Historical cross-request-only contracts still apply to the corresponding executors in `src/jevbench/`.
