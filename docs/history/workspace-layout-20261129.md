# Workspace layout migration: 2026-11-29

Shared runtime code now lives in `src/jevbench/` and `src/jevserve/`. The scheduler imports `jevserve.execution` directly. The short-sharing driver re-exports the same executor through a small study entry point; its execution logic is unchanged. Scheduler benchmark commands and configuration live in `experiments/scheduler-benchmarks/`.

Tests moved to `tests/`, setup helpers to `scripts/`, dependency locks to `requirements/`, and model assets to `models/`. Environments and caches moved to the repository root. `benchmark/` retains compatibility links because existing environments and historical commands refer to its paths. The old scheduler benchmark command also forwards to the new entry point.

The four short workloads were copied byte-for-byte into `data/short-decision-sharing/`; their historical copies remain in the original run bundle. The reconstructed real pilot and development inputs stay at their existing paths. Both current sharing studies and all completed final results remain available. Historical study drivers retain their separate contracts and locations.

[The migration checkpoint](../../archive/workspace-reorganization/20261129-layout-01/) contains:

- `working-source-before.tar.gz`: the working source and documentation before the move.
- `moves.json`: canonical moves and compatibility links.
- `protected-files-before.json`: hashes of pre-existing run, data, report, and archive files, excluding mutable documentation indexes.
- `verification.json`: preservation and validation results.
- `local-tests.log`: the local regression run.

Validation ran 126 tests: 120 passed and six CUDA-only tests were skipped. A new scheduler source bundle loaded its benchmark, runner, and auditor entry points in isolation. Re-auditing the completed scheduler run accepted all 28 conditions and reproduced its saved metrics; only the auditor's source identities changed. No GPU performance jobs were launched.

New runs record the new source paths and hashes. Historical manifests and archives retain their original contents. Use their frozen source when reproducing an old implementation exactly.
