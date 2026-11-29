# Proposed experiment retirement: code archive

Created on 2026-11-29 before any further retirement action. This is an archive-only checkpoint: both original experiment directories remain in place.

| Archived directory | Scope |
|---|---|
| `experiments/cross-request-only/` | Original cross-request-only experiment drivers, configurations, and documentation |
| `experiments/intra-request-state-length/` | Controlled synthetic state-length experiment drivers, tests, configurations, and documentation |

[source.tar.gz](source.tar.gz) preserves repository-relative paths and file permissions, including hidden files. [manifest.json](manifest.json) lists every file, its size, mode, and SHA-256. [verification.json](verification.json) records successful extraction and comparison. [SHA256SUMS](SHA256SUMS) covers the archive and both JSON receipts.

Verification found no content or file-mode changes in `experiments/`, `src/`, `data/`, or existing `runs/` files. The current short-sequence and real long-sequence experiments, Jev scheduler, frozen datasets, and run evidence are untouched.

This is a source archive, not a self-contained runtime or a replacement for the original experiment run bundles. Shared code remains under `benchmark/`; dependencies, model assets, and frozen evidence remain at their existing locations. For inspection or recovery, extract into a separate empty directory first and use the manifest to verify the files before restoring any working paths.
