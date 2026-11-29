Accepted GPU result checkpoint, 2026-11-09

This directory preserves the accepted controlled intra-request state-length experiment.
Job 26063, gpu33, RTX 3090. All 14 trials completed and all seven pairs passed.
It is separate from the cross-request-only benchmark.

RUN_REPORT.md explains controls, findings, validation and limitations.
results.csv/json/md contain the accepted summary.
results.tar.gz contains all frozen inputs, raw replays, traces, receipts and GPU diagnostics.
source.tar.gz is the exact source bundle used for the run. SHA256SUMS protects the files.

To reproduce analysis, extract source.tar.gz into a fresh directory, extract results.tar.gz there,
and run the frozen experiments/intra-request-state-length/run.py summarize --out results/sweep
with the project Python environment. Keep the original source files unchanged for hash validation.
