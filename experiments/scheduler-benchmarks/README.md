# Scheduler benchmarks

[Run commands](../README.md#scheduler-benchmarks) · [Completed results](../../reports/adaptive-scheduling/20261129-benchmark-performance-01/chunk-13/README.md) · [Protocol](../../docs/adaptive-scheduling-benchmark-plan.md)

`benchmark.py` prepares workloads, runs fresh reference/policy workers, resumes unattempted conditions, and audits saved results. `configs/benchmark.json` fixes the workloads' arrival model, policies, memory budgets, timing priors, and paired seeds.

The two comparisons are policy choice and cache pressure. They share moderate-budget results, giving 28 unique conditions and 140 measured replays. The scheduler itself lives in `src/jevserve/`; every policy uses its fixed combined-sharing backend.
