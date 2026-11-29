# Experiment scopes and evidence

The active implementation is `src/jevserve/`: schedule ready
complete requests over a fixed combined-sharing backend. There is no execution
planner or strategy router. Preserve per-trajectory dependency order and isolate
each trajectory's historical KV when requests interleave. Follow its local rules.

The completed study `experiments/real-decision-sharing/` compares independent
candidate batching, independent microbatching, within-request prefix sharing,
and combined within- and cross-request sharing on real decision trajectories.
The user explicitly authorized this scope after the cross-request-only study.

Each study must declare its sharing scope. Keep candidate-private suffixes
isolated. In combined sharing, freeze historical lookup at request entry and
publish historical KV only after the whole request succeeds. Test actual
forward computation and saved provenance; reset history at trajectory/replay
boundaries and clean up failures.

Preserve the cross-request-only contracts under `src/jevbench/` (with compatibility paths in `benchmark/`) and
`experiments/cross-request-only/`. The synthetic intra-request study has its own
local rules. Never use one scope's historical results as evidence for another.

Frozen data and run evidence are immutable. Record hashes and explicit missing
artifacts. Do not rewrite old manifests to make historical runs pass new gates.
New outputs belong in `runs/<study>/`; readable reports belong in `reports/`.
