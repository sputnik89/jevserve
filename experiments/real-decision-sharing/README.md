# Real-decision sharing

[Run commands](../README.md#real-long-sequence-sharing) · [Completed results](../../reports/real-decision-sharing/README.md) · [RQ1 to RQ4](../../docs/research-questions.md)

The pilot contains 100 tool-choice requests from 25 trajectories: 52 Nemotron-SFT-Agentic-v2 and 48 Open-SWE-Traces decisions. Development uses 16 decisions from four separate trajectories. Frozen inputs are in `data/jev-decisions/reconstructed-20261127/`.

Compare independent full batching, independent microbatching, within-request sharing, and combined within-/cross-request sharing at 4,096 and 8,192 retained slots. Both prompt orders are evaluated. The completed matrix has eight accepted conditions and two full-batch OOM outcomes.

`prepare.py` reconstructs and verifies the pilot and disjoint development sample. `run.py tune` selects microbatch size; `run.py matrix` runs fresh workers and audits outputs against independent references. `verify_saved.py` checks saved provenance. CPU forward tests live in `tests/real-decision-sharing/`.

Preserve candidate-private suffixes. Freeze history at request entry and publish it only after the full request succeeds. Reset history at trajectory/replay boundaries and clean up failures. Results belong in `runs/real-decision-sharing/`; readable reports belong in `reports/real-decision-sharing/`.
