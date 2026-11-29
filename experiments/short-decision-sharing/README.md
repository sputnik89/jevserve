# Short-sequence sharing experiments

[Run commands](../README.md#short-sequence-sharing) · [Completed results](../../reports/short-decision-sharing/README.md)

This study fills the short-workload comparisons in [RQ1–RQ4](../../docs/research-questions.md).
RQ1 permits only within-request sharing. RQ2 compares that same execution with
additional sharing across completed requests. RQ3 compares 4,096 and 8,192 retained
slots. RQ4 compares state-first and question-first prompts.

Inputs are exact hash-verified copies of the original `public-dev`, `public-eval`,
`evolving-short`, and `candidate-edits` workloads. Public evaluation has 64 ARC-Easy
and 64 BoolQ requests; controlled evolving states have 60 requests and candidate
revisions have 12. Public streams retain their original order without merging
unrelated examples into shared states. The controlled streams retain their original
episode boundaries. The 64-token multi-question grid is excluded from this
one-state, one-question comparison. No synthetic long workloads are run.

The shared executor lives in `src/jevserve/execution.py`,
preserving the original boolean head as well as the choice head. A boolean request
has one encoded path and two probabilities; it has no candidate-prefix duplication
to eliminate within that request. Its candidate suffix remains private, and
historical reuse is restricted to the state/question prefix. Report boolean and
choice sources separately, rather than attributing aggregate gains to both.

Tune independent candidate microbatch sizes 1/2/4/8 on the frozen public development
split, then freeze the selected size for all evaluation conditions. All workers
use FP32, TF32 disabled, one whole request at a time, fresh processes, one warm-up,
and five measured replays. Independent serial references and the full-checkpoint
CUDA preflight precede evaluation. Saved audits check exact encoded prefixes,
historical sources, retention, token accounting, input/source/model/GPU identity,
all candidate probabilities, decoded choices, and recomputed metrics. Acceptance
requires zero decoded disagreements and maximum probability error ≤ 1e-5.

New outputs go under `runs/short-decision-sharing/`; reports go under
`reports/short-decision-sharing/`. Existing studies and frozen inputs are unchanged.
