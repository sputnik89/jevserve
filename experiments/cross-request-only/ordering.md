# Prompt order with cross-request-only prefix sharing

All prefix sharing is exclusively across different completed requests. No path,
question, candidate, or state may consume KV newly computed by its own request.
This is cache-semantics version 3; previous mixed-scope experiments are historical
and ineligible for the current study.

## Conditions

| Condition | Prompt order | Execution |
|---|---|---|
| A | State → question → candidate | Independent full paths |
| B | State → question → candidate | Blind token-prefix reuse from the previous completed request |
| C | Question → state → candidate | Independent full paths |
| D | Question → state → candidate | Blind token-prefix reuse from the previous completed request |

The existing ordering matrix studies order at each execution policy. To compare
**state-only versus blind** sharing, hold state-first order fixed and use the
three executor commands in [README section 6](README.md#6-cross-request-executors).
Do not interpret B versus D as that comparison.

## Workloads

`evolving` generates chronological labeled requests in key-value, inventory,
workflow, sensor, and document domains. Every request contains a complete current
state, a question, and all candidates. Deterministic writes evolve the world;
labels come from that world rather than model predictions. Snapshot/history,
edit regions, read/write intervals, detailed instructions, and optional query
switching remain supported. Candidate paths are never relabeled as requests.

The standalone generator CLI has no candidate-edit sweep flag. The frozen study
driver includes a 12-request candidate-text revision stream, with its measurements
in [EVALUATED_WORKLOADS.md](../../reports/cross-request-only/evaluated-workloads.md). Executor tests also cover
candidate-edit invalidation and cross-request reuse inside candidate tokens.

## Cache lifecycle

At request entry, freeze the cache from the previous **completed** request.
Independently find each path's longest exact leading-token match. No semantic
state/question/candidate boundary is used by the blind matcher. Private SDPA
working caches clone only historical KV; all remaining tokens are computed
separately per path. Even identical current-request prefixes are recomputed.
The final token is always executed and original decision heads rerun.

Retain new entries only after the entire response succeeds. Failures clear cache
state. Admission follows input path order; replace the prior request's entries
at commit. `--cache-tokens` caps **total retained physical token slots**, including
duplicate prefixes, not tokens per path or peak GPU memory. Default: 4096.
Historical and pending caches can coexist during a request. There is no shared
current-request context prefill, paged staging pool, or saved-output cache.

Clear history at every trajectory/replay boundary and after warm-up. The first
request of each trajectory must compute all paths fully. Serial replay uses
request batch size 1; all paths of that request remain one request.

## Run

From `benchmark/` with the pinned GPU runtime and checkpoint:

```sh
.venv-gpu/bin/python -m jevbench evolving \
  --records 8 --steps 6 --episodes 1 --edit-regions front,end \
  --out ../runs/cross-request-only/evolving-cross-only
.venv-gpu/bin/python -m jevbench ordering-experiment \
  --workload ../runs/cross-request-only/evolving-cross-only \
  --executor-config ../experiments/cross-request-only/configs/nanojev-ordering.json \
  --cache-tokens 4096 --warmup 1 --repeats 5 \
  --out ../runs/cross-request-only/ordering-cross-only
```

Both orders retain original segmented tokenization, candidate order and heads.
Complete path token counts match; overlength inputs fail without truncation.
Conditions run in fresh processes in seeded shuffled launch order; read order is
preserved. `--by-family` launches a separate matrix per family. The CPU
`--device cpu --demo` mode checks orchestration only and performs no real reuse.

## Reports and acceptance

Headline artifacts retain requests/s, GPU memory, and request accuracy. The
prefix study compares throughput and accuracy; memory is a feasibility diagnostic.
Timing includes tokenization, matching, KV clones/updates, private forwards,
heads, and response conversion. Loading, warm-up, writes, scoring, provenance
validation and artifact writes are outside measured replay.

`experiment.json` identifies version 3, policy, condition launch order, exits,
and acceptance. Each condition saves run/replay/summary artifacts. `comparison.json`
reports accuracy slices, stale-answer diagnostics and trajectory-cluster paired
intervals. Same-order acceptance compares B against A and D against C: complete
probability distributions within the declared tolerance **and identical decoded
answers** are mandatory. Never require equivalence across prompt orders.

Every real cached run must also pass provenance checks for each measured replay:
source request ID/sequence is strictly historical in the same trajectory; cold
requests have zero reused tokens; every path is present; computed plus reused
tokens equals full path length; total retained slots respect the budget. Old
runs lacking version-3 scope and provenance are rejected. Forward-level tests
independently verify actual computation, so diagnostics alone are insufficient.

Reanalysis uses `compare-experiment` as before, but historical cached runs are
ineligible. New reports never reinterpret their mixed-scope timings as
cross-request-only results. Current CUDA acceptance and experiment status are
recorded in [EVALUATED_WORKLOADS.md](../../reports/cross-request-only/evaluated-workloads.md). To rerun the opt-in suite:

```sh
JEVBENCH_CUDA_TEST=1 .venv-gpu/bin/python -m unittest discover -s tests -v
```
