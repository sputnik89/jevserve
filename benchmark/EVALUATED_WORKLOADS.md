# Currently evaluated benchmark workloads

Status: October 30, 2026. The current **P0 versus paged P1** comparison has evaluated two frozen workloads: **128 real development requests** and **one long synthetic request**. The single synthetic case has been tested; the full synthetic shape grid has not been evaluated with paged P1.

## Request structure

A request contains states; each state has text and one or more questions; each question has instructions and answer candidates. The benchmark measures completed **requests per second**, not candidate paths per second. Ground-truth answers and dataset metadata are excluded from model input.

For a choice question, each candidate produces a transformer path containing the state, question, candidate, `Decision:` marker, and EOS token. Candidates share the state prefix in P1. A Boolean question produces **one encoded path** and two output probabilities, `false` and `true`.

## Real development workload: 128 requests

Each request contains **one state and one question**. There is no sharing across requests and no multiple-question sharing within these requests.

| Dataset | Requests | State | Question/instructions | Candidates |
|---|---:|---|---|---|
| ARC-Easy | 64 | Original science-question text | “Choose the correct answer to the science question.” | Original answer choices; all selected examples have four |
| BoolQ | 64 | Original passage | Original yes/no question | `false`: “The answer to the question is no.”; `true`: “The answer to the question is yes.” |

The dataset mapping is implemented in [gpu_workloads.py](jevbench/gpu_workloads.py), `convert_example`.

### Actual ARC-Easy example

Request ID: `arc-easy:validation:Mercury_7270060`.

- **State:** “Many ways of generating electricity use water. An electrical plant using which energy source changes the temperature of water it uses least?”
- **Question/instruction:** “Choose the correct answer to the science question.”
- **Candidates:** A: nuclear power; B: hydroelectric power; C: natural gas; D: coal.
- **Ground truth:** B, used only for scoring.
- **Encoded path lengths:** 52, 53, 52, and 51 tokens, respectively.

The science question is stored in the **state field**. Its four candidate paths therefore reuse that text as their shared state prefix.

### Actual BoolQ example

Request ID: `boolq:train:2424`.

- **State:** A passage describing the Auckland Harbour Bridge's toll history, including that tolling ended on March 30, 1984. This is a summary here; inference receives the full original passage.
- **Question:** “is there a toll on the auckland harbour bridge”
- **Candidates:** `false`: “The answer to the question is no.”; `true`: “The answer to the question is yes.”
- **Ground truth:** `false`, used only for scoring.
- **Encoded path length:** 309 tokens.

The Boolean adapter includes both criteria in the question segment and uses one candidate text, “The proposition is true.” Its decision head converts a single score into the two probabilities. Consequently, these BoolQ requests have **no candidate-branch reuse opportunity**.

### Lengths and sampling

“Short” is relative to the 2,048-token synthetic prefix. The following are **complete encoded path lengths**, including wrappers, question, candidate, and EOS—not state-only lengths. Medians are over encoded paths in each dataset's selected requests.

| Dataset | Minimum tokens | Median tokens | Maximum tokens | Encoded paths per request |
|---|---:|---:|---:|---:|
| ARC-Easy | 36 | 49 | 130 | 4 |
| BoolQ | 79 | 165 | 392 | 1 |

Sampling uses seed 0 and SHA256 ordering of source IDs, followed by a seeded mixed replay order. ARC-Easy uses 64 examples from its validation split. BoolQ uses 64 examples from the development half of its training split, partitioned by fixed SHA256 parity; its validation split is reserved for evaluation.

Pinned dataset revisions:

- `allenai/ai2_arc`, configuration `ARC-Easy`: `210d026faf9955653af8916fad021475a3f00453`.
- `google/boolq`, configuration `default`: `35b264d03638db9f4ce671b711558bf7ff0f80d5`.

Frozen request-file SHA256: `01bc6a2b3fb3dc8e191bd72ec9cb315afc30d18610dbf95ac99ec5e487398ffd`.

## Synthetic workload: one long request

This workload has **one state, four choice questions, and eight candidates per question**, producing 32 candidate paths.

- **State:** Seeded random words drawn from `river mountain forest village stone water field road bridge tree`. The actual text begins “field field river stone bridge road field stone road water tree village …”.
- **State length:** Exactly **2,048 tokens**, measured with the pinned tokenizer over `State:\n` + state text + trailing newline.
- **Questions:** `q0` through `q3`, with instructions “Select the best description for aspect 0.” through “… aspect 3.”
- **Candidates for every question:** `c0` through `c7`, with text “Description 0: river” through “Description 7: river”.
- **Complete path lengths:** All 32 paths contain **2,078 tokens**: 2,048 shared state tokens plus 30 suffix tokens.
- **Labels:** None. Request accuracy is **N/A**. Correctness is checked by comparing P1's distributions and decoded answers with P0's.

The generator is `prepare_token_grid` in [gpu_workloads.py](jevbench/gpu_workloads.py). This case exercises long-prefix reuse and fan-out; its generated content does not establish real-task accuracy. P1 shares the state only, even though candidates within each question also have common question text.

Frozen request-file SHA256: `644b5e4120c6e759954b5c620fbbe46213db18e24a0434d0f4ed41238a55fed7`.

## Evaluation settings and observed results

Both strategies use the same pinned NanoJev checkpoint, tokenizer, original decision heads, and FP32 computation with TF32 disabled on the course RTX 3090 (`gpu33`). Request batch size is **1** and `batch_questions` is **4**. P1 processes states serially and keeps each question's candidates together.

Each run uses one full-workload warm-up replay. The real workload then has **five measured replays**; the synthetic workload has **two**. Replays repeat the same frozen requests and do not increase the number of unique examples. Compilation occurs during warm-up for encountered shapes. Timed execution includes tokenization, packing, cache work, inference, decision heads, CPU response conversion, and request cleanup.

| Workload / executor | Request throughput (requests/s) | Peak allocated GPU memory (GiB) | Request accuracy (%) |
|---|---:|---:|---:|
| Real development / P0 | 31.289 | 2.256 | 36.71875 |
| Real development / paged P1 | 4.017 | 2.457 | 36.71875 |
| Long synthetic / P0 | 0.172 | 5.533 | N/A |
| Long synthetic / paged P1 | 2.001 | 4.083 | N/A |

Request accuracy requires every question in a labeled request to be correct. These real requests each have one question. Allocated memory includes the full retained KV pool, including free capacity.

Both workloads passed equivalence checks at absolute probability tolerance `1e-5`, with identical decoded answers across measured replays. Maximum probability differences were approximately `5.81e-7` for development and `6.41e-7` for synthetic. Equivalence is an implementation acceptance check, separate from labeled accuracy. All 46 tests also passed on the GPU host; unit and diagnostic fixtures are separate from the two benchmark workloads above.

## Evidence and evaluation limits

The following artifact paths are relative to `benchmark/`. Artifacts are ignored by git and may be absent in a fresh checkout.

- [Frozen real requests](artifacts/remote-20261029-p0-baseline/remote/results/artifacts/dev-64/workload/requests.jsonl) and [token-length audit](artifacts/remote-20261029-p0-baseline/remote/results/artifacts/dev-64/token-audit.json). The current run reused this exact frozen workload.
- [Frozen synthetic request](artifacts/remote-20261030-paged/remote/results-attempt4/artifacts/long-workload/requests.jsonl).
- [Current runs and verification files](artifacts/remote-20261030-paged/remote/results-attempt4/artifacts/): `dev-p0/`, `dev-p1/`, `long-p0/`, `long-p1/`, `dev-equivalence.json`, and `long-equivalence.json`.
- [Artifact validation report](artifacts/remote-20261030-paged/artifact-validation.json) and [GPU test log](artifacts/remote-20261030-paged/remote/results-attempt4/artifacts/tests.log). Successful Slurm job: **22851**, attempt 4.

Earlier runs include a three-request handwritten P0 smoke workload and the October 29 copied-cache P1 pilots. Copied P1 used 17.94 GiB on the same long synthetic shape; that historical result belongs to a different executor implementation. Its BF16 development run changed one decoded answer and failed acceptance. Current paged-P1 BF16 diagnostics passed, but a complete BF16 development comparison has not been accepted.

The following remain **unevaluated for paged P1**:

- The full supported synthetic grid: prefix lengths `{64, 512, 2048}` × question counts `{1, 4, 16}` × candidates per question `{2, 8, 32}`, with three samples per shape (81 requests).
- Held-out real evaluation splits and larger real-data samples.
- Fixed-memory-budget batching sweeps and broad shape/crossover characterization.

The current results are development pilots. They show behavior on these specific frozen inputs; they do not establish performance across the full grid or on held-out tasks. See [GPU_QUICKSTART.md](GPU_QUICKSTART.md#cached-prefix-p1) for execution commands.

## Historical v1 experiment: prompt order without caching

The earlier v1 prompt-order harness completed an 80-snapshot GPU pilot comparing state–question–candidate with question–state–candidate. That version used fixed weights and disabled all KV reuse. Its generated labeled workloads covered key-value lookup, inventory, workflow status, sensor thresholds, and document revisions. This historical pilot is separate from the current [four-condition harness](ORDERING_EXPERIMENT.md).

The pilot used eight initial records, four snapshots per episode, snapshot/history representations, and front/end placement: 20 condition-specific episodes across five domains. Complete paths were 123–246 tokens. State-first measured 21.807 requests/s and 40.0% accuracy; question-first measured 21.746 requests/s and 43.75% accuracy. Both peaked at 2.273 GiB allocated, using one warm-up and two measured replays. Historical artifacts remain under `artifacts/remote-20261030-ordering/`.

## Current v2 experiment: fixed questions, evolving states, prefix reuse

The current harness crosses two prompt orders with independent and cross-read cached execution. Each trajectory repeats the same question, with a write before every second subsequent read. Writes alternate between changing the answer and changing an unrelated entity. Every read supplies the full current state. Both cached conditions retain exact leading-token KV under the same 4096-token, single-entry policy; candidates and answers are recomputed every read.

The five domains now include key-value lookup, inventory fulfillment (`stock - reserved >= 6`), workflow readiness (tests passed and review approved), sensor thresholds, and document delivery-city revisions. Inventory, workflow, and sensors use Boolean decisions; the others use four choices. These are generated oracle-labeled workloads, not collected application traces.

Two FP32 pilots ran on an RTX 3090 on October 30, 2026 (Slurm job 22902), each with one warm-up and two measured replays:

- **Short:** 60 reads, five domains, eight records, six reads per trajectory, front/end edits, snapshots only; ten trajectories representing five underlying evolution clusters. Complete paths contain 123–236 tokens.
- **Long:** eight reads, key-value only, 128 records, front edits, detailed question instructions, one snapshot trajectory. Complete paths contain 1259–1260 tokens.

| Pilot | Order | Execution | Requests/s | Peak allocated GiB | Accuracy (%) |
|---|---|---|---:|---:|---:|
| Short | State-first | Independent | 26.2810 | 2.2624 | 53.3333 |
| Short | State-first | Prefix | 5.0096 | 2.4540 | 53.3333 |
| Short | Question-first | Independent | 26.4151 | 2.2624 | 53.3333 |
| Short | Question-first | Prefix | 5.0415 | 2.4536 | 53.3333 |
| Long | State-first | Independent | 2.0892 | 2.5141 | 75.0000 |
| Long | State-first | Prefix | 4.9181 | 2.9484 | 75.0000 |
| Long | Question-first | Independent | 2.0930 | 2.5141 | 75.0000 |
| Long | Question-first | Prefix | 4.8987 | 2.9462 | 75.0000 |

Both same-order cache equivalence gates passed at probability tolerance `1e-5`, including identical decoded answers. Accuracy did not improve in these pilots. The cached implementation was slower for short states and faster for long states; its retained SDPA cache and paged staging pool increased peak allocation. This is an end-to-end implementation comparison, including within-read candidate sharing; the speedup cannot be attributed solely to cross-read reuse. These few trajectories do not establish a preferred order. Larger state/query/update grids, histories, and query-switching performance studies remain unevaluated.

Artifacts: [GPU tests and runs](artifacts/remote-20261030-ordering-v2/remote/results/artifacts/), [source/result audit](artifacts/remote-20261030-ordering-v2/artifact-validation.json). The experiment guide documents commands, cache lifecycle, accuracy slices, and output interpretation.
