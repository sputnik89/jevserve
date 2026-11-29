# Controlled intra-request state-length experiment

**Status: completed historical synthetic study.** The accepted GPU run and its limitations are indexed in [the report](../../reports/intra-request-state-length/README.md). This is separate from the new real-data sharing study.

## Question and scope

For a fixed request containing one state, one choice question, and four
candidates, how does state token length change the throughput and memory tradeoff
between full-path batching and intra-request state-prefix sharing?

The user explicitly requested this separate intra-request experiment. It does
not use or change the inter-request executors or their acceptance rules. Results
here must not be merged with the cross-request-only study.

The earlier short-real versus long-synthetic pilot changed state length,
question count, candidate count, suffix text, and task type together. It cannot
establish a state-length crossover. This experiment holds those other controls
fixed and compares both strategies on exactly the same frozen inputs at every
length.

## Fixed controls and independent variable

| Parameter | Setting |
|---|---|
| State token length, the swept variable | 64, 128, 256, 512, 1,024, 2,048, 4,096 |
| Request batch size | 1 |
| States per request | 1 |
| Questions per state | 1, choice type |
| Candidates per question | **4** |
| Candidate paths per request | **4** |
| Question batch size | 1 |
| Question, candidate IDs/text/order, and wrappers | Identical at every length and sample |
| Samples per length | 10, paired using the same seeded state word stream |
| Model/tokenizer/decision heads | Existing hash-pinned NanoJev release |
| Precision | FP32 storage and computation; TF32 disabled |
| Hardware | Same physical CUDA GPU, verified by UUID; target RTX 3090 |
| Warm-up | One complete replay of each length/strategy cell |
| Measurements | Five complete replays per cell |
| Inter-request KV reuse | None, including between repeated measured requests |
| Labels | None; accuracy is N/A |

`setup.json` is authoritative. The default is seven lengths, 70 unique request
objects, and 14 strategy/length cells. Both strategies get the same ten requests
in the same order within a cell. Strategy/length cells launch in seeded shuffled
order, each in a fresh process. These are fixed settings, not tuned winners.

State length includes the exact `State:\n` wrapper and trailing newline. Inputs
are calibrated with the pinned tokenizer; whitespace words are not treated as
tokens. For each sample, all lengths use a prefix of the same deterministic word
stream. Full candidate paths are encoded using the original adapter. Preparation
rejects any change in **suffix token IDs**, not merely suffix length, and rejects
paths exceeding the model context limit. Token lengths and padding are saved in
`token-audit.json`.

## What a request and a forward mean here

One request contains one state, one question, and all four candidates. The four
paths are separate sequences, not one concatenated token stream. Let `S` be the
state length and `T_i` the fixed question/candidate suffix length for path `i`.

**Full-path batching (`batch`):** one ordinary SDPA transformer forward with
input shape `[4, S + max(T_i)]`, followed by the original decision head. The
state is computed separately in each row.

**Intra-request state sharing (`prefix`):** one SDPA prefill with shape `[1, S]`,
then one compiled FlexAttention suffix forward with shape `[4, max(T_i)]`.
All four suffixes attend to the same immutable state KV pages and their own
private suffix KV. Suffix positions start at `S`. Gather each path's last-token
representation and apply the same original scalar and candidate-attention heads.
The question is recomputed per candidate; only the state is shared.

Prefix-page ownership and cached contents are cleared after **every request**,
including failures. The pool can retain allocated capacity for reuse, as the
CUDA allocator does; this capacity is included in peak allocated memory. Detailed
per-layer component-accounting hooks are disabled for both strategies. No saved
answer is used in place of inference.

The implementation is adapted from historical paged P1 at commit `843cf8f` and
reuses `benchmark/jevbench/paged_attention.py`. The standard `jevbench run` and
`jevbench verify` intentionally reject intra-request sharing; this folder uses
its own driver and checks without relaxing those gates.

## Prepare and run

Run from the repository root. Use the existing Linux CUDA environment from
`benchmark/scripts/setup_gpu.sh`; no additional packages are required.

```sh
# Tokenizer-only preparation can also use benchmark/.venv-model-test/bin/python.
benchmark/.venv-gpu/bin/python experiments/intra-request-state-length/run.py prepare \
  --checkpoint benchmark/models/nanojev \
  --out runs/intra-request-state-length/length-sweep-01

benchmark/.venv-gpu/bin/python experiments/intra-request-state-length/run.py run \
  --out runs/intra-request-state-length/length-sweep-01 \
  --device cuda:0

# Rebuild comparisons and exports from saved measurements, without a GPU.
benchmark/.venv-model-test/bin/python experiments/intra-request-state-length/run.py summarize \
  --out runs/intra-request-state-length/length-sweep-01
```

Preparation refuses to overwrite a directory. Running again resumes only trials
without receipts. Failed trials remain recorded; use a new output directory for
a retry. Source and frozen-input hashes are checked before running or analyzing;
after changing code/configuration, prepare a new directory. Prepare on the target
machine if its checkpoint path differs.

### Course cluster connection and Slurm

The saved route is `kwzheng26@gw.cse.cuhk.edu.hk` then `linux1`. On `linux1`,
set `SLURM_CONF=/opt1/slurm/gpu-slurm.conf`; the account is `gpu`, with partition
and QoS `csci5540`. The partition has RTX 3090 nodes `gpu33` and `gpu35` and a
three-hour limit. These settings were checked on November 9, 2026.

GPU nodes currently lack the login host's home mount. `slurm_launch.py` therefore
streams a source archive through `srun` stdin, runs from node-local scratch, and
returns the compressed results through stdout to the login host. This also makes
the job independent of the lifetime of the local SSH session when launched with
`nohup` on `linux1`.

Create a new staging directory on `linux1`, upload `source.tar.gz`, and extract
that archive into a `source/` subdirectory. It must contain this experiment's
source files, `benchmark/jevbench/`, and `benchmark/requirements-gpu.{txt,in}`,
excluding environments, model weights, caches, and previous result directories.
Then launch on `linux1`:

```sh
nohup python3 source/experiments/intra-request-state-length/slurm_launch.py \
  --stage "$PWD" --node gpu33 > launcher.log 2>&1 < /dev/null &
```

`run_gpu.sh` creates a node-local Python 3.12 environment using the hash-locked
requirements and a version-pinned uv 0.12.13 bootstrap outside that environment.
It downloads wheels in parallel, downloads/verifies the pinned model, checks CUDA, runs semantic
tests, and prepares/runs the sweep. A compatible existing node-local runtime is
reused. `launch-receipt.json` and `job.log` remain on the login host; the final
`results.tar.gz` contains setup receipts, tests, and all sweep outputs, including
partial results when an experiment command fails.

If GPU-node internet downloads are slow, upload the small source bundle as
`core.tar.gz`, extract it into `source/`, then run `stage_assets.py --stage "$PWD"`
on `linux1` before launching. It stages the locked Linux/Python 3.12 wheels and
hash-pinned model across `/var/tmp` and a quota-bounded portion of the home
directory, then streams the archive without making a second full copy.
The GPU installer then uses `--no-index`; model files are
checked against the same release hashes. The staging helper performs file
downloads and archiving only, never model computation on the login host.
For a code-only retry on the same node, `slurm_launch.py --reuse-work /tmp/jevserve-intra-JOB-SUFFIX`
can reuse a prior experiment's offline wheels/model. The new source and result
directory remain separate, and the model bundle is hash-verified again.

## Outputs, acceptance, and interpretation

- `plan.json`, `config.json`: launch order, fixed controls, source/input hashes.
- `workloads/s*/`: frozen requests and manifests, separately for each length.
- `token-audit.json`: actual state/path/suffix token counts and suffix token IDs.
- `runs/s*-batch/`, `runs/s*-prefix/`: model/hardware/package provenance, raw
  measured replays, memory readings, responses, summaries, and failure records.
- `*.log`, `*.receipt.json`: worker output and exit status, including OOM failures.
- `results.json`, `results.csv`, `results.md`: one row per state length, with
  both throughputs, peak memory, replay-mean request latency, and accepted speedup.

Timing covers tokenization, packing, KV allocation/staging, attention, decision
heads, CPU response conversion, and per-request cleanup. Model loading, warm-up,
scoring/validation, and artifact writes are outside timing. Throughput is median
whole-replay requests/s. Latency is the median of **whole-replay mean request
latencies**, not a per-request p50 or p99. Memory is maximum allocator peak across
measured replays; reserved and sampled process memory remain separate.

Every measured replay of **both** strategies must match the first baseline
replay's full candidate probabilities within `1e-5` and have identical decoded
answers. Same model/tokenizer/precision/workload and physical GPU are required.
Prefix receipts must show one current-request state prefill and four suffix rows,
with zero cross-request reuse. Raw replay hashes are checked before analysis.
Failed or unaccepted cells receive no accepted speedup. Synthetic responses are
an equivalence check, not labeled task accuracy.

This is an implementation comparison: the baseline uses SDPA and sharing uses
SDPA plus compiled paged FlexAttention. It identifies the length effect for these
two fixed implementations; it does not isolate kernel effects from KV reuse.
Report measured lengths individually. Do not infer a universal crossover,
candidate-count effect, or a real-task accuracy conclusion from this sweep.

## Local semantic checks

```sh
benchmark/.venv-model-test/bin/python -m unittest discover \
  -s experiments/intra-request-state-length -p 'test_*.py' -v
```

These checks use the pinned tokenizer and a small randomly initialized CPU model
with active candidate-attention weights. They verify suffix controls, original-head
equivalence, actual forward shapes, request isolation, page boundaries, and failure
cleanup. They do not replace full-checkpoint CUDA equivalence or performance runs.
The cluster launcher also runs `gpu_validate.py` before the sweep: it checks the
real `model_input()` interface and full-checkpoint CUDA forward shapes/output
equivalence at 64 and 129 state tokens, including repeated cold requests.

## Archived run compatibility

Frozen attempts now live under `runs/intra-request-state-length/attempts/`, and the accepted checkpoint bundle is under `runs/intra-request-state-length/checkpoints/20261109-gpu26063/`. Their manifests and archived sources are unchanged. Source-hash gates intentionally reject resuming or reanalyzing these frozen runs with edited current sources. Reproduce them with their archived source in an isolated checkout; prepare a new directory for new runs. See the [migration manifest](../../docs/history/workspace-migration.json) for original paths.
