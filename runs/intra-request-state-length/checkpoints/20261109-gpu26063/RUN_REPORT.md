# GPU run: controlled intra-request state-length sweep

Completed on `gpu33`, one NVIDIA GeForce RTX 3090, Slurm job `26063`. The gateway → linux1 → Slurm connection worked.

One request at a time; one state, one question, four candidate paths. Each question+candidate suffix is exactly 30 tokens; only state length varies. FP32, TF32 disabled. Ten matched samples per length, one warmup replay and five measured replays per strategy. Throughput is the median whole-replay requests/s.

Batching executes four complete paths as rows of one forward pass. State sharing prefills the state once, then batches four suffix rows using that request’s state KV. There is no cross-request KV reuse.

| State tokens | Batch req/s | State-sharing req/s | Sharing / batching |
|---:|---:|---:|---:|
| 64 | 31.311 | 20.875 | 0.667× |
| 128 | 21.497 | 20.028 | 0.932× |
| 256 | 11.736 | 19.534 | 1.664× |
| 512 | 6.254 | 14.468 | 2.313× |
| 1024 | 3.075 | 8.183 | 2.661× |
| 2048 | 1.390 | 4.198 | 3.020× |
| 4096 | 0.534 | 1.844 | 3.455× |

All 14 trials completed. All seven paired comparisons passed: decoded choices were identical and the maximum absolute probability difference across measured replays was 1.4007091522216797e-6 (tolerance 1e-5). Six semantic tests and the full-checkpoint CUDA forward-shape/output preflight passed. Downloaded source and result archive hashes matched the launch receipt; local reanalysis passed.

Sharing was slower at the measured 64/128-token states and faster at 256 tokens and above. This bounds the observed crossover between 128 and 256 tokens for these implementations and controls; it does not establish a universal threshold.

These synthetic inputs are unlabeled, so task accuracy is not measured. Baseline attention uses SDPA; shared suffix attention uses compiled paged FlexAttention. The result compares the two implementations, including their kernel differences. One GPU and ten samples per length limit generalization. No confidence intervals were computed.

The sharing implementation used more peak allocated GPU memory at every tested length: at 4096 tokens, 4.296 GiB versus 3.054 GiB for batching. This run does not demonstrate memory savings.

Raw measurements, provenance, frozen workloads, memory counters and response distributions: `results/sweep/`. Machine-readable comparison: `results/sweep/results.csv`. Connection and launch provenance: `run-record.json` and `collection/launch-receipt.json`.

Attempt 04 failed prefix input validation and contributes no accepted performance comparison. The corrected attempt 05 is the complete accepted run reported here.
