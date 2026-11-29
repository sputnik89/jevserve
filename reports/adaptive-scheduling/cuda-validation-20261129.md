# CUDA scheduler correctness validation

Passed on NVIDIA RTX 3090 (`gpu33`, Slurm job `33116`, exit 0), using the pinned
full NanoJev checkpoint in FP32 with TF32 disabled. Independent local auditing
accepted all collected replay records and verified source/result hashes.

| Check | Result |
|---|---|
| Scheduler/audit and tiny CPU forward suite on the GPU node | 30 tests passed |
| Full-checkpoint CUDA fixture matrix | 26 replays passed: both prompt orders; FIFO, cache-first, SJF, adaptive; disabled history, one-history capacity, ample retention; additional adaptive partial-retention checks |
| Real-data CUDA smoke checks | 3 replays passed: FIFO with retention, adaptive with retention, adaptive without history |
| Completed requests across accepted CUDA replays | 294 |
| Decoded disagreements against independent execution | 0 |
| Maximum absolute probability error | 1.9073486328125 × 10⁻⁶ (limit: 10⁻⁵) |
| Injected Boolean validation failure | History cleared; dependent successor cancelled; independent trajectories continued |
| Allocator budget | All accepted replays within 20 GiB; maximum allocated 10.948 GiB, reserved 19.996 GiB |

The nine-request fixture mixes choice, Boolean, and changing question types across
three trajectories. It exercises exact historical provenance, same-trajectory
isolation, LRU eviction, partial retention, replay reset, and Boolean one-path
accounting. Fixture references use independent complete paths through the original
model and decision heads.

The real-data sample contains all 16 previously frozen development decisions
(12 Nemotron, 4 Open-SWE), plus the first two ARC and two BoolQ questions from the
original public-development workload. The four public questions are independent
one-step sessions; the real trajectories retain their original dependencies.
Payloads and labels are unchanged. Long-request references use independent
full-path microbatching with batch size 1 to avoid the known full-batch OOM.

These are correctness checks in a shared process, without benchmark warm-up or
repeated performance measurements. Allocator high-water figures include memory
retained across validation cases; they are not calibrated workspace requirements.
Timing-model calibration and scheduler performance evaluation remain pending.

Evidence: [local verification](../../runs/adaptive-scheduling/20261129-cuda-validation-01/verification.json),
[CUDA results](../../runs/adaptive-scheduling/20261129-cuda-validation-01/results/cuda/validation.json),
[workload provenance](../../runs/adaptive-scheduling/20261129-cuda-validation-01/workload/manifest.json),
[source manifest](../../runs/adaptive-scheduling/20261129-cuda-validation-01/source-manifest.json),
[job receipt](../../runs/adaptive-scheduling/20261129-cuda-validation-01/launch-receipt.json).

Reproduce the offline audit with:

```sh
benchmark/.venv-model-test/bin/python runs/adaptive-scheduling/20261129-cuda-validation-01/audit_collected.py
```
