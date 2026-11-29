#!/usr/bin/env python3
"""Run the fixed eight-condition Jev Decisions pilot in a single GPU allocation."""
import argparse
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import sys

BENCHMARK = Path(__file__).resolve().parents[3] / "benchmark"
sys.path.insert(0, str(BENCHMARK))
from jevbench.cli import verify
from jevbench.contract import digest, model_input, read_json, write_json
from jevbench.decisions import REVISION, SHA256
from jevbench.evolving_workloads import validate_episodes
from jevbench.gpu_workloads import tokenizer_tools
from jevbench.nanojev import pack_requests
from jevbench.ordering import ORDERS, prepare_ordered_examples
from jevbench.ordering_experiment import paired_interval
from jevbench.sharing import common_prefix, validate_sharing_trace
from jevbench.workloads import load_workload


def audit(rows, manifest, checkpoint):
    tokenizer, upstream, tokenizer_hash = tokenizer_tools(checkpoint)
    limit = read_json(checkpoint / "config.json")["max_length"]
    source = manifest["provenance"]
    if (source["revision"], source["shard_sha256"], source["tokenizer_sha256"], source["max_length"]) != (
            REVISION, SHA256, tokenizer_hash, limit):
        raise ValueError("Workload and checkpoint provenance mismatch")
    validate_episodes(rows)
    windows = [r["id"] for r in rows]
    if (len(rows) != 100 or windows != sum(source["windows"], []) or
            any(r["metadata"]["episode_steps"] != 4 for r in rows)):
        raise ValueError("Expected frozen 25-by-4 pilot")
    records = {}
    for order in ORDERS:
        previous = []
        previous_state_length = 0
        for row in rows:
            payload, _ = pack_requests([model_input(row)])
            example, = prepare_ordered_examples(payload, tokenizer, limit, upstream, order)
            paths = example["leaf_tokens"]
            state = payload["states"][0]["state"]
            state_length = len(tokenizer.encode(f"State:\n{state}\n", add_special_tokens=False))
            lengths = [len(p) for p in paths]
            info = records.setdefault(row["id"], {"lengths": lengths})
            if lengths != row["metadata"]["path_lengths"]:
                raise ValueError("Selection lengths differ from the checkpoint predictor")
            if lengths != info["lengths"]:
                raise ValueError("Permuting segments changed path length")
            if row["metadata"]["step"] == 0:
                previous = []
            matches = [max((common_prefix(p, old) for old in previous), default=0) for p in paths]
            info[order] = {"blind": [min(n, len(p)-1) for n, p in zip(matches, paths)]}
            if order == "state-first":
                state_cap = min(state_length, previous_state_length)
                info[order]["state-only"] = [min(n, state_cap, len(p) - 1) for n, p in zip(matches, paths)]
            previous, previous_state_length = paths, state_length
    return {"workload_sha256": manifest["requests_sha256"], "max_length": limit,
            "tokenizer_sha256": tokenizer_hash, "requests": records}


def followup_tokens(directory, rows, summary, token_audit, order, policy, gpu):
    for i in range(summary["replay_count"]):
        replay = read_json(directory / f"replay-{i:03d}.json")
        validate_sharing_trace(rows, replay, summary["executor"])
        if replay["memory"]["process_sampling"]["device_uuid"] != gpu:
            raise ValueError("Worker ran on a different GPU")
    reads = replay["execution_diagnostics"]["reads"]
    totals = dict(potential=0, reused=0, computed=0)
    for row, read in zip(rows, reads):
        if row["metadata"]["step"]:
            potential = token_audit["requests"][row["id"]][order][policy]
            if any(p["reused_tokens"] > potential[p["path_index"]] for p in read["paths"]):
                raise ValueError("Path reused more than its historical prefix match")
            totals["potential"] += sum(potential)
            totals["reused"] += read["reused_tokens"]
            totals["computed"] += read["computed_tokens"]
    return totals


def run_condition(out, name, order, policy, budget, checkpoint, workload, rows, token_audit, gpu):
    config = {"precision": "fp32", "seed": 0, "batch_questions": 1, "memory_components": False,
              "checkpoint_dir": str(checkpoint), "prompt_order": order}
    if budget:
        config["cache_tokens"] = budget
    if policy == "state-only":
        factory = "jevbench.cached_prefix:p1"
    else:
        factory = "jevbench.ordering:ordered"
        config["execution_strategy"] = "independent" if policy == "independent" else "prefix"
    config_path = out / (name + ".config.json")
    write_json(config_path, config)
    cmd = [sys.executable, "-m", "jevbench", "run", "--workload", str(workload.resolve()), "--out",
           str(out / name), "--executor-config", str(config_path), "--executor", factory,
           "--episode-stream", "--batch-size", "1", "--repeats", "5", "--warmup", "1"]
    print(f"Starting {name}", flush=True)
    with (out / (name + ".log")).open("w") as log:
        result = subprocess.run(cmd, cwd=BENCHMARK, stdout=log, stderr=subprocess.STDOUT)
    entry = {"order": order, "policy": policy, "budget": budget, "exit_code": result.returncode,
             "status": "completed" if result.returncode == 0 else "failed", "command": cmd,
             "slurm_job_id": os.getenv("SLURM_JOB_ID"), "gpu_uuid": gpu}
    if result.returncode == 0:
        summary = read_json(out / name / "summary.json")
        entry["metrics"] = summary["metrics"]
        if not summary["validation"]["repeat_decisions_stable"] or summary["replay_count"] != 5:
            entry["status"] = "unstable_or_incomplete"
        if budget:
            entry["followup_tokens_per_replay"] = followup_tokens(out / name, rows, summary, token_audit, order, policy, gpu)
        elif read_json(out / name / "replay-000.json")["memory"]["process_sampling"]["device_uuid"] != gpu:
            raise ValueError("Independent worker ran on a different GPU")
    else:
        failure = out / name / "failure.json"
        error = read_json(failure)["error"] if failure.exists() else (out / (name + ".log")).read_text()[-2000:]
        entry["error"] = error
        if "out of memory" in error.lower() or "outofmemory" in error.lower():
            entry["status"] = "oom"
    return entry


def finish(out, rows, manifest, token_audit, report):
    runs = report["runs"]
    for name, entry in runs.items():
        if entry["status"] != "completed":
            continue
        if entry["budget"]:
            reference = f"{entry['order']}-independent"
            if runs[reference]["status"] != "completed":
                entry["status"] = "reference_unavailable"
                continue
            comparison = out / (name + "-equivalence.json")
            pending = out / (name + f"-verify-{time.time_ns()}.json")
            passed = verify(out / name, out / reference, pending, 1e-5)["passed"]
            pending.replace(comparison)
            if not passed:
                entry["status"] = "equivalence_failed"
    independent = {o: read_json(out / (o + "-independent") / "replay-000.json")["records"] for o in ORDERS
                   if runs[o + "-independent"]["status"] == "completed"}
    if len(independent) == 2:
        report["ordering_accuracy"] = paired_interval(rows, independent, *ORDERS)
    longest = sorted(max(r["lengths"]) for r in token_audit["requests"].values())
    report["request_longest_tokens"] = {"min": longest[0], "median": statistics.median(longest), "max": longest[-1]}
    write_json(out / "results.json", report)
    lines = ["# Long Jev Decisions pilot", "", f"Source counts: {manifest['families']}.",
             f"Request maximum path lengths (min / median / max): {longest[0]} / {statistics.median(longest)} / {longest[-1]}.",
             "", "| Condition | Acceptance | Requests/s | Peak GiB | Accuracy | Potential / reused / computed follow-up tokens |",
             "|---|---|---:|---:|---:|---:|"]
    for name, entry in runs.items():
        m = entry.get("metrics", {})
        values = [f"{m[k]:.4f}" if k in m else "—" for k in
                  ("request_throughput_rps", "peak_allocated_gpu_gib", "request_accuracy")]
        tokens = entry.get("followup_tokens_per_replay", {})
        lines.append("| " + " | ".join([name, entry["status"], *values, " / ".join(map(str, tokens.values())) or "—"]) + " |")
    if "ordering_accuracy" in report:
        delta = report["ordering_accuracy"]
        lines += ["", f"Question-first minus state-first accuracy: {delta['accuracy_delta_percentage_points']:.2f} percentage points "
                  f"(trajectory-cluster 95% interval {delta['bootstrap_95_percent']})."]
    (out / "scorecard.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/nanojev"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue interrupted allocation on the same physical GPU")
    args = parser.parse_args()
    out, checkpoint = args.out.resolve(), args.checkpoint.resolve()
    rows, manifest = load_workload(args.workload)
    token_audit = audit(rows, manifest, checkpoint)
    trials = [(o, "independent", None) for o in ORDERS]
    trials += [(o, p, b) for o in ORDERS for p in (["state-only", "blind"] if o == "state-first" else ["blind"])
               for b in (4096, 8192)]
    random.Random(0).shuffle(trials)
    import torch
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    report = {"driver_sha256": digest(__file__), "gpu_uuid": gpu, "slurm_job_id": os.getenv("SLURM_JOB_ID"), "workload_sha256": manifest["requests_sha256"],
              "launch_order": trials, "runs": {}}
    receipt = out / "results.json"
    if args.resume:
        previous = read_json(receipt)
        if (previous["workload_sha256"] != report["workload_sha256"] or previous["gpu_uuid"] != gpu
                or previous["driver_sha256"] != report["driver_sha256"]
                or previous["launch_order"] != [list(trial) for trial in trials]):
            raise ValueError("Cannot resume on a different workload, GPU or matrix")
        report = previous
    else:
        out.mkdir(parents=True, exist_ok=False)
    write_json(out / "token-audit.json", token_audit)
    write_json(receipt, report)
    runs = report["runs"]
    for order, policy, budget in trials:
        name = f"{order}-{policy}" + (f"-{budget}" if budget else "")
        if name in runs:
            continue
        if (out / name).exists():
            (out / name).rename(out / f"{name}-interrupted-{time.time_ns()}")
        runs[name] = run_condition(out, name, order, policy, budget, checkpoint, args.workload, rows, token_audit, gpu)
        partial = out / "results.partial.json"
        write_json(partial, report)
        partial.replace(receipt)

    finish(out, rows, manifest, token_audit, report)
    return 0 if all(r["status"] == "completed" for r in runs.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
