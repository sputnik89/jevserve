#!/usr/bin/env python3
"""Verify cached replays when their timed independent baseline exhausted GPU memory."""
import argparse
from pathlib import Path
import subprocess
import sys

BENCHMARK = Path(__file__).resolve().parents[3] / "benchmark"
sys.path.insert(0, str(BENCHMARK))
from jevbench.cli import verify
from jevbench.contract import digest, read_json, write_json
from jevbench.ordering import ORDERS
from jevbench.ordering_experiment import paired_interval
from jevbench.workloads import load_workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/nanojev"))
    args = parser.parse_args()
    study, out = args.study.resolve(), args.out.resolve()
    rows, manifest = load_workload(args.workload)
    matrix = read_json(study / "results.json")
    if manifest["requests_sha256"] != matrix["workload_sha256"] or len(matrix["runs"]) != 8:
        raise ValueError("Expected all eight attempts on the same frozen workload")
    out.mkdir(parents=True, exist_ok=False)
    report = {"workload_sha256": manifest["requests_sha256"], "study_sha256": digest(study / "results.json"),
              "driver_sha256": digest(__file__), "purpose": "Correctness only", "orders": {}}
    records = {}
    passed = True
    for order in ORDERS:
        baseline = order + "-independent"
        status = matrix["runs"][baseline]["status"]
        if status == "completed":
            records[order] = read_json(study / baseline / "replay-000.json")["records"]
            continue
        if status != "oom":
            continue
        config = read_json(study / (baseline + ".config.json"))
        config["checkpoint_dir"] = str(args.checkpoint.resolve())
        config_path = out / (order + ".config.json")
        write_json(config_path, config)
        reference = out / order
        cmd = [sys.executable, "-m", "jevbench", "run", "--workload", str(args.workload.resolve()),
               "--executor", "jevbench.serial_reference:reference", "--executor-config", str(config_path),
               "--episode-stream", "--batch-size", "1", "--warmup", "0", "--repeats", "1", "--out", str(reference)]
        print("Computing independent correctness reference for " + order, flush=True)
        with (out / (order + ".log")).open("w") as log:
            subprocess.run(cmd, cwd=BENCHMARK, stdout=log, stderr=subprocess.STDOUT, check=True)
        replay = read_json(reference / "replay-000.json")
        summary = read_json(reference / "summary.json")
        if replay["memory"]["process_sampling"]["device_uuid"] != matrix["gpu_uuid"]:
            raise ValueError("Reference ran on a different GPU")
        records[order] = replay["records"]
        checks = {}
        report["orders"][order] = {"accuracy": summary["metrics"]["request_accuracy"],
                                   "correct_requests": summary["accuracy_counts"]["correct_requests"],
                                   "comparisons": checks}
        for name, run in matrix["runs"].items():
            if run["order"] == order and run["budget"] and run["exit_code"] == 0:
                result = verify(study / name, reference, out / (name + "-equivalence.json"), 1e-5)
                checks[name] = result["passed"]
                passed &= result["passed"]
        write_json(out / "verification.json", report)
    if len(records) == 2:
        report["ordering_accuracy"] = paired_interval(rows, records, *ORDERS)
    report["all_compared_runs_passed"] = passed
    write_json(out / "verification.json", report)
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
