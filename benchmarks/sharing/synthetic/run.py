#!/usr/bin/env python3
"""Prepare, run in fresh CUDA workers, and compare a controlled length sweep."""

import argparse
import csv
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
from pathlib import Path

from backend.contract import digest, model_input, read_json, validate_response, write_json
from backend.model.nanojev import release_lock
from backend.paths import checkpoint_dir
from backend.workloads.io import freeze, load_workload
from benchmarks.sharing.synthetic.workload import audit_rows, make_rows, validate_setup
from benchmarks.common.provenance import ROOT as REPO, sharing_sources

HERE = Path(__file__).resolve().parent


def source_hashes():
    return sharing_sources('synthetic')


def expected_checkpoint_hash():
    # Preparation can run with metadata only. Each worker verifies the actual weights.
    return next(f["sha256"] for f in release_lock()["files"] if f["path"] == "best.safetensors")


def prepare(out, config_path, checkpoint):
    from backend.workloads.public import tokenizer_tools
    config = read_json(config_path)
    validate_setup(config)
    checkpoint = Path(checkpoint).resolve()
    tokenizer, upstream, tokenizer_hash = tokenizer_tools(checkpoint)
    max_length = read_json(checkpoint / "config.json")["max_length"]
    rows = make_rows(config, tokenizer)
    audit = audit_rows(rows, tokenizer, upstream, max_length)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", config)
    write_json(out / "token-audit.json", audit)
    trials = []
    for length, cell in rows.items():
        path = out / "workloads" / f"s{length}"
        freeze(cell, path, {"experiment": config["experiment"], "sharing_scope": "intra_request_only",
                           "state_tokens": length, "seed": config["seed"],
                           "samples": config["samples_per_length"], "suffix_sha256": audit["suffix_sha256"],
                           "sample_pairing": "same seeded word stream, cut to an exact state token length"})
        for strategy in ("batch", "prefix"):
            trials.append({"id": f"s{length}-{strategy}", "state_tokens": length, "strategy": strategy,
                           "workload": str(path.relative_to(out))})
    random.Random(config["seed"]).shuffle(trials)
    artifacts = [out / "config.json", out / "token-audit.json"]
    artifacts += list((out / "workloads").glob("*/*.json*"))
    plan = {"experiment": config["experiment"], "sharing_scope": "intra_request_only",
            "checkpoint_sha256": expected_checkpoint_hash(), "tokenizer_sha256": tokenizer_hash, "max_length": max_length,
            "source_hashes": source_hashes(), "trials": trials,
            "prepared_file_hashes": {str(p.relative_to(out)): digest(p) for p in sorted(artifacts)},
            "measurement_scope": "whole replay: tokenization through CPU response conversion and cleanup",
            "accuracy": None, "status": "prepared; no GPU measurements yet"}
    write_json(out / "plan.json", plan)
    print(f"Prepared {len(rows)} lengths, {sum(map(len, rows.values()))} requests, {len(trials)} CUDA trials: {out}")


def check_prepared(inputs):
    plan = read_json(inputs / "plan.json")
    config = read_json(inputs / "config.json")
    validate_setup(config)
    if plan["sharing_scope"] != "intra_request_only" or source_hashes() != plan["source_hashes"]:
        raise ValueError("Experiment source changed after preparation; prepare a new input directory")
    if plan.get("checkpoint_sha256") != expected_checkpoint_hash():
        raise ValueError("Synthetic plan does not match the pinned NanoJev checkpoint")
    for name, expected in plan["prepared_file_hashes"].items():
        if digest(inputs / name) != expected:
            raise ValueError(f"Prepared input changed: {name}")
    return plan, config


def load_experiment(out, inputs):
    # Older runs kept the plan, workloads and measurements in the same directory.
    inputs = Path(inputs or out).resolve()
    plan, config = check_prepared(inputs)
    if inputs != out:
        identity = out / "inputs.json"
        fingerprint = {"plan_sha256": digest(inputs / "plan.json")}
        if identity.exists():
            if read_json(identity) != fingerprint:
                raise ValueError("Run belongs to a different input plan")
        elif (out / "runs").exists() or (out / "plan.json").exists() or any(out.glob("*.receipt.json")):
            raise ValueError("Cannot verify the input plan for existing trials")
        else:
            out.mkdir(parents=True, exist_ok=True)
            write_json(identity, fingerprint)
    return inputs, plan, config


def check_trace(rows, replay):
    diagnostics = replay.get("execution_diagnostics", {})
    if diagnostics.get("sharing_scope") != "intra_request_only":
        raise ValueError("Missing intra-request scope receipt")
    reads = diagnostics.get("reads", [])
    if len(reads) != len(rows):
        raise ValueError("Missing request execution receipts")
    for row, trace in zip(rows, reads):
        expected = row["metadata"]["state_tokens"]
        if (trace.get("request_id") != row["id"] or trace.get("state_tokens") != expected
                or trace.get("sharing_scope") != "intra_request_only"
                or trace.get("cross_request_reused_tokens") != 0 or trace.get("state_prefills") != 1
                or trace.get("suffix_batch_rows") != 4
                or trace.get("prefix_forward_shape") != [1, expected]):
            raise ValueError("Incorrect state prefill, request shape, or reuse scope")
        lengths = trace.get("suffix_tokens", [])
        if (len(lengths) != 4 or any(type(n) is not int or n < 1 for n in lengths)
                or trace.get("suffix_forward_shape") != [4, max(lengths)]):
            raise ValueError("Invalid suffix batch receipt")


def worker(out, trial_id, device, inputs=None, checkpoint=None):
    from backend.utils.memory import CudaMonitor, MemoryLedger
    from backend.model.nanojev import NanoJevExecutor
    from backend.runner import replay, summarize
    from benchmarks.sharing.synthetic.executors import IntraRequestExecutor

    out = Path(out).resolve()
    input_dir, plan, config = load_experiment(out, inputs)
    trial = next(t for t in plan["trials"] if t["id"] == trial_id)
    cell = out / "runs" / trial_id
    cell.mkdir(parents=True, exist_ok=False)
    monitor = None
    try:
        rows, manifest = load_workload(input_dir / trial["workload"])
        monitor = CudaMonitor(device)
        executor_config = {"checkpoint_dir": str(checkpoint or checkpoint_dir()), "precision": "fp32",
                           "max_length": plan["max_length"], "batch_questions": 1,
                           "seed": config["seed"], "memory_components": False}
        cls = NanoJevExecutor if trial["strategy"] == "batch" else IntraRequestExecutor
        executor = cls(executor_config, MemoryLedger())
        identity = executor.metadata()
        identity.setdefault("sharing_scope", "none")
        identity.setdefault("within_request_prefix_reuse", False)
        identity.setdefault("cross_request_prefix_reuse", False)
        hardware = monitor.metadata()
        uuid = getattr(monitor.properties, "uuid", None)
        hardware["gpu_uuid"] = str(uuid) if uuid is not None else None
        provenance = {"trial": trial, "config": config, "executor": identity,
                      "hardware": hardware, "python": sys.version, "platform": platform.platform(),
                      "source_hashes": plan["source_hashes"], "workload_sha256": manifest["requests_sha256"],
                      "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                                   if d.metadata.get("Name")}}
        write_json(cell / "run.json", provenance)
        batches = [[model_input(row)] for row in rows]  # exactly one request per executor call
        for _ in range(config["warmup_replays"]):
            for batch in batches:
                executor.predict_batch(batch)
                executor.clear_request_cache()
            monitor.synchronize()
        executor.clear_request_cache()
        replays = []
        for index in range(config["measured_replays"]):
            result = replay(batches, executor, monitor, executor.ledger)
            write_json(cell / f"replay-{index:03d}.json", result)
            if result["complete"] and trial["strategy"] == "prefix":
                check_trace(rows, result)
            replays.append(result)
            if not result["complete"]:
                raise RuntimeError(result["replay_error"] or "Incomplete replay")
        summary = summarize(rows, replays)
        summary.update(executor=identity, hardware=hardware, trial=trial,
                       workload_sha256=manifest["requests_sha256"], sharing_scope="intra_request_only",
                       replay_sha256={f"replay-{i:03d}.json": digest(cell / f"replay-{i:03d}.json")
                                      for i in range(len(replays))})
        summary["validation"]["intra_request_trace_checked"] = trial["strategy"] == "prefix"
        write_json(cell / "summary.json", summary)
    except Exception as exc:
        write_json(cell / "failure.json", {"error": f"{type(exc).__name__}: {exc}",
                                          "metrics": None, "winner_eligible": False})
        raise
    finally:
        if monitor is not None:
            monitor.close()


def compare(out, length, config, inputs=None):
    base = out / "runs" / f"s{length}-batch"
    prefix = out / "runs" / f"s{length}-prefix"
    rows, manifest = load_workload(Path(inputs or out) / "workloads" / f"s{length}")
    summaries = [read_json(p / "summary.json") for p in (base, prefix)]
    a, b = summaries
    runs = [read_json(p / "run.json") for p in (base, prefix)]
    for key in ("config", "source_hashes", "packages"):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Strategies used different {key}")
    if not a["workload_sha256"] == b["workload_sha256"] == manifest["requests_sha256"]:
        raise ValueError("Strategies used different requests")
    for key in ("checkpoint_sha256", "tokenizer_sha256", "source_revision", "precision", "batch_questions"):
        if a["executor"][key] != b["executor"][key]:
            raise ValueError(f"Model/execution setting changed: {key}")
    if not a["hardware"]["gpu_uuid"] or a["hardware"]["gpu_uuid"] != b["hardware"]["gpu_uuid"]:
        raise ValueError("Cannot verify the same physical GPU")
    if b["executor"]["sharing_scope"] != "intra_request_only" or b["executor"]["cross_request_prefix_reuse"]:
        raise ValueError("Incorrect sharing scope")
    expected = read_json(base / "replay-000.json")["records"]
    failures, maximum = [], 0.0
    for path, summary in zip((base, prefix), summaries):
        if (not summary["validation"]["complete"]
                or summary["replay_count"] != config["measured_replays"]):
            raise ValueError("Missing or incomplete measured replays")
        expected_files = {f"replay-{i:03d}.json" for i in range(config["measured_replays"])}
        if set(summary["replay_sha256"]) != expected_files:
            raise ValueError("Missing measured replay hashes")
        for name, sha in summary["replay_sha256"].items():
            if digest(path / name) != sha:
                raise ValueError("Raw replay modified after measurement")
            result = read_json(path / name)
            records = result["records"]
            if set(records) != {r["id"] for r in rows}:
                raise ValueError("Missing request responses")
            if path == prefix:
                check_trace(rows, result)
            for row in rows:
                rid = row["id"]
                actual, reference = records[rid]["response"], expected[rid]["response"]
                decoded = validate_response(row, actual)
                if decoded != validate_response(row, reference):
                    failures.append({"strategy": summary["trial"]["strategy"], "replay": name,
                                     "request_id": rid, "reason": "decoded_answer_changed"})
                for sid in reference:
                    for qid in reference[sid]:
                        for cid, probability in reference[sid][qid].items():
                            error = abs(actual[sid][qid][cid] - probability)
                            maximum = max(maximum, error)
                            if error > config["absolute_probability_tolerance"]:
                                failures.append({"strategy": summary["trial"]["strategy"], "replay": name,
                                                 "request_id": rid, "reason": "probability_changed"})
    return {"passed": not failures, "maximum_probability_error": maximum, "failures": failures,
            "absolute_probability_tolerance": config["absolute_probability_tolerance"],
            "rule": "all measured replays of both strategies match baseline replay 0 distributions and decisions"}


def aggregate(out, inputs=None):
    import statistics
    out = Path(out).resolve()
    inputs, _, config = load_experiment(out, inputs)
    table = []
    for length in config["state_tokens"]:
        row = {"state_tokens": length, "status": "not_measured", "accepted": False}
        paths = [out / "runs" / f"s{length}-{strategy}" for strategy in ("batch", "prefix")]
        failures = [read_json(p / "failure.json") for p in paths if (p / "failure.json").exists()]
        for strategy in ("batch", "prefix"):
            receipt = out / f"s{length}-{strategy}.receipt.json"
            if receipt.exists() and read_json(receipt)["exit_code"] != 0:
                failures.append({"strategy": strategy, "worker_exit_code": read_json(receipt)["exit_code"]})
        if failures:
            row.update(status="failed", failures=failures)
        elif all((p / "summary.json").exists() for p in paths):
            try:
                acceptance = compare(out, length, config, inputs)
                row.update(status="measured", accepted=acceptance["passed"], acceptance=acceptance)
                for strategy, path in zip(("batch", "prefix"), paths):
                    summary = read_json(path / "summary.json")
                    metrics = summary["metrics"]
                    row[f"{strategy}_requests_per_second"] = metrics["request_throughput_rps"]
                    row[f"{strategy}_peak_allocated_gib"] = metrics["peak_allocated_gpu_gib"]
                    count = summary["request_count"]
                    means = [read_json(path / f"replay-{i:03d}.json")["elapsed_seconds"] * 1000 / count
                             for i in range(summary["replay_count"])]
                    row[f"{strategy}_median_replay_mean_latency_ms"] = statistics.median(means)
                if row["accepted"]:
                    row["prefix_speedup"] = row["prefix_requests_per_second"] / row["batch_requests_per_second"]
            except Exception as exc:
                row.update(status="validation_failed", accepted=False, error=f"{type(exc).__name__}: {exc}")
        table.append(row)
    report = {"sharing_scope": "intra_request_only", "cells": table,
              "all_accepted": all(r["accepted"] for r in table), "accuracy": None,
              "note": "Unlabeled execution comparison; no crossover claim outside measured lengths."}
    write_json(out / "results.json", report)
    columns = ["state_tokens", "status", "accepted", "batch_requests_per_second", "prefix_requests_per_second",
               "prefix_speedup", "batch_peak_allocated_gib", "prefix_peak_allocated_gib",
               "batch_median_replay_mean_latency_ms", "prefix_median_replay_mean_latency_ms"]
    with (out / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)
    lines = ["# Intra-request state-length sweep", "", "Synthetic, unlabeled; accuracy N/A.", "",
             "| State tokens | Status | Accepted | Batch req/s | Prefix req/s | Prefix / batch |",
             "|---:|---|---|---:|---:|---:|"]
    for row in table:
        values = [f"{row[key]:.4f}" if key in row else "N/A" for key in
                  ("batch_requests_per_second", "prefix_requests_per_second", "prefix_speedup")]
        lines.append(f"| {row['state_tokens']} | {row['status']} | {row['accepted']} | {' | '.join(values)} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    return report


def launch(out, device, inputs=None, checkpoint=None):
    import torch
    out = Path(out).resolve()
    inputs, plan, _ = load_experiment(out, inputs)
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise RuntimeError("Measurements require CUDA; preparation and tiny-model tests can run locally")
    checkpoint = Path(checkpoint or checkpoint_dir()).expanduser().resolve()
    for trial in plan["trials"]:
        receipt = out / f"{trial['id']}.receipt.json"
        if receipt.exists():
            continue  # resume only unstarted trials; never overwrite failed or completed workers
        cmd = [sys.executable, "-m", "benchmarks.sharing.synthetic.run", "worker", "--out", str(out),
               "--inputs", str(inputs), "--checkpoint", str(checkpoint), "--trial", trial["id"], "--device", device]
        with (out / f"{trial['id']}.log").open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
        write_json(receipt, {"trial": trial, "exit_code": result.returncode})
        print(f"{trial['id']}: exit {result.returncode}", flush=True)
        aggregate(out, inputs)
    return aggregate(out, inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Freeze and audit inputs; no GPU model loading")
    prep.add_argument("--config", default=str(HERE / "setup.json"))
    prep.add_argument("--checkpoint", default=str(checkpoint_dir()))
    prep.add_argument("--out", required=True)
    for name in ("run", "worker", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("--out", required=True)
        command.add_argument("--inputs", help="Prepared input directory (defaults to --out for combined runs)")
        if name != "summarize":
            command.add_argument("--device", default="cuda:0")
            command.add_argument("--checkpoint", default=str(checkpoint_dir()))
        if name == "worker":
            command.add_argument("--trial", required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.out, args.config, args.checkpoint)
        elif args.command == "worker":
            worker(args.out, args.trial, args.device, args.inputs, args.checkpoint)
        elif args.command == "run":
            return 0 if launch(args.out, args.device, args.inputs, args.checkpoint)["all_accepted"] else 1
        else:
            report = aggregate(args.out, args.inputs)
            print(json.dumps({"all_accepted": report["all_accepted"], "cells": len(report["cells"])}))
        return 0
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
