"""Replay entire workloads; exactly three reported benchmark metrics."""

import gc
import importlib.metadata
import inspect
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

from backend.contract import canonical, digest, model_input, validate_response, write_json
from backend.executors import load_factory
from backend.utils.memory import CpuMonitor, CudaMonitor, GIB, MemoryLedger
from backend.workloads.io import load_workload
from backend.attention.sharing import validate_sharing_identity, validate_sharing_trace


def batches(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def _check_envelope(batch, raw):
    if not isinstance(raw, dict) or set(raw) != {r["id"] for r in batch}:
        raise ValueError("Batch response request IDs do not match the input batch")


def replay(inputs, executor, monitor, ledger, clock=time.perf_counter, episode_ids=None):
    """No gold scoring, disk writes, or per-request timing inside the timed region."""
    executor.clear_request_cache()
    if hasattr(executor, "reset_execution_diagnostics"):
        executor.reset_execution_diagnostics()
    gc.collect()
    ledger.reset()
    monitor.start()
    outputs = []
    error = None
    started = clock()
    try:
        active_episode = None
        for batch in inputs:
            if episode_ids is not None:
                if len(batch) != 1:
                    raise ValueError("Trajectory replay requires batch_size=1")
                episode = episode_ids[batch[0]["id"]]
                if active_episode is not None and episode != active_episode:
                    executor.clear_request_cache()
                active_episode = episode
            raw = executor.predict_batch(batch)
            # The executor must return detached CPU JSON, so earlier entries are not mutated.
            outputs.append((batch, raw))
            if episode_ids is None:
                executor.clear_request_cache()
        if episode_ids is not None:
            executor.clear_request_cache()
        monitor.synchronize()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if episode_ids is not None:
            try:
                executor.clear_request_cache()
            except Exception:
                pass
        # A failed CUDA operation may also fail synchronization; retain the original error.
        try:
            monitor.synchronize()
        except Exception:
            pass
    elapsed = clock() - started
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Replay duration must be positive and finite")
    memory = monitor.read()
    records = {}
    for batch, raw in outputs:
        try:
            _check_envelope(batch, raw)
        except (ValueError, TypeError) as exc:
            for request in batch:
                records[request["id"]] = {"response": None, "decoded": None, "error": str(exc)}
            continue
        for request in batch:
            try:
                decoded = validate_response(request, raw[request["id"]])
                canonical(raw[request["id"]])
                records[request["id"]] = {"response": raw[request["id"]], "decoded": decoded, "error": None}
            except (ValueError, TypeError) as exc:
                records[request["id"]] = {"response": None, "decoded": None, "error": str(exc)}
    for batch in inputs:
        for request in batch:
            records.setdefault(request["id"], {"response": None, "decoded": None,
                                                "error": error or "Missing response"})
    completed = sum(record["error"] is None for record in records.values())
    result = {"elapsed_seconds": elapsed, "attempted_requests": len(records), "completed_requests": completed,
            "complete": completed == len(records) and error is None, "replay_error": error,
            "request_throughput_rps": completed / elapsed, "memory": memory,
            "memory_accounting": ledger.report(), "records": records}
    if hasattr(executor, "execution_diagnostics"):
        result["execution_diagnostics"] = executor.execution_diagnostics()
    return result


def accuracy(rows, records):
    labeled = [r for r in rows if r.get("gold") is not None]
    correct = sum(records.get(r["id"], {}).get("decoded") == r["gold"] for r in labeled)
    return {"request_accuracy": correct / len(labeled) if labeled else None,
            "correct_requests": correct, "labeled_requests": len(labeled)}


def bootstrap_median(values, seed=0):
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    draws = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(1000))
    return [draws[24], draws[974]]


def summarize(rows, replays):
    rates = [r["request_throughput_rps"] for r in replays]
    peaks = [r["memory"]["peak_allocated_bytes"] for r in replays
             if r["memory"]["peak_allocated_bytes"] is not None]
    first = replays[0]["records"]
    # Accuracy has one denominator of unique requests, from the first measured replay.
    # Repetition variation is validation metadata rather than extra accuracy samples.
    stable = all({k: v["decoded"] for k, v in r["records"].items()} ==
                 {k: v["decoded"] for k, v in first.items()} for r in replays)
    acc = accuracy(rows, first)
    budget_checks = [r["memory"]["budget_satisfied"] for r in replays]
    groups = {}
    for family in sorted({r["family"] for r in rows}):
        subset = [r for r in rows if r["family"] == family]
        groups[family] = accuracy(subset, first)
    question_groups = {}
    for count in sorted({sum(len(s["questions"]) for s in r["states"]) for r in rows}):
        subset = [r for r in rows if sum(len(s["questions"]) for s in r["states"]) == count]
        question_groups[str(count)] = accuracy(subset, first)
    return {
        "metrics": {"request_throughput_rps": statistics.median(rates),
                    "peak_allocated_gpu_gib": max(peaks) / GIB if peaks else None,
                    "request_accuracy": acc["request_accuracy"]},
        "uncertainty": {"throughput_median_bootstrap_95_percent": bootstrap_median(rates),
                        "unit": "whole replay", "note": "Exploratory with few repetitions; not independent request samples"},
        "validation": {"complete": all(r["complete"] for r in replays), "repeat_decisions_stable": stable,
                       "budget_satisfied": (all(budget_checks) if all(x is not None for x in budget_checks) else None),
                       "output_equivalence": "not_checked",
                       "winner_eligible": False,
                       "note": "No winner claims until reference equivalence is checked separately."},
        "accuracy_counts": {k: v for k, v in acc.items() if k != "request_accuracy"},
        "accuracy_scope": "unique requests in first measured replay; failures count incorrect",
        "accuracy_by_family": groups, "accuracy_by_question_count": question_groups,
        "request_count": len(rows), "replay_count": len(replays),
    }


def scorecard(summary):
    m = summary["metrics"]
    value = lambda x, scale=1: "N/A" if x is None else f"{x * scale:.4f}"
    title = "CPU INTEGRATION DEMO — not model benchmark results" if summary["executor"]["demo_only"] else "Benchmark results"
    return (f"# {title}\n\n"
            "| Executor | Request throughput (requests/s) | Peak allocated GPU memory (GiB) | Request accuracy (%) |\n"
            "|---|---:|---:|---:|\n"
            f"| {summary['executor']['name']} | {value(m['request_throughput_rps'])} | "
            f"{value(m['peak_allocated_gpu_gib'])} | {value(m['request_accuracy'], 100)} |\n\n"
            f"Requests: {summary['request_count']}; batch size: {summary['config']['batch_size']}; "
            f"complete: {summary['validation']['complete']}.\n\n"
            "Equivalence status and budget checks are in summary.json. CPU memory is never substituted for GPU memory.\n")


def run(workload, out, executor_spec, executor_config=None, device="cuda:0", batch_size=1,
        warmup=1, repeats=5, budget_bytes=None, monitor=None, episode_stream=False):
    if batch_size < 1 or warmup < 0 or repeats < 1:
        raise ValueError("batch_size/repeats must be positive and warmup nonnegative")
    rows, manifest = load_workload(workload)
    episode_ids = None
    if episode_stream:
        from backend.workloads.evolving import validate_episodes
        validate_episodes(rows)
        if batch_size != 1:
            raise ValueError("Trajectory replay requires batch_size=1")
        episode_ids = {r["id"]: r["metadata"]["episode_id"] for r in rows}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    config = {"executor_spec": executor_spec, "executor_config": executor_config or {}, "device": device,
              "batch_size": batch_size, "warmup_replays": warmup, "repeats": repeats,
              "budget_bytes": budget_bytes, "cross_request_prefix_reuse": False,
              "episode_stream": episode_stream,
              "measurement_scope": "tokenization through CPU response conversion; whole offline replay"}
    package = Path(__file__).parent
    provenance = {"schema_version": 1, "config": config, "workload_manifest": manifest,
                  "manifest_sha256": digest(Path(workload) / "manifest.json"),
                  "python": sys.version, "platform": platform.platform(),
                  "harness_sources": {str(f.relative_to(package)): digest(f) for f in sorted(package.rglob("*"))
                                      if f.suffix in (".py", ".json")},
                  "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                               if d.metadata.get("Name")}}
    write_json(out / "run.json", provenance)
    try:
        if monitor is None:
            monitor = CpuMonitor(budget_bytes) if device == "cpu" else CudaMonitor(device, budget_bytes)
        ledger = MemoryLedger()
        factory = load_factory(executor_spec)
        source = inspect.getsourcefile(factory)
        provenance["executor_factory_source"] = {"path": source, "sha256": digest(source)} if source else None
        executor = factory(config["executor_config"], ledger)
        identity = executor.metadata()
        validate_sharing_identity(identity)
        if identity.get("cross_request_prefix_reuse") and not episode_stream:
            raise ValueError("Cross-read cache reuse requires explicit --episode-stream boundaries")
        config["cross_request_prefix_reuse"] = bool(identity.get("cross_request_prefix_reuse"))
        if not isinstance(identity.get("demo_only"), bool) or not identity.get("name"):
            raise ValueError("Executor metadata requires name and explicit demo_only boolean")
        if identity.get("device") != device:
            raise ValueError("Executor device does not match memory monitor device")
        if not identity["demo_only"]:
            for key in ("source_revision", "checkpoint_sha256", "tokenizer_sha256", "precision"):
                if not identity.get(key):
                    raise ValueError("Real executor must provide provenance: " + key)
        provenance.update(executor=identity, hardware=monitor.metadata())
        write_json(out / "run.json", provenance)
        # Input copying is setup only. Tokenization stays inside predict_batch.
        inputs = batches([model_input(r) for r in rows], batch_size)
        for _ in range(warmup):
            if episode_ids is not None:
                executor.clear_request_cache()
            active_episode = None
            for batch in inputs:
                if episode_ids is not None:
                    episode = episode_ids[batch[0]["id"]]
                    if active_episode is not None and episode != active_episode:
                        executor.clear_request_cache()
                    active_episode = episode
                raw = executor.predict_batch(batch)
                _check_envelope(batch, raw)
                for request in batch:
                    validate_response(request, raw[request["id"]])
                del raw
                if episode_ids is None:
                    executor.clear_request_cache()
            if episode_ids is not None:
                executor.clear_request_cache()
            monitor.synchronize()
        results = []
        for index in range(repeats):
            result = replay(inputs, executor, monitor, ledger, episode_ids=episode_ids)
            write_json(out / f"replay-{index:03d}.json", result)
            if result["complete"]:
                validate_sharing_trace(rows, result, identity)
            results.append(result)
            if not result["complete"]:
                break  # Do not continue on a potentially damaged CUDA context.
        summary = summarize(rows, results)
        summary["validation"]["cross_request_sharing_checked"] = (
            not identity["demo_only"] and bool(identity.get("prefix_sharing"))
            and all(r["complete"] for r in results))
        if summary["validation"]["cross_request_sharing_checked"]:
            summary["validation"]["sharing_replay_sha256"] = {
                f"replay-{i:03d}.json": digest(out / f"replay-{i:03d}.json") for i in range(len(results))}
        summary.update(executor=identity, config=config, workload_sha256=manifest["requests_sha256"])
        write_json(out / "summary.json", summary)
        (out / "scorecard.md").write_text(scorecard(summary))
        return summary
    except Exception as exc:
        write_json(out / "failure.json", {"stage": "setup_or_measurement", "error": f"{type(exc).__name__}: {exc}",
                                         "metrics": None, "winner_eligible": False})
        raise
    finally:
        if monitor is not None:
            monitor.close()
