"""Four-condition prompt-order/prefix-sharing experiment on read/write trajectories."""

import math
import random
import subprocess
import sys
from pathlib import Path

from backend.contract import digest, model_input, read_json, write_json
from backend.workloads.evolving import read_phases, validate_episodes
from backend.model.nanojev import pack_requests
from backend.paths import checkpoint_dir
from backend.model.ordering import ORDERS, prepare_ordered_examples
from backend.workloads.io import freeze, load_workload
from backend.attention.sharing import validate_sharing_identity, validate_sharing_trace

CONDITIONS = {"A": ("state-first", "independent"), "B": ("state-first", "prefix"),
              "C": ("question-first", "independent"), "D": ("question-first", "prefix")}


def condition_directory(key):
    return key + "-" + "-".join(CONDITIONS[key])


def audit_ordering(workload, checkpoint, out, max_length=None):
    from backend.workloads.public import tokenizer_tools

    rows, manifest = load_workload(workload)
    validate_episodes(rows)
    tokenizer, upstream, token_hash = tokenizer_tools(checkpoint)
    limit = read_json(Path(checkpoint) / "config.json")["max_length"] if max_length is None else max_length
    if type(limit) is not int or limit < 1:
        raise ValueError("max_length must be a positive integer")
    out = Path(out)
    if out.exists():
        raise ValueError("Audit output already exists")
    records = {}
    for row in rows:
        payload, _ = pack_requests([model_input(row)])
        lengths = {order: [len(path) for ex in prepare_ordered_examples(payload, tokenizer, limit, upstream, order)
                           for path in ex["leaf_tokens"]] for order in ORDERS}
        if lengths[ORDERS[0]] != lengths[ORDERS[1]]:
            raise ValueError("Prompt permutation changed token counts")
        records[row["id"]] = lengths
    report = {"workload_sha256": manifest["requests_sha256"], "tokenizer_sha256": token_hash,
              "max_length": limit, "equal_token_counts": True, "requests": records,
              "boundary": "Complete paths in both orders; overlength inputs rejected without truncation"}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    return report



def paired_interval(rows, records, left, right, seed=0):
    """Paired accuracy delta; resample whole correlated trajectory clusters."""
    clusters = {}
    for row in rows:
        cluster = row["metadata"].get("cluster_id", row["metadata"]["episode_id"])
        delta, n = clusters.get(cluster, (0, 0))
        rid, gold = row["id"], row["gold"]
        delta += int(records[right][rid]["decoded"] == gold) - int(records[left][rid]["decoded"] == gold)
        clusters[cluster] = (delta, n + 1)
    values = list(clusters.values())
    estimate = sum(v[0] for v in values) / sum(v[1] for v in values)
    interval = None
    if len(values) > 1:
        rng = random.Random(seed)
        draws = []
        for _ in range(1000):
            sample = rng.choices(values, k=len(values))
            draws.append(sum(v[0] for v in sample) / sum(v[1] for v in sample))
        draws.sort()
        interval = [100 * draws[24], 100 * draws[974]]
    return {"accuracy_delta_percentage_points": 100 * estimate, "bootstrap_95_percent": interval,
            "clusters": len(values), "unit": "Whole trajectory cluster, including matched representation/position variants",
            "note": "Exploratory percentile interval; no independent-read assumption or winner declaration"}


def compare_matrix(workload, group, out, atol=1e-5):
    from backend.cli import verify

    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    rows, manifest = load_workload(workload)
    validate_episodes(rows)
    if any(r.get("gold") is None for r in rows):
        raise ValueError("Every read requires ground truth")
    group, out = Path(group), Path(out)
    if out.exists():
        raise ValueError("Comparison output already exists")
    runs = {key: group / condition_directory(key) for key in CONDITIONS}
    summaries = {key: read_json(path / "summary.json") for key, path in runs.items()}
    base = summaries["A"]
    records = {}
    for key, summary in summaries.items():
        identity, config = summary["executor"], summary["config"]
        validate_sharing_identity(identity)
        order, strategy = CONDITIONS[key]
        if (summary["workload_sha256"] != manifest["requests_sha256"] or identity.get("prompt_order") != order
                or identity.get("execution_strategy") != strategy):
            raise ValueError("Workload or execution condition mismatch")
        if not summary["validation"]["complete"]:
            raise ValueError("Comparison requires complete runs; failed artifacts remain available")
        if identity.get("cross_request_prefix_reuse") != (strategy == "prefix"):
            raise ValueError("Incorrect cross-read cache policy")
        for field in ("checkpoint_sha256", "tokenizer_sha256", "precision", "demo_only", "source_revision"):
            if identity.get(field) != base["executor"].get(field):
                raise ValueError("Executor identity mismatch: " + field)
        for field in ("device", "batch_size", "warmup_replays", "repeats", "budget_bytes", "episode_stream"):
            if config[field] != base["config"][field]:
                raise ValueError("Replay configuration mismatch: " + field)
        if not config["episode_stream"] or config["batch_size"] != 1:
            raise ValueError("All conditions require serial trajectory replay")
        common, reference = dict(config["executor_config"]), dict(base["config"]["executor_config"])
        for item in (common, reference):
            item.pop("prompt_order", None)
            item.pop("execution_strategy", None)
        if common != reference:
            raise ValueError("Configurations differ beyond order and execution strategy")
        records[key] = read_json(runs[key] / "replay-000.json")["records"]
        for index in range(summary["replay_count"]):
            validate_sharing_trace(rows, read_json(runs[key] / f"replay-{index:03d}.json"), identity)
        if set(records[key]) != {r["id"] for r in rows}:
            raise ValueError("Read IDs do not match frozen workload")
    phases = read_phases(rows)
    groups, details = {}, []
    for row in rows:
        rid, meta, gold = row["id"], row["metadata"], row["gold"]
        phase = phases[rid]["phase"]
        labels = ["all", "family:" + row["family"], "phase:" + phase]
        age = phases[rid]["reads_since_answer_change"]
        if age is not None:
            labels.append("post_answer_change:" + ("first_read" if age == 0 else "later_reads"))
        labels += [field + ":" + str(meta[field]) for field in ("domain", "representation", "edit_region") if field in meta]
        correct = {key: records[key][rid]["decoded"] == gold for key in CONDITIONS}
        stale = {key: phases[rid]["obsolete_gold"] is not None and not correct[key] and
                      records[key][rid]["decoded"] == phases[rid]["obsolete_gold"] for key in CONDITIONS}
        for label in labels:
            g = groups.setdefault(label, {"reads": 0, "correct": dict.fromkeys(CONDITIONS, 0),
                                          "stale_previous_answer_errors": dict.fromkeys(CONDITIONS, 0)})
            g["reads"] += 1
            for key in CONDITIONS:
                g["correct"][key] += correct[key]
                g["stale_previous_answer_errors"][key] += stale[key]
        details.append({"request_id": rid, "episode_id": meta["episode_id"], "step": meta["step"],
                        "phase": phase, "reads_since_answer_change": age,
                        "correct": correct, "stale_previous_answer_error": stale})
    for g in groups.values():
        g["accuracy"] = {key: n / g["reads"] for key, n in g["correct"].items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    acceptance = {}
    # Never apply equivalence across different prompt orders.
    for ref, candidate in (("A", "B"), ("C", "D")):
        filename = out.with_name(out.stem + f"-{candidate}-vs-{ref}-equivalence.json")
        acceptance[candidate + "-vs-" + ref] = verify(runs[candidate], runs[ref], filename, atol)
    comparisons = {f"{right}-minus-{left}": paired_interval(rows, records, left, right)
                   for left, right in (("A", "C"), ("A", "B"), ("C", "D"), ("B", "D"), ("A", "D"))}
    report = {"workload_sha256": manifest["requests_sha256"], "demo_only": base["executor"]["demo_only"],
              "conditions": {key: {"prompt_order": o, "execution_strategy": s} for key, (o, s) in CONDITIONS.items()},
              "metrics": {key: s["metrics"] for key, s in summaries.items()},
              "cache_equivalence": acceptance,
              "cache_acceptance_passed": all(v["passed"] for v in acceptance.values()),
              "accuracy_by_group": groups, "paired_accuracy_deltas": comparisons, "reads": details,
              "repeat_decisions_stable": {key: s["validation"]["repeat_decisions_stable"] for key, s in summaries.items()},
              "run_sha256": {key: digest(path / "run.json") for key, path in runs.items()},
              "response_sha256": {key: digest(path / "replay-000.json") for key, path in runs.items()},
              "interpretation": "C-A isolates order; B-A and D-C test cache preservation/savings; D-B compares cached orders; "
                                "D-A compares the combined approach. Accuracy is first measured replay, once per read."}
    write_json(out, report)
    return report


def run_experiment(workload, out, config=None, device="cuda:0", batch_size=1, warmup=1, repeats=5,
                   seed=0, by_family=False, demo=False, cache_tokens=4096, atol=1e-5):
    rows, manifest = load_workload(workload)
    validate_episodes(rows)
    if batch_size != 1 or warmup < 0 or repeats < 1 or type(cache_tokens) is not int or cache_tokens < 1:
        raise ValueError("Require batch_size=1, nonnegative warmup, positive repeats/cache_tokens")
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    if any(len(r["states"]) != 1 or len(r["states"][0]["questions"]) != 1 or r.get("gold") is None for r in rows):
        raise ValueError("Each trajectory read must contain one labeled state/question")
    if demo and (device != "cpu" or config):
        raise ValueError("Demo requires --device cpu and no executor config")
    if not demo and device == "cpu":
        raise ValueError("Model experiments require CUDA; use --demo for plumbing checks")
    if config and set(config) & {"prompt_order", "execution_strategy", "cache_tokens"}:
        raise ValueError("Experiment controls prompt_order, execution_strategy and cache_tokens")
    config = ({} if demo else {"checkpoint_dir": str(checkpoint_dir()), "precision": "fp32", "batch_questions": 1,
                              "seed": 0, **(config or {})})
    if not demo:
        config["checkpoint_dir"] = str(Path(config["checkpoint_dir"]).expanduser().resolve())
    config["cache_tokens"] = cache_tokens
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    index = {"experiment": "evolving-order-and-prefix", "version": 3, "demo_only": demo, "seed": seed,
             "workload_sha256": manifest["requests_sha256"], "cache_scope": "cross_request_only",
             "cache_admission": "previous completed request; total retained token slots", "cache_tokens": cache_tokens,
             "conditions": CONDITIONS, "groups": [], "complete": False, "cache_acceptance_passed": False}
    write_json(root / "experiment.json", index)
    if not demo:
        try:
            audit_ordering(workload, config["checkpoint_dir"], root / "token-audit.json", config.get("max_length"))
        except Exception as exc:
            write_json(root / "failure.json", {"stage": "token_audit", "error": f"{type(exc).__name__}: {exc}"})
            raise
    subsets = ({f: [r for r in rows if r["family"] == f] for f in sorted({r["family"] for r in rows})}
               if by_family else {"all": rows})
    lines = ["# " + ("CPU integration demo — not model results" if demo else "Order and prefix-sharing experiment"), "",
             "| Group | Condition | Order | Strategy | Requests/s | Peak allocated GiB | Request accuracy (%) |",
             "|---|---|---|---|---:|---:|---:|"]
    rng = random.Random(seed)
    for number, (label, subset) in enumerate(subsets.items()):
        group = root / f"group-{number:03d}"
        group.mkdir()
        frozen = group / "workload"
        freeze(subset, frozen, {"kind": "trajectory_subset", "source_requests_sha256": manifest["requests_sha256"],
                                "group": label, "chronology": "Original episode order retained"})
        execution_order = list(CONDITIONS)
        rng.shuffle(execution_order)
        record = {"group": label, "directory": group.name, "execution_order": execution_order, "runs": []}
        index["groups"].append(record)
        for key in execution_order:
            order, strategy = CONDITIONS[key]
            name = condition_directory(key)
            cfg = group / (name + ".json")
            write_json(cfg, {**config, "prompt_order": order, "execution_strategy": strategy})
            cmd = [sys.executable, "-m", "backend", "run", "--workload", str(frozen), "--out", str(group / name),
                   "--executor", "backend.model.ordering:" + ("demo" if demo else "ordered"),
                   "--executor-config", str(cfg), "--device", device, "--batch-size", "1", "--episode-stream",
                   "--warmup", str(warmup), "--repeats", str(repeats)]
            result = subprocess.run(cmd, cwd=Path.cwd(), capture_output=True, text=True)
            (group / (name + ".log")).write_text(result.stdout + result.stderr)
            entry = {"condition": key, "prompt_order": order, "execution_strategy": strategy,
                     "exit_code": result.returncode, "directory": name}
            record["runs"].append(entry)
            path = group / name / "summary.json"
            if path.exists():
                summary = read_json(path)
                entry.update(metrics=summary["metrics"], validation=summary["validation"])
                m = summary["metrics"]
                fmt = lambda x, scale=1: "N/A" if x is None else f"{x * scale:.4f}"
                lines.append(f"| {label} | {key} | {order} | {strategy} | {fmt(m['request_throughput_rps'])} | "
                             f"{fmt(m['peak_allocated_gpu_gib'])} | {fmt(m['request_accuracy'], 100)} |")
            else:
                entry["metrics"] = None
                lines.append(f"| {label} | {key} | {order} | {strategy} | FAILED | N/A | N/A |")
            write_json(root / "experiment.json", index)
            print(f"{label}: {key} ({order}, {strategy}), exit={result.returncode}", flush=True)
        record["comparison"], record["cache_acceptance_passed"] = None, False
        if all(r["exit_code"] == 0 for r in record["runs"]):
            try:
                report = compare_matrix(frozen, group, group / "comparison.json", atol)
                record["comparison"] = "comparison.json"
                record["cache_acceptance_passed"] = report["cache_acceptance_passed"]
            except Exception as exc:
                record["comparison_error"] = f"{type(exc).__name__}: {exc}"
    index["complete"] = all(g["comparison"] is not None for g in index["groups"])
    index["cache_acceptance_passed"] = all(g["cache_acceptance_passed"] for g in index["groups"])
    write_json(root / "experiment.json", index)
    lines += ["", "Cache equivalence is checked only at the same prompt order (B vs A, D vs C).",
              "Order changes may change accuracy. Read-phase accuracy and stale-answer diagnostics are in comparison.json.",
              "Caches reset at trajectory/replay boundaries; writes are simulated outside the read-inference timing.",
              f"Complete: {index['complete']}; cache acceptance passed: {index['cache_acceptance_passed']}."]
    (root / "scorecard.md").write_text("\n".join(lines) + "\n")
    return index
