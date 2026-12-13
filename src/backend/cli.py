"""CLI for preparation, replay, isolated configuration sweeps, and validation."""

import argparse
import itertools
import math
import random
import subprocess
import sys
from pathlib import Path

from backend.contract import digest, read_json, write_json
from backend.paths import checkpoint_dir
from backend.utils.memory import GIB
from backend.runner import run
from backend.workloads.io import freeze, import_jsonl, synthetic_rows


def integers(text):
    values = [int(v) for v in text.split(",")]
    if not values or any(v <= 0 for v in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Expected distinct positive comma-separated integers")
    return values


def gib(text):
    n = float(text)
    if not math.isfinite(n) or n <= 0 or n * GIB < 1:
        raise argparse.ArgumentTypeError("Memory budget must be finite and positive")
    return int(n * GIB)


def verify(candidate, reference, out, atol):
    from backend.attention.sharing import validate_sharing_identity
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    candidate, reference, out = Path(candidate), Path(reference), Path(out)
    if out.exists():
        raise ValueError("Verification output already exists")
    cs, rs = (read_json(p / "summary.json") for p in (candidate, reference))
    if candidate.resolve() == reference.resolve():
        raise ValueError("Reference and candidate must be different runs")
    if cs["workload_sha256"] != rs["workload_sha256"]:
        raise ValueError("Cannot compare different frozen requests or labels")
    for key in ("checkpoint_sha256", "tokenizer_sha256", "precision", "demo_only"):
        if cs["executor"].get(key) != rs["executor"].get(key):
            raise ValueError("Executor identity mismatch: " + key)
    for directory, summary in ((candidate, cs), (reference, rs)):
        validate_sharing_identity(summary["executor"])
        if (summary["executor"].get("prefix_sharing") and not summary["executor"]["demo_only"]
                and summary["validation"].get("cross_request_sharing_checked") is not True):
            raise ValueError("Prefix run lacks cross-request provenance acceptance")
        if summary["executor"].get("prefix_sharing") and not summary["executor"]["demo_only"]:
            checked = summary["validation"].get("sharing_replay_sha256", {})
            expected_files = {f"replay-{i:03d}.json" for i in range(summary["replay_count"])}
            if set(checked) != expected_files or any(digest(directory / name) != checked[name] for name in checked):
                raise ValueError("Prefix replay changed after cross-request provenance validation")
        if not summary["validation"]["complete"]:
            raise ValueError("Equivalence requires complete runs")
        if not summary["validation"]["repeat_decisions_stable"]:
            raise ValueError("Equivalence requires stable decoded answers across repetitions")
    expected = read_json(reference / "replay-000.json")["records"]
    failures = []
    for index in range(cs["replay_count"]):
        records = read_json(candidate / f"replay-{index:03d}.json")["records"]
        if set(records) != set(expected):
            raise ValueError("Request IDs differ between runs")
        for rid, row in records.items():
            target = expected[rid]
            if row["decoded"] != target["decoded"]:
                failures.append({"replay": index, "request_id": rid, "reason": "answer_changed"})
            if row["response"] is None or target["response"] is None:
                raise ValueError("Missing response in supposedly complete run")
            for sid, questions in target["response"].items():
                for qid, probs in questions.items():
                    actual = row["response"][sid][qid]
                    if set(actual) != set(probs) or any(abs(actual[c] - p) > atol for c, p in probs.items()):
                        failures.append({"replay": index, "request_id": rid, "state_id": sid,
                                         "question_id": qid, "reason": "distribution_changed"})
    report = {"passed": not failures, "absolute_tolerance": atol,
              "rule": "All candidates within tolerance AND decoded answers identical",
              "reference_run_sha256": digest(reference / "run.json"),
              "candidate_run_sha256": digest(candidate / "run.json"),
              "reference_response_sha256": digest(reference / "replay-000.json"),
              "candidate_response_sha256": {f"replay-{i:03d}.json": digest(candidate / f"replay-{i:03d}.json")
                                            for i in range(cs["replay_count"])},
              "failures": failures, "note": "Acceptance test only, not a fourth benchmark metric."}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    return report


def sweep(args):
    if args.device == "cpu" and args.budgets_gib:
        raise ValueError("CPU demos cannot run a GPU memory-budget sweep")
    budgets = [gib(v) for v in args.budgets_gib.split(",")] if args.budgets_gib else [None]
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    combinations = list(itertools.product(args.batch_sizes, budgets))
    random.Random(args.seed).shuffle(combinations)
    index = {"seed": args.seed, "selection": "No best configuration automatically selected; tune on development only", "runs": []}
    for number, (batch_size, budget) in enumerate(combinations):
        out = root / f"config-{number:03d}"
        cmd = [sys.executable, "-m", "backend", "run", "--workload", str(Path(args.workload).resolve()),
               "--out", str(out), "--executor", args.executor, "--device", args.device,
               "--batch-size", str(batch_size), "--warmup", str(args.warmup), "--repeats", str(args.repeats)]
        if args.executor_config:
            cmd.extend(["--executor-config", str(Path(args.executor_config).resolve())])
        if budget is not None:
            cmd.extend(["--budget-gib", str(budget / GIB)])
        # A new process per configuration prevents allocator/pool contamination.
        result = subprocess.run(cmd, cwd=Path.cwd(), capture_output=True, text=True)
        (root / f"config-{number:03d}.log").write_text(result.stdout + result.stderr)
        row = {"directory": out.name, "batch_size": batch_size, "budget_bytes": budget,
               "exit_code": result.returncode}
        if (out / "summary.json").exists():
            summary = read_json(out / "summary.json")
            row["metrics"] = summary["metrics"]
            row["validation"] = summary["validation"]
        else:
            row["metrics"] = None
        index["runs"].append(row)
        write_json(root / "sweep.json", index)
        print(f"{out.name}: batch={batch_size}, exit={result.returncode}", flush=True)
    return 0 if all(r["exit_code"] == 0 for r in index["runs"]) else 2


def parser():
    p = argparse.ArgumentParser(description="Fresh JevServe benchmark: throughput, GPU memory, request accuracy")
    sub = p.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download-model", help="Download and hash-verify the pinned NanoJev inference bundle")
    download.add_argument("--out", default=str(checkpoint_dir()))
    download.add_argument("--metadata-only", action="store_true", help="Tokenizer/source only; cannot run inference")
    gpu = sub.add_parser("check-gpu", help="Execute CUDA/Qwen3 kernels and check optional NVML support")
    gpu.add_argument("--device", default="cuda:0")
    gpu.add_argument("--out")
    tasks = sub.add_parser("tasks", help="Freeze fresh labeled ARC-Easy / BoolQ examples from pinned sources")
    tasks.add_argument("--tasks", default="arc-easy,boolq")
    tasks.add_argument("--partition", choices=["profile", "dev", "eval"], default="eval")
    tasks.add_argument("--limit", type=int, default=64, help="Requests per dataset")
    tasks.add_argument("--seed", type=int, default=0)
    tasks.add_argument("--out", required=True)
    decisions = sub.add_parser("prepare-jev-decisions", help="Freeze the longest eligible Jev Decisions windows")
    decisions.add_argument("--checkpoint", default=str(checkpoint_dir()))
    decisions.add_argument("--workers", type=int, default=1, help="Parallel CPU shard scanners")
    decisions.add_argument("--shard", help="Local copy of the pinned test parquet")
    decisions.add_argument("--out", required=True)
    tokens = sub.add_parser("token-grid", help="Freeze synthetic requests calibrated with the pinned tokenizer")
    tokens.add_argument("--checkpoint", default=str(checkpoint_dir()))
    tokens.add_argument("--state-tokens", type=integers, default=[64, 512, 2048])
    tokens.add_argument("--questions", type=integers, default=[1, 4, 16])
    tokens.add_argument("--candidates", type=integers, default=[2, 8, 32])
    tokens.add_argument("--samples", type=int, default=3)
    tokens.add_argument("--seed", type=int, default=0)
    tokens.add_argument("--out", required=True)
    audit = sub.add_parser("audit", help="Validate encoded path lengths before loading the model")
    audit.add_argument("--workload", required=True)
    audit.add_argument("--checkpoint", default=str(checkpoint_dir()))
    audit.add_argument("--max-length", type=int)
    audit.add_argument("--out", required=True)
    prepare = sub.add_parser("prepare", help="Freeze a new labeled/unlabeled JSONL workload")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--provenance", required=True, help="JSON file documenting source, split, license, selection")
    prepare.add_argument("--out", required=True)
    synth = sub.add_parser("synthetic", help="Create deterministic UNLABELED text-shape fixtures")
    synth.add_argument("--state-words", type=integers, default=[64, 512, 2048])
    synth.add_argument("--questions", type=integers, default=[1, 4, 16])
    synth.add_argument("--candidates", type=integers, default=[2, 8, 32])
    synth.add_argument("--samples", type=int, default=3)
    synth.add_argument("--seed", type=int, default=0)
    synth.add_argument("--out", required=True)
    evolving = sub.add_parser("evolving", help="Freeze labeled evolving states across five domains")
    evolving.add_argument("--domains", default="key-value,inventory,workflow,sensors,documents")
    evolving.add_argument("--representations", default="snapshot")
    evolving.add_argument("--edit-regions", default="front,middle,end")
    evolving.add_argument("--records", type=int, default=32, help="Initial entities per state; not token count")
    evolving.add_argument("--steps", type=int, default=12, help="Reads per trajectory, including initial read")
    evolving.add_argument("--episodes", type=int, default=2, help="Episodes per domain/representation/region")
    evolving.add_argument("--seed", type=int, default=0)
    evolving.add_argument("--partition", choices=["profile", "dev", "eval"], default="dev")
    evolving.add_argument("--detailed-instructions", action="store_true")
    evolving.add_argument("--reads-per-write", type=int, default=2, help="Reads between write bursts")
    evolving.add_argument("--writes-per-update", type=int, default=1, help="Writes in each burst")
    evolving.add_argument("--query-count", type=int, default=1)
    evolving.add_argument("--query-switch-every", type=int, default=0, help="0 keeps one fixed query; otherwise cycle queries")
    evolving.add_argument("--out", required=True)
    order_audit = sub.add_parser("ordering-audit", help="Validate both prompt orders with the pinned tokenizer")
    order_audit.add_argument("--workload", required=True)
    order_audit.add_argument("--checkpoint", default=str(checkpoint_dir()))
    order_audit.add_argument("--max-length", type=int)
    order_audit.add_argument("--out", required=True)
    experiment = sub.add_parser("ordering-experiment", help="Four conditions: both orders with independent/prefix execution")
    experiment.add_argument("--workload", required=True)
    experiment.add_argument("--out", required=True)
    experiment.add_argument("--executor-config", help="Base NanoJev config; omit prompt_order")
    experiment.add_argument("--device", default="cuda:0")
    experiment.add_argument("--batch-size", type=int, default=1)
    experiment.add_argument("--warmup", type=int, default=1)
    experiment.add_argument("--repeats", type=int, default=5)
    experiment.add_argument("--seed", type=int, default=0, help="Seed for order of strategy runs")
    experiment.add_argument("--by-family", action="store_true", help="Separate paired runs per domain/representation/region")
    experiment.add_argument("--demo", action="store_true", help="CPU plumbing fixture; not model performance or accuracy evidence")
    experiment.add_argument("--cache-tokens", type=int, default=4096,
                            help="Total retained KV token slots across previous-request paths; duplicates count")
    experiment.add_argument("--atol", type=float, default=1e-5, help="Same-order cache equivalence tolerance")
    comparison = sub.add_parser("compare-experiment", help="Recheck a four-condition trajectory experiment")
    comparison.add_argument("--workload", required=True)
    comparison.add_argument("--group", required=True)
    comparison.add_argument("--atol", type=float, default=1e-5)
    comparison.add_argument("--out", required=True)
    for name in ("run", "sweep"):
        r = sub.add_parser(name)
        r.add_argument("--workload", required=True)
        r.add_argument("--out", required=True)
        r.add_argument("--executor", required=True, help="module:factory; demo: backend.executors:demo")
        r.add_argument("--executor-config", help="JSON config with freshly verified model/checkpoint settings")
        r.add_argument("--device", default="cuda:0", help="cuda:N or explicit cpu for local demo")
        r.add_argument("--warmup", type=int, default=1, help="Full workload warm-up replays")
        r.add_argument("--repeats", type=int, default=5)
        if name == "run":
            r.add_argument("--batch-size", type=int, default=1)
            r.add_argument("--budget-gib", type=gib)
            r.add_argument("--episode-stream", action="store_true", help="Preserve eligible KV only within validated trajectories")
        else:
            r.add_argument("--batch-sizes", type=integers, default=[1, 2, 4, 8])
            r.add_argument("--budgets-gib", help="Comma-separated allocator budgets; CUDA only")
            r.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("verify", help="Compare saved distributions against a reference run")
    v.add_argument("--candidate", required=True)
    v.add_argument("--reference", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--atol", type=float, required=True, help="Choose tolerance on development data before testing")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "download-model":
            from backend.model.nanojev import download_model
            print(download_model(args.out, args.metadata_only))
        elif args.command == "check-gpu":
            from backend.utils.gpu import check_gpu
            if args.out and Path(args.out).exists():
                raise ValueError("Preflight output already exists")
            result = check_gpu(args.device)
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                write_json(args.out, result)
            print(result)
        elif args.command == "prepare-jev-decisions":
            from backend.workloads.decisions import prepare_decisions
            result = prepare_decisions(args.out, args.checkpoint, args.shard, args.workers)
            print(f"Frozen {result['request_count']} decisions")
        elif args.command == "tasks":
            from backend.workloads.public import prepare_tasks
            result = prepare_tasks(args.out, args.tasks.split(","), args.partition, args.limit, args.seed)
            print(f"Frozen {result['request_count']} labeled requests in {args.out}")
        elif args.command == "token-grid":
            from backend.workloads.public import prepare_token_grid
            result = prepare_token_grid(args.out, args.checkpoint, args.state_tokens, args.questions,
                                        args.candidates, args.samples, args.seed)
            print(f"Frozen {result['request_count']} token-calibrated unlabeled requests in {args.out}")
        elif args.command == "audit":
            from backend.workloads.public import audit_workload
            result = audit_workload(args.workload, args.checkpoint, args.out, args.max_length)
            print(f"Validated encoded paths for {len(result['requests'])} requests")
        elif args.command == "prepare":
            manifest = import_jsonl(args.input, args.out, read_json(args.provenance))
            print(f"Frozen {manifest['request_count']} requests in {args.out}")
        elif args.command == "synthetic":
            if args.samples < 1:
                raise ValueError("samples must be positive")
            manifest = freeze(synthetic_rows(args.state_words, args.questions, args.candidates, args.samples, args.seed),
                              args.out, {"kind": "synthetic", "seed": args.seed, "samples_per_shape": args.samples,
                                         "state_words": args.state_words, "questions": args.questions,
                                         "candidates": args.candidates, "token_calibrated": False})
            print(f"Frozen {manifest['request_count']} unlabeled requests; lengths are WORDS, not model tokens")
        elif args.command == "evolving":
            from backend.workloads.evolving import prepare_evolving
            manifest = prepare_evolving(args.out, domains=args.domains.split(","),
                                        representations=args.representations.split(","), regions=args.edit_regions.split(","),
                                        records=args.records, steps=args.steps, episodes=args.episodes, seed=args.seed,
                                        partition=args.partition, detailed=args.detailed_instructions,
                                        reads_per_write=args.reads_per_write, writes_per_update=args.writes_per_update,
                                        query_count=args.query_count, query_switch_every=args.query_switch_every)
            print(f"Frozen {manifest['request_count']} labeled reads in chronological read/write trajectories")
        elif args.command == "ordering-audit":
            from backend.ordering_experiment import audit_ordering
            result = audit_ordering(args.workload, args.checkpoint, args.out, args.max_length)
            print(f"Validated both prompt orders for {len(result['requests'])} requests")
        elif args.command == "ordering-experiment":
            from backend.ordering_experiment import run_experiment
            result = run_experiment(args.workload, args.out,
                                    read_json(args.executor_config) if args.executor_config else None,
                                    args.device, args.batch_size, args.warmup, args.repeats, args.seed, args.by_family, args.demo,
                                    args.cache_tokens, args.atol)
            print(Path(args.out, "scorecard.md").read_text())
            return 0 if result["complete"] and result["cache_acceptance_passed"] else 2
        elif args.command == "compare-experiment":
            from backend.ordering_experiment import compare_matrix
            report = compare_matrix(args.workload, args.group, args.out, args.atol)
            print(report["accuracy_by_group"]["all"])
            return 0 if report["cache_acceptance_passed"] else 2
        elif args.command == "run":
            summary = run(args.workload, args.out, args.executor,
                          read_json(args.executor_config) if args.executor_config else {}, args.device,
                          args.batch_size, args.warmup, args.repeats, args.budget_gib, episode_stream=args.episode_stream)
            print(Path(args.out, "scorecard.md").read_text())
            if not summary["validation"]["complete"] or summary["validation"]["budget_satisfied"] is False:
                return 2
        elif args.command == "sweep":
            return sweep(args)
        elif args.command == "verify":
            report = verify(args.candidate, args.reference, args.out, args.atol)
            print("PASS" if report["passed"] else "FAIL")
            return 0 if report["passed"] else 2
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, AttributeError, KeyError, TypeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
