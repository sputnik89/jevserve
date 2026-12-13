"""Immutable local workload preparation; no dependency on old task registries."""

import itertools
import random
from collections import Counter
from pathlib import Path

from backend.contract import canonical, digest, loads, read_json, validate_request, write_json


def freeze(rows, out, provenance):
    rows = list(rows)
    if not rows:
        raise ValueError("Empty workloads are not allowed")
    seen = set()
    for row in rows:
        validate_request(row)
        if row["id"] in seen:
            raise ValueError("Duplicate request ID: " + row["id"])
        seen.add(row["id"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    data = out / "requests.jsonl"
    data.write_text("".join(canonical(row) + "\n" for row in rows))
    manifest = {
        "schema_version": 1, "request_count": len(rows),
        "labeled_request_count": sum(row.get("gold") is not None for row in rows),
        "families": dict(Counter(row["family"] for row in rows)),
        "requests_sha256": digest(data), "provenance": provenance,
        "decoding": {"choice": "argmax; ties follow candidate input order", "boolean_threshold": 0.5},
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def import_jsonl(source, out, provenance):
    source = Path(source)
    rows = [loads(line) for line in source.read_text().splitlines() if line.strip()]
    return freeze(rows, out, {"kind": "local_import", "source_sha256": digest(source),
                              "user_provenance": provenance})


def load_workload(directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest version")
    if digest(directory / "requests.jsonl") != manifest["requests_sha256"]:
        raise ValueError("Frozen workload hash mismatch")
    rows = [loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
    if not rows or len(rows) != manifest["request_count"]:
        raise ValueError("Manifest request count mismatch")
    seen = set()
    for row in rows:
        validate_request(row)
        if row["id"] in seen:
            raise ValueError("Duplicate request ID")
        seen.add(row["id"])
    if sum(r.get("gold") is not None for r in rows) != manifest["labeled_request_count"]:
        raise ValueError("Manifest label count mismatch")
    if dict(Counter(r["family"] for r in rows)) != manifest["families"]:
        raise ValueError("Manifest families mismatch")
    return rows, manifest


def synthetic_rows(state_words=(64, 512, 2048), questions=(1, 4, 16),
                   candidates=(2, 8, 32), samples=3, seed=0):
    """Text-shape fixtures, NOT verified model-token lengths or accuracy data."""
    vocab = "river mountain forest village stone water field road bridge tree".split()
    rng = random.Random(seed)
    for words, nq, nc in itertools.product(state_words, questions, candidates):
        if words < 1 or nq < 1 or nc < 2:
            raise ValueError("Invalid synthetic shape")
        for sample in range(samples):
            family = f"synthetic-w{words}-q{nq}-c{nc}"
            yield {
                "id": f"{family}-seed{seed}-{sample}", "family": family,
                "states": [{"id": "s0", "text": " ".join(rng.choice(vocab) for _ in range(words)),
                            "questions": [{"id": f"q{i}", "kind": "choice",
                                           "instructions": f"Select the best matching description for aspect {i}.",
                                           "candidates": [{"id": f"c{j}", "text": f"Description {j}: {rng.choice(vocab)}"}
                                                          for j in range(nc)]} for i in range(nq)]}],
                "gold": None, "metadata": {"length_unit": "whitespace_words", "token_calibrated": False,
                                            "seed": seed, "sample": sample},
            }
