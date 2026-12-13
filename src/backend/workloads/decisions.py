"""Freeze long chronological Choice windows from the pinned Jev Decisions test split."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from itertools import repeat

from backend.contract import canonical, digest, read_json
from backend.model.nanojev import bundle_hash, verify_bundle
from backend.workloads.io import freeze

DATASET = "samatv256/jev-decisions-v1"
REVISION = "c12aadf1f01c72616bfab0b02480e21806397669"
SHARD = "data/test/test-00000-of-00001.parquet"
SHA256 = "28977886b75a6e6c6fc861ca34f959a7de9e9b56047f77c2569cd175521121c5"
QUESTION = "Which tool should be called next?"


def trajectory(row):
    p = row["provenance"]
    return tuple(p[k] for k in ("dataset_id", "dataset_revision", "source_config", "raw_split", "trajectory_id"))


def exclusion(row):
    if row["training_split"] != "test":
        raise ValueError("Unexpected split in pinned test shard")
    if row["decision_type"] != "tool_choice" or not row["training"]["choice_eligible"]:
        return "ineligible"
    ids = [c["id"] for c in row["candidates"]]
    if not 2 <= len(ids) <= 255 or len(set(ids)) != len(ids) or any(not i for i in ids):
        return "candidate_set"
    gold = (row["target"] or {}).get("candidate_id")
    if gold not in ids or any(t["candidate_id"] != gold for t in row["ordered_targets"]):
        return "ambiguous_target"
    return None


def render(row):
    state = row["state"]
    text = canonical({"system": state["system"], "environment": state["environment_json"],
                      "history": state["history"]})
    instruction = ((state["user_goal"] or "").strip() + "\n" + QUESTION).strip()
    candidates = [{"id": c["id"], "text": canonical({k: c[k] for k in ("name", "description", "parameters_json")})}
                  for c in row["candidates"]]
    return {"id": row["id"], "family": row["source"],
            "states": [{"id": "s0", "text": text, "questions": [{"id": "q0", "kind": "choice",
                        "instructions": instruction, "candidates": candidates}]}],
            "gold": {"s0": {"q0": row["target"]["candidate_id"]}},
            "metadata": {"source_provenance": row["provenance"], "content_hash": row["content_hash"]}}


def path_lengths(record, length, tokenizer):
    state, = record["states"]
    q, = state["questions"]
    prefix = len(tokenizer.encode(f"State:\n{state['text']}\n", add_special_tokens=False).ids)
    prefix += length(f"Question type: choice\nQuestion:\n{q['instructions']}\n")
    return [prefix + length(f"Candidate:\n{c['id']}: {c['text']}\nDecision:") + 1 for c in q["candidates"]]


def select_windows(groups, count=25):
    best = []
    for entries in groups.values():
        entries.sort()
        windows = []
        for i in range(len(entries) - 3):
            window = entries[i:i + 4]
            if any(length == 0 for _, _, _, length in window):
                continue
            if any(b[1] != a[1] + 1 for a, b in zip(window, window[1:])):
                continue
            windows.append((-sum(e[3] for e in window), tuple(e[2] for e in window)))
        if windows:
            best.append(min(windows))
    if len(best) < count:
        raise ValueError(f"Only {len(best)} trajectories have four consecutive qualifying decisions; need {count}")
    return [ids for _, ids in sorted(best)[:count]]


@lru_cache(maxsize=1)
def scanner(shard, checkpoint):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer/tokenizer.json"))

    @lru_cache(maxsize=2048)
    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return pq.ParquetFile(shard), tokenizer, length


def scan_block(block, shard, checkpoint, limit):
    file, tokenizer, length = scanner(shard, checkpoint)
    entries, counts = [], Counter()
    for group in block:
        for batch in file.iter_batches(row_groups=[group], batch_size=32, use_threads=False):
            for row in batch.to_pylist():
                reason = exclusion(row)
                longest = 0
                if reason is None:
                    longest = max(path_lengths(render(row), length, tokenizer))
                    if longest > limit:
                        reason, longest = "overlength", 0
                counts[reason or "eligible"] += 1
                p = row["provenance"]
                entries.append((trajectory(row), p["step_index"], p["decision_ordinal"], row["id"], longest, group))
    return entries, counts


def prepare_decisions(out, checkpoint, shard=None, workers=1):
    import pyarrow.parquet as pq

    hashes = verify_bundle(checkpoint, metadata_only=True)
    if shard is None:
        from huggingface_hub import hf_hub_download
        shard = hf_hub_download(DATASET, SHARD, revision=REVISION, repo_type="dataset")
    if digest(shard) != SHA256:
        raise ValueError("Pinned test shard hash mismatch")
    checkpoint = Path(checkpoint)
    limit = read_json(checkpoint / "config.json")["max_length"]
    num_groups = pq.read_metadata(shard).num_row_groups
    blocks = [range(i, min(i + 32, num_groups)) for i in range(0, num_groups, 32)]
    counts, groups, locations = Counter(), defaultdict(list), {}
    scanned = 0
    with ProcessPoolExecutor(workers) as pool:
        for entries, subtotal in pool.map(scan_block, blocks, repeat(shard), repeat(checkpoint), repeat(limit)):
            counts.update(subtotal)
            for key, step, ordinal, rid, longest, group in entries:
                groups[key].append((step, ordinal, rid, longest))
                locations[rid] = group
            if (scanned + len(entries)) // 10000 != scanned // 10000:
                print(f"Scanned {scanned + len(entries)} decisions", flush=True)
            scanned += len(entries)
    windows = select_windows(groups)
    selected = {rid for window in windows for rid in window}
    file, tokenizer, length = scanner(shard, checkpoint)
    records = {}
    for batch in file.iter_batches(row_groups=sorted({locations[rid] for rid in selected}), batch_size=32):
        records.update((row["id"], render(row)) for row in batch.to_pylist() if row["id"] in selected)
    ordered = []
    for window in windows:
        for step, rid in enumerate(window):
            record = records[rid]
            record["metadata"]["path_lengths"] = path_lengths(record, length, tokenizer)
            record["metadata"].update(episode_id=window[0], step=step, episode_steps=len(window))
            ordered.append(record)
    manifest = freeze(ordered, out, {"dataset": DATASET, "revision": REVISION, "config": "default",
        "split": "test", "shard_sha256": SHA256, "license": "CC-BY-4.0", "publisher": "samatv256",
        "upstream_developer": "NVIDIA", "source_licenses": f"https://huggingface.co/datasets/{DATASET}/blob/{REVISION}/SOURCE_LICENSES.md",
        "render_version": 1, "max_length": limit, "tokenizer_sha256": bundle_hash(hashes, "tokenizer/"),
        "selection": "Top 25 trajectories by best four consecutive eligible decisions' sum of longest path lengths, then ascending ordered IDs",
        "counts": counts, "windows": windows})
    return manifest
