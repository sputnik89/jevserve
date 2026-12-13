"""Fresh labeled datasets and tokenizer-calibrated profiling inputs."""

import hashlib
import itertools
import random
from pathlib import Path

from backend.contract import canonical, model_input, write_json
from backend.model.nanojev import bundle_hash, load_upstream, pack_requests, release_lock, verify_bundle
from backend.workloads.io import freeze, load_workload


DATASETS = {
    "arc-easy": {"repo": "allenai/ai2_arc", "revision": "210d026faf9955653af8916fad021475a3f00453",
                 "config": "ARC-Easy", "license": "CC-BY-SA-4.0",
                 "splits": {"profile": "train", "dev": "validation", "eval": "test"}},
    "boolq": {"repo": "google/boolq", "revision": "35b264d03638db9f4ce671b711558bf7ff0f80d5",
              "config": "default", "license": "CC-BY-SA-3.0",
              "splits": {"profile": "train", "dev": "train", "eval": "validation"}},
}


def convert_example(task, split, index, row):
    if task == "arc-easy":
        source_id = str(row["id"])
        labels, texts = row["choices"]["label"], row["choices"]["text"]
        if len(labels) != len(texts):
            raise ValueError("ARC labels and texts differ in length")
        state = row["question"]
        question = {"id": "q0", "kind": "choice", "instructions": "Choose the correct answer to the science question.",
                    "candidates": [{"id": k, "text": v} for k, v in zip(labels, texts)]}
        gold = row["answerKey"]
    elif task == "boolq":
        source_id = str(index)
        if type(row["answer"]) is not bool:
            raise ValueError("BoolQ label must be Boolean")
        state = row["passage"]
        question = {"id": "q0", "kind": "boolean", "instructions": row["question"],
                    "candidates": [{"id": "false", "text": "The answer to the question is no."},
                                   {"id": "true", "text": "The answer to the question is yes."}]}
        gold = "true" if row["answer"] else "false"
    else:
        raise ValueError("Unsupported dataset: " + task)
    return {"id": f"{task}:{split}:{source_id}", "family": task,
            "states": [{"id": "s0", "text": state, "questions": [question]}],
            "gold": {"s0": {"q0": gold}},
            "metadata": {"source_id": source_id, "source_split": split,
                         "source_row_sha256": hashlib.sha256(canonical(row).encode()).hexdigest()}}


def partition_boolq(source_id):
    # Fixed independently of sampling seed, so different seeds cannot cross partitions.
    return int(hashlib.sha256(source_id.encode()).hexdigest(), 16) % 2


def prepare_tasks(out, tasks=("arc-easy", "boolq"), partition="eval", limit=64, seed=0):
    if limit < 1 or partition not in ("profile", "dev", "eval"):
        raise ValueError("Invalid dataset partition or sample limit")
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(DATASETS):
        raise ValueError("tasks must be distinct choices from arc-easy,boolq")
    if Path(out).exists():
        raise ValueError("Output directory already exists")
    from datasets import load_dataset
    selected, sources = [], {}
    for task in tasks:
        spec = DATASETS[task]
        split = spec["splits"][partition]
        dataset = load_dataset(spec["repo"], spec["config"], split=split, revision=spec["revision"], token=False)
        rows = [convert_example(task, split, i, dict(row)) for i, row in enumerate(dataset)]
        if task == "boolq" and partition != "eval":
            parity = 0 if partition == "profile" else 1
            rows = [r for r in rows if partition_boolq(r["id"]) == parity]
        if len(rows) < limit:
            raise ValueError(f"Requested {limit} {task} examples, only {len(rows)} available")
        rows.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
        selected.extend(rows[:limit])
        sources[task] = dict(spec, selected_split=split, available_in_partition=len(rows), selected=limit)
    random.Random(seed).shuffle(selected)
    return freeze(selected, out, {"kind": "pinned_public_datasets", "sources": sources,
                                 "partition": partition, "seed": seed, "limit_per_task": limit,
                                 "sampling": "SHA256(seed:source ID) ordering; then seeded mixed replay order",
                                 "boolq_partition": "train IDs: fixed SHA256 parity 0 profile / 1 dev; validation eval"})


def tokenizer_tools(checkpoint):
    hashes = verify_bundle(checkpoint, metadata_only=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(Path(checkpoint) / "tokenizer"),
                                              local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, load_upstream(checkpoint), bundle_hash(hashes, "tokenizer/")


def path_features(examples):
    paths = [p for ex in examples for p in ex["leaf_tokens"]]
    # Trie counts token-prefix occurrences, not unique token values.
    trie, unique = {}, 0
    for path in paths:
        node = trie
        for token in path:
            if token not in node:
                node[token] = {}
                unique += 1
            node = node[token]
    lengths = [len(p) for p in paths]
    total = sum(lengths)
    return {"question_count": len(examples), "encoded_path_count": len(paths),
            "candidate_counts": [len(ex["candidate_ids"]) for ex in examples],
            "path_lengths": lengths, "longest_path": max(lengths), "total_path_tokens": total,
            "unique_prefix_tree_tokens": unique, "sharing_ratio": total / unique,
            "sharing_feature_scope": "within-request structure only; not eligible cross-request reuse",
            "padding_tokens_if_all_paths_batched": len(paths) * max(lengths) - total}


def audit_workload(workload, checkpoint, out, max_length=None):
    if Path(out).exists():
        raise ValueError("Audit output already exists")
    rows, manifest = load_workload(workload)
    tokenizer, upstream, token_hash = tokenizer_tools(checkpoint)
    from backend.contract import read_json
    limit = read_json(Path(checkpoint) / "config.json")["max_length"] if max_length is None else max_length
    if type(limit) is not int or limit < 1:
        raise ValueError("max_length must be a positive integer")
    records = {}
    for row in rows:
        payload, _ = pack_requests([model_input(row)])
        examples = upstream.prepare_examples(payload, tokenizer, limit)
        records[row["id"]] = path_features(examples)
    result = {"workload_sha256": manifest["requests_sha256"], "tokenizer_sha256": token_hash,
              "source_revision": release_lock()["revision"], "max_length": limit, "requests": records,
              "boundary": "Per-request structures, before execution; metadata, not extra benchmark metrics"}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return result


def calibrated_text(tokenizer, words, target):
    # Build words until the actual wrapped state segment has the requested length.
    # Trying each intermediate word avoids assuming one word equals one token.
    for n in range(1, target * 2 + 1):
        text = " ".join(words[:n])
        size = len(tokenizer.encode(f"State:\n{text}\n", add_special_tokens=False))
        if size == target:
            return text
        if size > target + 8:
            break
    raise ValueError(f"Cannot construct exact {target}-token state prefix; no approximate size substituted")


def prepare_token_grid(out, checkpoint, lengths=(64, 512, 2048), questions=(1, 4, 16),
                       candidates=(2, 8, 32), samples=3, seed=0):
    if samples < 1 or not lengths or not questions or not candidates:
        raise ValueError("Empty/invalid synthetic grid")
    if any(n < 8 for n in lengths) or any(q < 1 for q in questions) or any(c < 2 or c > 255 for c in candidates):
        raise ValueError("Invalid synthetic shape")
    if Path(out).exists():
        raise ValueError("Output directory already exists")
    tokenizer, upstream, token_hash = tokenizer_tools(checkpoint)
    from backend.contract import read_json
    limit = read_json(Path(checkpoint) / "config.json")["max_length"]
    rng, rows = random.Random(seed), []
    vocab = "river mountain forest village stone water field road bridge tree".split()
    # Reuse the same state for different question/candidate shapes within a length/sample.
    texts = {(length, sample): calibrated_text(tokenizer, [rng.choice(vocab) for _ in range(length * 2)], length)
             for length in lengths for sample in range(samples)}
    for length, nq, nc, sample in itertools.product(lengths, questions, candidates, range(samples)):
        family = f"synthetic-t{length}-q{nq}-c{nc}"
        row = {"id": f"{family}-seed{seed}-{sample}", "family": family,
               "states": [{"id": "s0", "text": texts[length, sample],
                           "questions": [{"id": f"q{i}", "kind": "choice",
                                          "instructions": f"Select the best description for aspect {i}.",
                                          "candidates": [{"id": f"c{j}", "text": f"Description {j}: river"}
                                                         for j in range(nc)]} for i in range(nq)]}],
               "gold": None}
        payload, _ = pack_requests([model_input(row)])
        features = path_features(upstream.prepare_examples(payload, tokenizer, limit))
        row["metadata"] = {"state_prefix_tokens": length, "token_calibrated": True, "features": features,
                           "length_boundary": "State:\\n + state text + \\n, encoded as a separate upstream segment"}
        rows.append(row)
    return freeze(rows, out, {"kind": "token_calibrated_synthetic", "seed": seed, "samples_per_shape": samples,
                              "state_prefix_tokens": list(lengths), "questions": list(questions),
                              "candidates": list(candidates), "tokenizer_sha256": token_hash,
                              "source_revision": release_lock()["revision"], "max_length": limit})
