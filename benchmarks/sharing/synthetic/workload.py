"""Only state length varies; candidate suffix token IDs are audited exactly."""

import copy
import hashlib
import math
import random

from backend.contract import canonical, model_input, validate_request
from backend.model.nanojev import pack_requests


def validate_setup(config):
    required = {
        "experiment": "intra-request-state-length", "sharing_scope": "intra_request_only",
        "request_batch_size": 1, "states_per_request": 1, "questions_per_state": 1,
        "candidates_per_question": 4, "batch_questions": 1, "precision": "fp32", "tf32": False,
    }
    for key, value in required.items():
        if config.get(key) != value or type(config.get(key)) is not type(value):
            raise ValueError(f"This controlled experiment requires {key}={value!r}")
    lengths = config["state_tokens"]
    if (not lengths or any(type(n) is not int or n < 8 for n in lengths)
            or lengths != sorted(set(lengths))):
        raise ValueError("state_tokens must be distinct, increasing integers >= 8")
    for key in ("samples_per_length", "warmup_replays", "measured_replays"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if len(config["candidate_texts"]) != 4 or any(
            not isinstance(s, str) or not s.strip() for s in config["candidate_texts"]):
        raise ValueError("Exactly four nonempty candidate texts are required")
    if not isinstance(config["question"], str) or not config["question"].strip():
        raise ValueError("A fixed question is required")
    tolerance = config["absolute_probability_tolerance"]
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid probability tolerance")


def validate_shape(row, *, inference=False):
    if inference:
        if not isinstance(row, dict) or set(row) != {"id", "states"}:
            raise ValueError("Inference accepts only id and states; benchmark metadata is excluded")
        # family is required by the workload-file contract, but deliberately
        # removed by model_input(). This validation-only value never enters tokens.
        validate_request({"family": "intra-request-state-length", **row})
    else:
        validate_request(row)
    if len(row["states"]) != 1 or len(row["states"][0]["questions"]) != 1:
        raise ValueError("Require one state and one question per request")
    question = row["states"][0]["questions"][0]
    if question["kind"] != "choice" or len(question["candidates"]) != 4:
        raise ValueError("Require a choice question with four candidates")


def calibrated_state(tokenizer, words, target):
    """Find an exact wrapped length on a deterministic common word stream.

    Binary search only selects a word count. The returned text is re-encoded
    and must match exactly; no token truncation or approximate length is used.
    """
    def encode(count):
        text = " ".join(words[:count])
        return text, tokenizer.encode(f"State:\n{text}\n", add_special_tokens=False)

    lo, hi = 1, len(words)
    while lo <= hi:
        middle = (lo + hi) // 2
        text, ids = encode(middle)
        if len(ids) == target:
            return text
        if len(ids) < target:
            lo = middle + 1
        else:
            hi = middle - 1
    # Account for tokenizer boundary effects near the search point.
    for count in range(max(1, hi - 8), min(len(words), lo + 8) + 1):
        text, ids = encode(count)
        if len(ids) == target:
            return text
    raise ValueError(f"Cannot construct an exact {target}-token wrapped state")


def make_rows(config, tokenizer):
    validate_setup(config)
    vocab = "river mountain forest village stone water field road bridge tree".split()
    question = {"id": "q0", "kind": "choice", "instructions": config["question"],
                "candidates": [{"id": f"c{i}", "text": text}
                               for i, text in enumerate(config["candidate_texts"])]}
    rows = {length: [] for length in config["state_tokens"]}
    for sample in range(config["samples_per_length"]):
        rng = random.Random(f"{config['seed']}:{sample}")
        words = [rng.choice(vocab) for _ in range(max(rows) * 2)]
        for length in rows:
            row = {"id": f"s{length}-sample{sample}", "family": f"state-{length}",
                   "states": [{"id": "s0", "text": calibrated_state(tokenizer, words, length),
                               "questions": [copy.deepcopy(question)]}],
                   "gold": None, "metadata": {"state_tokens": length, "sample": sample}}
            validate_shape(row)
            rows[length].append(row)
    return rows


def audit_rows(rows_by_length, tokenizer, upstream, max_length):
    suffix_reference = None
    records = []
    for target, rows in sorted(rows_by_length.items()):
        for row in rows:
            validate_shape(row)
            state = row["states"][0]
            prefix = tokenizer.encode(f"State:\n{state['text']}\n", add_special_tokens=False)
            if len(prefix) != target:
                raise ValueError("State token length does not match the declared cell")
            payload, _ = pack_requests([model_input(row)])
            examples = upstream.prepare_examples(payload, tokenizer, max_length)
            paths = examples[0]["leaf_tokens"]
            if len(examples) != 1 or len(paths) != 4 or any(p[:target] != prefix for p in paths):
                raise ValueError("Unexpected question/candidate path structure")
            suffixes = [p[target:] for p in paths]
            if suffix_reference is None:
                suffix_reference = suffixes
            if suffixes != suffix_reference:
                raise ValueError("Question/candidate suffix token IDs changed between requests")
            records.append({"request_id": row["id"], "sample": row["metadata"]["sample"],
                            "state_tokens": target, "candidate_paths": 4,
                            "suffix_tokens": list(map(len, suffixes)),
                            "path_tokens": list(map(len, paths)),
                            "padding_tokens": 4 * max(map(len, paths)) - sum(map(len, paths))})
    return {"passed": True, "sharing_scope": "intra_request_only", "requests": records,
            "suffix_token_ids": suffix_reference,
            "suffix_sha256": hashlib.sha256(canonical(suffix_reference).encode()).hexdigest(),
            "state_length_boundary": "tokenizer.encode('State:\\n' + text + '\\n')",
            "accuracy": "N/A: synthetic, unlabeled execution workload"}
