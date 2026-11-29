"""Strict request/response contract. Gold answers never enter executor inputs."""

import copy
import hashlib
import json
import math
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def loads(text):
    def invalid(value):
        raise ValueError("Non-finite JSON value: " + value)
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=invalid)


def read_json(path):
    return loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(where + " must be a nonempty string")


def _keys(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value):
        raise ValueError("Missing required object fields: " + str(required))
    if set(value) - set(required) - set(optional):
        raise ValueError("Unexpected fields: " + str(set(value) - set(required) - set(optional)))


def _items(value, where):
    if not isinstance(value, list) or not value:
        raise ValueError(where + " must be a nonempty list")
    seen = set()
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(where + " entries must be objects")
        _text(item.get("id"), where + " id")
        if item["id"] in seen:
            raise ValueError("Duplicate " + where + " id: " + item["id"])
        seen.add(item["id"])
    return value


def validate_request(row):
    _keys(row, ("id", "family", "states"), ("gold", "metadata"))
    _text(row["id"], "request id")
    _text(row["family"], "family")
    expected = {}
    for state in _items(row["states"], "states"):
        _keys(state, ("id", "text", "questions"))
        _text(state["text"], "state text")
        expected[state["id"]] = {}
        for q in _items(state["questions"], "questions"):
            _keys(q, ("id", "kind", "instructions", "candidates"))
            if q["kind"] not in ("choice", "boolean"):
                raise ValueError("Only choice and boolean are supported in contract v1")
            _text(q["instructions"], "instructions")
            candidates = _items(q["candidates"], "candidates")
            if len(candidates) < 2:
                raise ValueError("At least two answer candidates required")
            for c in candidates:
                _keys(c, ("id", "text"))
                _text(c["text"], "candidate text")
            keys = [c["id"] for c in candidates]
            if q["kind"] == "boolean" and keys != ["false", "true"]:
                raise ValueError("Boolean candidates must be ordered false, true")
            expected[state["id"]][q["id"]] = keys
    if row.get("gold") is not None:
        gold = row["gold"]
        if not isinstance(gold, dict) or set(gold) != set(expected):
            raise ValueError("Gold must label every state or be null")
        for sid, questions in expected.items():
            if not isinstance(gold[sid], dict) or set(gold[sid]) != set(questions):
                raise ValueError("Partial gold labels are not supported")
            for qid, keys in questions.items():
                if gold[sid][qid] not in keys:
                    raise ValueError("Gold answer is not a candidate")
    canonical(row)  # Reject non-JSON data, including NaN in metadata.


def model_input(row):
    """Whitelist fields: no gold, dataset identity, or generator metadata."""
    return copy.deepcopy({"id": row["id"], "states": row["states"]})


def validate_response(request, response):
    """Return decoded answers; all candidates must have a valid probability."""
    expected_states = {s["id"] for s in request["states"]}
    if not isinstance(response, dict) or set(response) != expected_states:
        raise ValueError("Response state IDs do not match request")
    decoded = {}
    for s in request["states"]:
        sid = s["id"]
        answers = response[sid]
        if not isinstance(answers, dict) or set(answers) != {q["id"] for q in s["questions"]}:
            raise ValueError("Response question IDs do not match request")
        decoded[sid] = {}
        for q in s["questions"]:
            probs = answers[q["id"]]
            keys = [c["id"] for c in q["candidates"]]
            if not isinstance(probs, dict) or set(probs) != set(keys):
                raise ValueError("Response candidate IDs do not match request")
            if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
                   for p in probs.values()):
                raise ValueError("Invalid probability")
            if abs(math.fsum(probs.values()) - 1.0) > 1e-5:
                raise ValueError("Probabilities must sum to one")
            if q["kind"] == "boolean":
                selected = "true" if probs["true"] >= 0.5 else "false"
            else:
                selected = max(keys, key=lambda key: probs[key])
            decoded[sid][q["id"]] = selected
    return decoded
