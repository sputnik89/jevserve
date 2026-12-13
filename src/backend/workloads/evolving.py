"""Deterministic read/write trajectories with independently computed labels.

Writes update a reference world. Every read includes its complete current state;
operation logs, prior gold, episode boundaries, and labels are metadata only.
"""

import copy
import hashlib
import itertools
import random

from backend.contract import canonical
from backend.workloads.io import freeze

DOMAINS = ("key-value", "inventory", "workflow", "sensors", "documents")
REPRESENTATIONS = ("snapshot", "history")
REGIONS = ("front", "middle", "end")
VALUES = {"key-value": ("amber", "blue", "green", "violet"),
          "inventory": ((12, 2), (12, 8), (5, 0), (20, 4)),
          "workflow": (("passed", "approved"), ("failed", "approved"), ("passed", "pending"), ("failed", "pending")),
          "sensors": (12, 18, 26, 34), "documents": ("Berlin", "Oslo", "Lima", "Kyoto")}


def entity_id(domain, index):
    prefix = {"key-value": "key", "inventory": "sku", "workflow": "job", "sensors": "sensor", "documents": "expedition"}
    return f"{prefix[domain]}-{index:04d}"


def statement(domain, entity, value):
    if domain == "key-value":
        return f"{entity} = {value}"
    if domain == "inventory":
        return f"Item {entity}: stock {value[0]} units; reserved {value[1]} units."
    if domain == "workflow":
        return f"Task {entity}: tests {value[0]}; review {value[1]}."
    if domain == "sensors":
        return f"Sensor {entity} reports {value} degrees Celsius."
    return f"The delivery city for {entity} is {value}."


def answer(domain, value):
    if domain == "inventory":
        return str(value[0] - value[1] >= 6).lower()
    if domain == "workflow":
        return str(value[0] == "passed" and value[1] == "approved").lower()
    if domain == "sensors":
        return str(value >= 25).lower()
    return str(value)


def question(domain, target, rng, detailed, qid="q0"):
    instructions = {
        "key-value": f"What is the current value of {target}?",
        "inventory": f"Can item {target} fulfill an order for 6 units? Available quantity equals stock minus reserved units.",
        "workflow": f"Is task {target} ready to deploy? It is ready exactly when its tests have passed and its review is approved.",
        "sensors": f"Is the latest temperature reported by {target} at least 25 degrees Celsius?",
        "documents": f"According to the current document, what is the delivery city for {target}?",
    }[domain]
    instructions += " If multiple statements describe the same entity, use the last statement about that entity."
    if detailed:
        instructions += (" Read the supplied state carefully and locate the exact named entity. "
                         "Other entities provide background and must not determine this answer. "
                         "Statements are listed in chronological order when revisions are present. "
                         "A newer statement replaces the earlier value for that entity. "
                         "Answer using only the supplied information and the listed candidates.")
    if domain in ("inventory", "workflow", "sensors"):
        candidates = [{"id": "false", "text": "The condition in the question is false."},
                      {"id": "true", "text": "The condition in the question is true."}]
        kind = "boolean"
    else:
        values = list(VALUES[domain])
        rng.shuffle(values)
        candidates = [{"id": str(v), "text": str(v)} for v in values]
        kind = "choice"
    return {"id": qid, "kind": kind, "instructions": instructions, "candidates": candidates}


def evolving_rows(domains=DOMAINS, representations=("snapshot",), regions=REGIONS,
                  records=32, steps=12, episodes=2, seed=0, partition="dev", detailed=False,
                  reads_per_write=2, writes_per_update=1, query_count=1, query_switch_every=0):
    for chosen, allowed, name in ((domains, DOMAINS, "domains"), (representations, REPRESENTATIONS, "representations"),
                                  (regions, REGIONS, "edit regions")):
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(allowed):
            raise ValueError("Invalid or duplicate " + name)
    integers = (records, steps, episodes, seed, reads_per_write, writes_per_update, query_count, query_switch_every)
    if any(type(v) is not int for v in integers):
        raise ValueError("Trajectory dimensions and seed must be integers")
    if records < 6 or steps < 2 or episodes < 1 or reads_per_write < 1 or writes_per_update < 1:
        raise ValueError("Require records >= 6, reads >= 2, episodes/read-write intervals >= 1")
    if query_count < 1 or query_count >= records or query_switch_every < 0:
        raise ValueError("Require 1 <= query_count < records and nonnegative query_switch_every")
    if (query_count == 1) != (query_switch_every == 0):
        raise ValueError("Use query_count=1 and switch=0 for fixed queries; otherwise set a positive switch interval")
    if partition not in ("profile", "dev", "eval") or type(detailed) is not bool:
        raise ValueError("Invalid partition or instruction style")
    for domain, representation, region, episode in itertools.product(domains, representations, regions, range(episodes)):
        cluster = f"evolving-v2:{seed}:{partition}:{domain}:{episode}"
        rng = random.Random(int(hashlib.sha256(cluster.encode()).hexdigest(), 16))
        values = VALUES[domain]
        current = {entity_id(domain, i): rng.choice(values) for i in range(records)}
        targets = [entity_id(domain, i) for i in range(query_count)]
        distractors = [entity_id(domain, i) for i in range(query_count, records)]
        block = targets + [distractors[0]]
        order = distractors[1:]
        position = {"front": 0, "middle": len(order) // 2, "end": len(order)}[region]
        order[position:position] = block
        questions = [question(domain, target, rng, detailed, f"q{i}") for i, target in enumerate(targets)]
        family = f"evolving-{domain}-{representation}-{region}"
        eid = f"{family}-{partition}-seed{seed}-episode{episode}"
        history = [statement(domain, k, current[k]) for k in order]
        previous, write_number = {}, 0
        for step in range(steps):
            qi = (step // query_switch_every) % query_count if query_switch_every else 0
            target, q = targets[qi], questions[qi]
            changes = []
            if step and step % reads_per_write == 0:
                for _ in range(writes_per_update):
                    relevant = write_number % 2 == 0
                    changed = target if relevant else distractors[0]
                    before = current[changed]
                    options = [v for v in values if v != before and
                               (not relevant or answer(domain, v) != answer(domain, before))]
                    after = rng.choice(options)
                    current[changed] = after
                    write_number += 1
                    changes.append({"operation": "write", "version": write_number, "entity": changed,
                                    "before": before, "after": after, "relevant_to_current_query": relevant})
                    history.append(statement(domain, changed, after))
            gold = {"s0": {q["id"]: answer(domain, current[target])}}
            old = previous.get(q["id"])
            phase = ("initial" if old is None else "unchanged_state" if old["version"] == write_number else
                     "first_read_after_answer_change" if old["gold"] != gold else "after_answer_preserving_write")
            lines = history if representation == "history" else [statement(domain, k, current[k]) for k in order]
            title = ("Initial observations followed by revisions, oldest first. Later statements replace earlier ones."
                     if representation == "history" else "Current state snapshot.")
            yield {"id": f"{eid}-read{step:04d}", "family": family,
                   "states": [{"id": "s0", "text": title + "\n" + "\n".join(lines), "questions": [copy.deepcopy(q)]}],
                   "gold": gold, "metadata": {"episode_id": eid, "episode_steps": steps, "step": step,
                       "cluster_id": cluster, "query_id": q["id"], "domain": domain, "representation": representation,
                       "edit_region": region, "record_count": records, "target_entity": target,
                       "state_version": write_number, "events_before_read": changes, "phase": phase,
                       "previous_gold": old["gold"] if old else None,
                       "instruction_style": "detailed" if detailed else "concise"}}
            previous[q["id"]] = {"version": write_number, "gold": gold}


def prepare_evolving(out, **settings):
    import inspect
    bound = inspect.signature(evolving_rows).bind(**settings)
    bound.apply_defaults()
    return freeze(evolving_rows(**settings), out,
                  {"kind": "generated_evolving_states", "generator_version": 2, "settings": dict(bound.arguments),
                   "labels": "Deterministic reference world after applying writes; never model-generated",
                   "chronology": "Contiguous read/write trajectories; writes logged before each read",
                   "length_unit": "records, not tokens; audit both prompt orders",
                   "cache_policy": "Executor condition controls exact-prefix reuse; reset at episode boundaries"})


def validate_episodes(rows):
    """Validate chronological reads and complete declared trajectories."""
    closed, active, next_step, expected = set(), None, 0, None
    for row in rows:
        meta = row.get("metadata", {})
        eid, step = meta.get("episode_id"), meta.get("step")
        if not isinstance(eid, str) or not eid or type(step) is not int:
            raise ValueError("Evolving requests require episode_id and integer step metadata")
        if eid != active:
            if eid in closed:
                raise ValueError("Episode reads must be contiguous")
            if active is not None:
                if expected is not None and next_step != expected:
                    raise ValueError("Truncated trajectory")
                closed.add(active)
            active, next_step, expected = eid, 0, meta.get("episode_steps")
            if expected is not None and (type(expected) is not int or expected < 1):
                raise ValueError("Invalid episode length")
        if step != next_step or meta.get("episode_steps") != expected:
            raise ValueError("Episode reads must start at zero and increase by one with a consistent length")
        next_step += 1
    if expected is not None and next_step != expected:
        raise ValueError("Truncated trajectory")


def read_phases(rows):
    """Derive phases and prior gold from observed reads, independent of generator tags."""
    previous, result = {}, {}
    for row in rows:
        state, = row["states"]
        q, = state["questions"]
        key = (row["metadata"]["episode_id"], canonical(q))
        old = previous.get(key)
        version = row["metadata"].get("state_version")
        unchanged = (old is not None and (old["version"] == version if version is not None and old["version"] is not None
                                         else old["text"] == state["text"]))
        phase = ("initial" if old is None else "unchanged_state" if unchanged else
                 "first_read_after_answer_change" if old["gold"] != row["gold"] else "after_answer_preserving_write")
        changed = old is not None and old["gold"] != row["gold"]
        age = 0 if changed else old["age"] + 1 if old is not None and old["age"] is not None else None
        obsolete = old["gold"] if changed else old["obsolete"] if old else None
        result[row["id"]] = {"phase": phase, "previous_gold": old["gold"] if old else None,
                             "reads_since_answer_change": age, "obsolete_gold": obsolete}
        previous[key] = {"text": state["text"], "gold": row["gold"], "version": version,
                         "age": age, "obsolete": obsolete}
    return result
