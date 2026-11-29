from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import unittest
from types import SimpleNamespace

from jevbench.contract import model_input
from jevbench.decisions import exclusion, path_lengths, render, select_windows


def example():
    return {"training_split": "test", "decision_type": "tool_choice", "training": {"choice_eligible": True},
            "id": "decision", "source": "test-source", "content_hash": "hash",
            "state": {"user_goal": "Search", "history": [], "environment_json": None, "system": "abc"},
            "candidates": [{"id": k, "name": k, "description": "", "parameters_json": "{}"} for k in ("b", "a")],
            "target": {"candidate_id": "a", "arguments_json": "hidden-target"}, "ordered_targets": [],
            "provenance": {"source_identity": "hidden-trace"}}


class DecisionPilotTests(unittest.TestCase):
    def test_request(self):
        row = example()
        self.assertIsNone(exclusion(row))
        request = render(row)
        prompt = model_input(request)
        self.assertNotIn("hidden-", str(prompt))
        self.assertEqual(request["gold"], {"s0": {"q0": "a"}})
        self.assertEqual([c["id"] for c in prompt["states"][0]["questions"][0]["candidates"]], ["b", "a"])
        row["ordered_targets"] = [{"candidate_id": "b"}]
        self.assertEqual(exclusion(row), "ambiguous_target")

    def test_windows(self):
        def group(name, lengths):
            return [(2*i, i, name + str(i), length) for i, length in enumerate(lengths)]
        groups = {"z": group("z", [8]*4), "a": group("a", [4, 8, 8, 8, 8]),
                  "gap": group("g", [10]*6), "exclusion": group("x", [10,10,0,10,10])}
        groups["gap"].pop(2)
        groups["a"].reverse()
        self.assertEqual(select_windows(groups, 2), [("a1", "a2", "a3", "a4"), ("z0", "z1", "z2", "z3")])

    def test_complete_path_limit(self):
        class CharacterTokenizer:
            def encode(self, text, add_special_tokens):
                return SimpleNamespace(ids=text)
        request = render(example())
        def lengths():
            return path_lengths(request, len, CharacterTokenizer())
        limit = 8192
        request["states"][0]["text"] += "x" * (limit - max(lengths()))
        self.assertEqual(lengths(), [limit, limit])
        request["states"][0]["questions"][0]["candidates"][1]["text"] += "x"
        self.assertEqual(lengths(), [limit, limit+1])
