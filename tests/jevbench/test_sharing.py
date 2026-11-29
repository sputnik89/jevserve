"""Reject wrong cache scope even when predictions are numerically correct."""

import copy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import tempfile
import unittest
from unittest.mock import patch

from jevbench.contract import read_json
from jevbench.evolving_workloads import evolving_rows
from jevbench.executors import DemoExecutor
from jevbench.runner import run
from jevbench.sharing import validate_sharing_identity, validate_sharing_trace
from jevbench.workloads import freeze


def identity():
    return {"demo_only": False, "prefix_sharing": True, "sharing_scope": "cross_request_only",
            "within_request_prefix_reuse": False, "cross_request_prefix_reuse": True,
            "cache_semantics_version": 3, "cache_tokens": 16}


def trajectory():
    return list(evolving_rows(domains=["sensors"], regions=["front"], records=6, steps=2, episodes=2))


def diagnostics(rows):
    reads = []
    for i, row in enumerate(rows):
        sequence = row["metadata"]["step"]
        reused = 4 if sequence else 0
        path = {"state_id": "s0", "question_id": "q0", "path_index": 0, "path_tokens": 10,
                "eligible_tokens": 9, "reused_tokens": reused, "computed_tokens": 10 - reused,
                "source_request_id": rows[i-1]["id"] if sequence else None,
                "source_request_sequence": sequence - 1 if sequence else None}
        reads.append({"request_id": row["id"], "request_sequence": sequence, "paths": [path],
                      "reused_tokens": reused, "computed_tokens": 10 - reused, "retained_tokens": 9})
    return {"sharing_scope": "cross_request_only", "cache_tokens": 16, "reads": reads}


class SharingAcceptanceTests(unittest.TestCase):
    def test_historical_and_within_request_identities_rejected(self):
        for change in ({"sharing_scope": "within_request"}, {"within_request_prefix_reuse": True},
                       {"cross_request_prefix_reuse": False}, {"cache_semantics_version": 2}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "historical runs"):
                validate_sharing_identity({**identity(), **change})

    def test_path_origins_counts_and_episode_boundaries_are_checked(self):
        rows = trajectory()
        valid = {"execution_diagnostics": diagnostics(rows)}
        validate_sharing_trace(rows, valid, identity())
        for change in ({"source_request_id": rows[1]["id"]}, {"source_request_sequence": 1},
                       {"computed_tokens": 10}, {"reused_tokens": 10}, {"path_index": 1}):
            broken = copy.deepcopy(valid)
            broken["execution_diagnostics"]["reads"][1]["paths"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_sharing_trace(rows, broken, identity())
        broken = copy.deepcopy(valid)
        cold = broken["execution_diagnostics"]["reads"][2]
        cold["paths"][0].update(reused_tokens=4, computed_tokens=6, source_request_id=rows[1]["id"],
                                source_request_sequence=1)
        cold.update(reused_tokens=4, computed_tokens=6)
        with self.assertRaisesRegex(ValueError, "nonhistorical"):
            validate_sharing_trace(rows, broken, identity())
        for field, value in (("retained_tokens", 17), ("reused_tokens", 99)):
            broken = copy.deepcopy(valid)
            broken["execution_diagnostics"]["reads"][0][field] = value
            with self.assertRaises(ValueError):
                validate_sharing_trace(rows, broken, identity())

    def test_runner_preserves_raw_replay_and_rejects_correct_outputs_without_provenance(self):
        class WrongScope(DemoExecutor):
            def metadata(self):
                return {**super().metadata(), **identity(), "source_revision": "test",
                        "checkpoint_sha256": "test", "tokenizer_sha256": "test"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            freeze(trajectory(), root / "workload", {})
            with patch("jevbench.runner.load_factory", return_value=lambda cfg, ledger: WrongScope({}, None)):
                with self.assertRaisesRegex(ValueError, "provenance"):
                    run(root / "workload", root / "out", "dummy:factory", device="cpu", warmup=0,
                        repeats=1, episode_stream=True)
            self.assertTrue(read_json(root / "out/replay-000.json")["complete"])
            self.assertIn("provenance", read_json(root / "out/failure.json")["error"])
            self.assertFalse((root / "out/summary.json").exists())


if __name__ == "__main__":
    unittest.main()
