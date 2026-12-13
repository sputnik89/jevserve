"""Control enforcement and meaningful forward-level checks on a small CPU model."""

import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[4]
HERE = REPO / 'benchmarks/sharing/synthetic'

from backend.contract import model_input, read_json, validate_response
from backend.model.nanojev import pack_requests, unpack_response
from backend.paths import checkpoint_dir
from benchmarks.sharing.synthetic.workload import audit_rows, make_rows, validate_setup, validate_shape

CHECKPOINT = checkpoint_dir()
HAS_RUNTIME = CHECKPOINT.is_dir() and importlib.util.find_spec("transformers") is not None


class SetupTests(unittest.TestCase):
    def test_confounded_controls_cannot_be_changed(self):
        original = read_json(HERE / "setup.json")
        validate_setup(original)
        for key, value in (("request_batch_size", 2), ("questions_per_state", 4),
                           ("candidates_per_question", 8), ("batch_questions", 4),
                           ("precision", "bf16"), ("sharing_scope", "cross_request_only")):
            config = {**original, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_setup(config)


class AcceptanceTests(unittest.TestCase):
    def test_separate_results_are_bound_to_the_prepared_plan(self):
        from backend.contract import digest, write_json
        from benchmarks.sharing.synthetic.run import aggregate, expected_checkpoint_hash, source_hashes

        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory) / "data"
            out = Path(directory) / "runs"
            inputs.mkdir()
            write_json(inputs / "config.json", read_json(HERE / "setup.json"))
            plan = {"sharing_scope": "intra_request_only", "source_hashes": source_hashes(),
                    "checkpoint_sha256": expected_checkpoint_hash(),
                    "prepared_file_hashes": {"config.json": digest(inputs / "config.json")}}
            write_json(inputs / "plan.json", plan)
            report = aggregate(out, inputs)
            self.assertEqual(read_json(out / "results.json"), report)
            self.assertEqual(aggregate(out, inputs), report)
            self.assertEqual({p.name for p in inputs.iterdir()}, {"plan.json", "config.json"})
            write_json(inputs / "plan.json", {**plan, "checkpoint_sha256": "changed"})
            with self.assertRaisesRegex(ValueError, "pinned NanoJev checkpoint"):
                aggregate(out, inputs)
            write_json(inputs / "plan.json", {**plan, "trials": []})
            with self.assertRaisesRegex(ValueError, "different input plan"):
                aggregate(out, inputs)

    def test_rejects_changed_outputs_missing_replays_and_changed_runtime(self):
        from benchmarks.sharing.synthetic.run import compare
        from backend.contract import digest, write_json
        from backend.workloads.io import freeze
        config = {**read_json(HERE / "setup.json"), "measured_replays": 2}
        row = {"id": "fixture", "family": "acceptance-test", "gold": None,
               "metadata": {"state_tokens": 64}, "states": [{"id": "s0", "text": "Fixture only.",
               "questions": [{"id": "q0", "kind": "choice", "instructions": "Choose.",
                              "candidates": [{"id": f"c{i}", "text": str(i)} for i in range(4)]}]}]}
        response = {"s0": {"q0": {"c0": 0.1, "c1": 0.2, "c2": 0.3, "c3": 0.4}}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = freeze([row], root / "workloads/s64", {"kind": "unit-test fixture, not model results"})
            for strategy in ("batch", "prefix"):
                cell = root / "runs" / f"s64-{strategy}"
                cell.mkdir(parents=True)
                write_json(cell / "run.json", {"config": config, "source_hashes": {}, "packages": {"fixture": "1"}})
                sha = {}
                for i in range(2):
                    replay = {"records": {"fixture": {"response": response}}, "execution_diagnostics": {
                        "sharing_scope": "intra_request_only", "reads": [{"request_id": "fixture",
                        "state_tokens": 64, "sharing_scope": "intra_request_only", "cross_request_reused_tokens": 0,
                        "state_prefills": 1, "suffix_batch_rows": 4, "suffix_tokens": [30] * 4,
                        "prefix_forward_shape": [1, 64], "suffix_forward_shape": [4, 30]}]}}
                    name = f"replay-{i:03d}.json"
                    write_json(cell / name, replay)
                    sha[name] = digest(cell / name)
                write_json(cell / "summary.json", {"workload_sha256": manifest["requests_sha256"],
                           "hardware": {"gpu_uuid": "unit-test-only"}, "trial": {"strategy": strategy},
                           "validation": {"complete": True}, "replay_count": 2, "replay_sha256": sha,
                           "executor": {"checkpoint_sha256": "fixture", "tokenizer_sha256": "fixture",
                                        "source_revision": "fixture", "precision": "fp32", "batch_questions": 1,
                                        "sharing_scope": "intra_request_only" if strategy == "prefix" else "none",
                                        "cross_request_prefix_reuse": False}})
            self.assertTrue(compare(root, 64, config)["passed"])
            inputs = root / "data"
            inputs.mkdir()
            (root / "workloads").rename(inputs / "workloads")
            self.assertTrue(compare(root, 64, config, inputs)["passed"])
            cell = root / "runs/s64-prefix"
            summary = read_json(cell / "summary.json")
            changed = read_json(cell / "replay-001.json")
            changed["records"]["fixture"]["response"]["s0"]["q0"].update(c0=0.11, c1=0.19)
            write_json(cell / "replay-001.json", changed)
            summary["replay_sha256"]["replay-001.json"] = digest(cell / "replay-001.json")
            write_json(cell / "summary.json", summary)
            self.assertFalse(compare(root, 64, config, inputs)["passed"])
            del summary["replay_sha256"]["replay-001.json"]
            write_json(cell / "summary.json", summary)
            with self.assertRaisesRegex(ValueError, "Missing measured replay hashes"):
                compare(root, 64, config, inputs)
            run = read_json(cell / "run.json")
            run["packages"]["fixture"] = "2"
            write_json(cell / "run.json", run)
            with self.assertRaisesRegex(ValueError, "different packages"):
                compare(root, 64, config, inputs)


@unittest.skipUnless(HAS_RUNTIME, "Requires pinned tokenizer and model libraries")
class TokenControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend.workloads.public import tokenizer_tools
        cls.tokenizer, cls.upstream, _ = tokenizer_tools(CHECKPOINT)

    def test_suffix_ids_and_request_shape_are_constant_across_lengths_and_seeds(self):
        config = {**read_json(HERE / "setup.json"), "state_tokens": [64, 129, 256], "samples_per_length": 2}
        rows = make_rows(config, self.tokenizer)
        report = audit_rows(rows, self.tokenizer, self.upstream, 8192)
        self.assertEqual(len(report["requests"]), 6)
        for record in report["requests"]:
            self.assertEqual(record["candidate_paths"], 4)
            self.assertEqual(record["suffix_tokens"], list(map(len, report["suffix_token_ids"])))
        altered = copy.deepcopy(rows)
        altered[129][0]["states"][0]["questions"][0]["candidates"][0]["text"] += " mountain"
        with self.assertRaisesRegex(ValueError, "suffix token IDs"):
            audit_rows(altered, self.tokenizer, self.upstream, 8192)
        with self.assertRaises(ValueError):
            audit_rows(rows, self.tokenizer, self.upstream, 128)


@unittest.skipUnless(HAS_RUNTIME, "Requires pinned tokenizer and model libraries")
class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend.workloads.public import tokenizer_tools
        cls.tokenizer, cls.upstream, _ = tokenizer_tools(CHECKPOINT)

    def setUp(self):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        from benchmarks.sharing.synthetic.executors import IntraRequestStateExecution
        torch.manual_seed(123)
        config = Qwen3Config(vocab_size=len(self.tokenizer), hidden_size=32, intermediate_size=48,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=8, max_position_embeddings=8192, use_cache=False)
        config._attn_implementation = "sdpa"
        model = self.upstream.load_decision_model_class()(Qwen3Model(config), "attention").eval()
        with torch.no_grad():
            model.set_output.weight.normal_(std=0.02)
        self.predictor = self.upstream.DecisionPredictor.__new__(self.upstream.DecisionPredictor)
        self.predictor.__dict__.update(model=model, tokenizer=self.tokenizer, limit=8192,
                                       device=torch.device("cpu"), root=CHECKPOINT,
                                       run_config={"set_head": "attention"}, precision="fp32",
                                       disable_native_triton=True, inference_calls=0, _torch=torch)
        self.engine = IntraRequestStateExecution(self.predictor, self.upstream)
        setup = {**read_json(HERE / "setup.json"), "state_tokens": [64, 129], "samples_per_length": 1}
        self.rows = make_rows(setup, self.tokenizer)

    def reference(self, row):
        payload, mapping = pack_requests([model_input(row)])
        return unpack_response([row], mapping, self.predictor.predict(payload, batch_questions=1))

    def assert_equivalent(self, row, actual, expected):
        self.assertEqual(validate_response(row, actual[row["id"]]), validate_response(row, expected[row["id"]]))
        for key, probability in expected[row["id"]]["s0"]["q0"].items():
            self.assertLessEqual(abs(actual[row["id"]]["s0"]["q0"][key] - probability), 1e-5)

    def test_actual_forward_shapes_and_original_heads_match_across_page_boundary(self):
        for length in (64, 129):
            row = self.rows[length][0]
            shapes = []
            handle = self.predictor.model.backbone.register_forward_pre_hook(
                lambda module, args, kwargs: shapes.append(list(kwargs["input_ids"].shape)), with_kwargs=True)
            try:
                expected = self.reference(row)
                payload, _ = pack_requests([row])
                paths = self.upstream.prepare_examples(payload, self.tokenizer, 8192)[0]["leaf_tokens"]
                width = max(map(len, paths)) - length
                actual = self.engine.predict([model_input(row)])
                # A repeated request must prefill again; no previous request's KV is eligible.
                again = self.engine.predict([model_input(row)])
            finally:
                handle.remove()
            self.assertEqual(shapes, [[4, length + width], [1, length], [4, width], [1, length], [4, width]])
            self.assert_equivalent(row, actual, expected)
            self.assert_equivalent(row, again, expected)
            self.assertEqual(self.engine.pool.allocator.occupied, 0)
            self.assertEqual(self.engine.pool.prefix_length, 0)
            self.assertIsNone(self.engine.prefix_cache)

    def test_failure_releases_prefix_and_restores_attention_before_retry(self):
        row = self.rows[64][0]
        with patch("benchmarks.sharing.synthetic.executors.decision_logits", side_effect=RuntimeError("injected head failure")):
            with self.assertRaisesRegex(RuntimeError, "injected head failure"):
                self.engine.predict([model_input(row)])
        self.assertEqual(self.engine.pool.allocator.occupied, 0)
        self.assertEqual(self.predictor.model.backbone.config._attn_implementation, "sdpa")
        self.assertEqual(self.engine.trace, [])
        self.assert_equivalent(row, self.engine.predict([model_input(row)]), self.reference(row))
        with self.assertRaises(ValueError):
            self.engine.predict([row, row])
        altered = copy.deepcopy(row)
        altered["states"][0]["questions"][0]["candidates"].pop()
        with self.assertRaises(ValueError):
            validate_shape(altered)

    def test_inter_request_acceptance_still_rejects_this_scope(self):
        from backend.attention.sharing import validate_sharing_identity
        with self.assertRaisesRegex(ValueError, "cross_request_only"):
            validate_sharing_identity({"prefix_sharing": True, "sharing_scope": "intra_request_only",
                                       "within_request_prefix_reuse": True, "cross_request_prefix_reuse": False})


if __name__ == "__main__":
    unittest.main()
