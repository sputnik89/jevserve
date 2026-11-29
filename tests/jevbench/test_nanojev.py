import hashlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from unittest.mock import patch

from jevbench.contract import loads, model_input, validate_request, validate_response
from jevbench.gpu_workloads import convert_example, partition_boolq, path_features
from jevbench.nanojev import pack_requests, unpack_response, verify_bundle

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path(os.environ.get("JEVBENCH_CHECKPOINT", str(ROOT / "models/nanojev")))


def requests():
    return [model_input(loads(line)) for line in (ROOT / "tests/fixtures/requests.jsonl").read_text().splitlines()]


class AdapterTests(unittest.TestCase):
    def test_repeated_state_ids_across_requests_are_preserved(self):
        rows = requests()
        payload, mapping = pack_requests(rows)
        self.assertEqual(len({s["id"] for s in payload["states"]}), 3)
        self.assertEqual([s["state"] for s in payload["states"]], [r["states"][0]["text"] for r in rows])
        native = {"states": [{"id": s["id"], "answers": {q: {"probabilities": {key: 1 / len(v["criteria"])
                   for key in v["criteria"]}} for q, v in s["questions"].items()}} for s in payload["states"]]}
        output = unpack_response(rows, mapping, native)
        for row in rows:
            validate_response(row, output[row["id"]])

    def test_bool_criteria_and_candidate_order_are_preserved(self):
        payload, _ = pack_requests(requests())
        self.assertEqual(list(payload["states"][1]["questions"]["q0"]["criteria"]), ["false", "true"])
        self.assertEqual(list(payload["states"][0]["questions"]["q0"]["criteria"]), ["four", "five"])

    def test_missing_native_state_is_rejected(self):
        rows = requests()
        _, mapping = pack_requests(rows)
        with self.assertRaises(ValueError):
            unpack_response(rows, mapping, {"states": []})

    def test_bundle_verification_rejects_modified_source_before_import(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "code.py"
            path.write_text("original")
            lock = {"files": [{"path": "code.py", "bytes": 8, "sha256": hashlib.sha256(b"original").hexdigest()}]}
            with patch("jevbench.nanojev.release_lock", return_value=lock):
                self.assertEqual(len(verify_bundle(d)), 1)
                path.write_text("modified")
                with self.assertRaises(ValueError):
                    verify_bundle(d)

    def test_trie_counts_physical_prefix_occurrences_and_boolean_paths(self):
        features = path_features([{"candidate_ids": ["a", "b"], "leaf_tokens": [[1, 2, 3], [1, 2, 4]]},
                                  {"candidate_ids": ["false", "true"], "leaf_tokens": [[1, 5]]}])
        self.assertEqual(features["encoded_path_count"], 3)
        self.assertEqual(features["total_path_tokens"], 8)
        self.assertEqual(features["unique_prefix_tree_tokens"], 5)
        self.assertEqual(features["padding_tokens_if_all_paths_batched"], 1)

    def test_dataset_gold_conversion_is_independent_of_model(self):
        arc = convert_example("arc-easy", "test", 0,
                              {"id": "x", "question": "Question", "choices": {"label": ["A", "B"], "text": ["a", "b"]},
                               "answerKey": "B"})
        boolean = convert_example("boolq", "validation", 9,
                                  {"question": "Question?", "passage": "Passage", "answer": False})
        validate_request(arc)
        validate_request(boolean)
        self.assertEqual(arc["gold"]["s0"]["q0"], "B")
        self.assertEqual(boolean["gold"]["s0"]["q0"], "false")

    def test_boolq_profile_and_dev_are_disjoint_independent_of_sampling_seed(self):
        ids = [f"boolq:train:{i}" for i in range(100)]
        profile = {i for i in ids if partition_boolq(i) == 0}
        dev = {i for i in ids if partition_boolq(i) == 1}
        self.assertFalse(profile & dev)
        self.assertEqual(profile | dev, set(ids))


@unittest.skipUnless(CHECKPOINT.is_dir() and importlib.util.find_spec("transformers"),
                     "Requires model libraries and download-model --metadata-only")
class PinnedSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from jevbench.gpu_workloads import tokenizer_tools
        cls.tokenizer, cls.upstream, cls.tokenizer_hash = tokenizer_tools(CHECKPOINT)

    def test_original_tokenizer_encodes_boolean_as_one_path(self):
        payload, _ = pack_requests(requests())
        examples = self.upstream.prepare_examples(payload, self.tokenizer, 8192)
        boolean = next(e for e in examples if e["type"] == "boolean")
        self.assertEqual(len(boolean["leaf_tokens"]), 1)
        self.assertEqual(boolean["candidate_ids"], ["false", "true"])
        self.assertTrue(all(p[-1] == self.tokenizer.eos_token_id for e in examples for p in e["leaf_tokens"]))
        with self.assertRaises(ValueError):
            self.upstream.prepare_examples(payload, self.tokenizer, 4)

    def test_actual_token_grid_and_audit_agree(self):
        from jevbench.gpu_workloads import prepare_token_grid, audit_workload
        from jevbench.workloads import load_workload
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            prepare_token_grid(folder / "grid", CHECKPOINT, lengths=[64, 512], questions=[1, 4],
                               candidates=[2, 8], samples=1)
            rows, manifest = load_workload(folder / "grid")
            self.assertEqual(manifest["request_count"], 8)
            audit = audit_workload(folder / "grid", CHECKPOINT, folder / "audit.json")
            for r in rows:
                tokens = self.tokenizer.encode(f"State:\n{r['states'][0]['text']}\n", add_special_tokens=False)
                self.assertEqual(len(tokens), r["metadata"]["state_prefix_tokens"])
                self.assertEqual(audit["requests"][r["id"]], r["metadata"]["features"])

    def test_original_model_heads_and_predict_path_on_tiny_cpu_backbone(self):
        # Exercise real upstream source + real Transformers forward with tiny random
        # weights. This is a compatibility/translation test, not checkpoint accuracy.
        import torch
        from transformers import Qwen3Config, Qwen3Model
        torch.manual_seed(0)
        body = Qwen3Model(Qwen3Config(vocab_size=len(self.tokenizer), hidden_size=16, intermediate_size=32,
                                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                     head_dim=8, max_position_embeddings=1024, use_cache=False))
        engine = self.upstream.DecisionPredictor.__new__(self.upstream.DecisionPredictor)
        engine.model = self.upstream.load_decision_model_class()(body, "attention").eval()
        engine.tokenizer, engine.limit, engine.device = self.tokenizer, 1024, torch.device("cpu")
        engine.root, engine.run_config = CHECKPOINT, {"set_head": "attention"}
        engine.precision, engine.disable_native_triton = "fp32", True
        engine.inference_calls, engine._torch = 0, torch
        rows = requests()
        payload, mapping = pack_requests(rows)
        response = engine.predict(payload, batch_questions=0)
        full = unpack_response(rows, mapping, response)
        by_question = unpack_response(rows, mapping, engine.predict(payload, batch_questions=1))
        for row in rows:
            decoded = validate_response(row, full[row["id"]])
            self.assertEqual(decoded, validate_response(row, by_question[row["id"]]))
            for sid, questions in full[row["id"]].items():
                for qid, probs in questions.items():
                    for key, p in probs.items():
                        self.assertAlmostEqual(p, by_question[row["id"]][sid][qid][key], places=5)


if __name__ == "__main__":
    unittest.main()
