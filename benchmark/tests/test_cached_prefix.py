"""P1 semantics against unmodified pinned source, plus opt-in full CUDA tests."""

import copy
import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from jevbench.contract import model_input, validate_request, validate_response
from jevbench.nanojev import pack_requests, unpack_response

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(os.environ.get("JEVBENCH_CHECKPOINT", str(ROOT / "models/nanojev")))
HAS_RUNTIME = CHECKPOINT.is_dir() and importlib.util.find_spec("transformers") is not None


def diagnostic_requests():
    def question(qid, n):
        return {"id": qid, "kind": "choice", "instructions": "Choose the description that matches the state.",
                "candidates": [{"id": f"option-{i}", "text": "river " * (1 + i * 3)} for i in range(n)]}
    boolean = {"id": "bool", "kind": "boolean", "instructions": "Is a river mentioned?",
               "candidates": [{"id": "false", "text": "No river is mentioned."},
                              {"id": "true", "text": "A river is mentioned."}]}
    rows = [{"id": "r0", "family": "p1-diagnostic", "states": [
        {"id": "s0", "text": "A river runs beside a village. " * 16,
         "questions": [question("q0", 2), boolean, question("q2", 5)]},
        {"id": "s1", "text": "Mountains surround a lake.", "questions": [question("q0", 3)]}]},
        {"id": "r1", "family": "p1-diagnostic", "states": [
            {"id": "s0", "text": "The forest is dry.", "questions": [copy.deepcopy(boolean)]}]}]
    for row in rows:
        validate_request(row)
    return [model_input(r) for r in rows]


def compare(test, rows, actual, expected, atol):
    largest = 0.0
    for row in rows:
        rid = row["id"]
        test.assertEqual(validate_response(row, actual[rid]), validate_response(row, expected[rid]))
        for sid, questions in expected[rid].items():
            for qid, probabilities in questions.items():
                for cid, p in probabilities.items():
                    error = abs(actual[rid][sid][qid][cid] - p)
                    largest = max(largest, error)
                    test.assertLessEqual(error, atol, (rid, sid, qid, cid, error))
    return largest


@unittest.skipUnless(HAS_RUNTIME, "Requires pinned source/tokenizer and model libraries")
class TinyPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from jevbench.gpu_workloads import tokenizer_tools
        cls.tokenizer, cls.upstream, _ = tokenizer_tools(CHECKPOINT)

    def setUp(self):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        torch.manual_seed(123)
        config = Qwen3Config(vocab_size=len(self.tokenizer), hidden_size=32, intermediate_size=48,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=8, max_position_embeddings=8192, use_cache=False)
        config._attn_implementation = "sdpa"
        model = self.upstream.load_decision_model_class()(Qwen3Model(config), "attention").eval()
        # Upstream initializes this residual to zero; activate it so the test
        # would detect lost candidates or an incorrect attention-based head.
        with torch.no_grad():
            model.set_output.weight.normal_(std=0.02)
        self.predictor = self.upstream.DecisionPredictor.__new__(self.upstream.DecisionPredictor)
        p = self.predictor
        p.model, p.tokenizer, p.limit, p.device = model, self.tokenizer, 8192, torch.device("cpu")
        p.root, p.run_config = CHECKPOINT, {"set_head": "attention"}
        p.precision, p.disable_native_triton, p.inference_calls, p._torch = "fp32", True, 0, torch

    def reference(self, rows, batch_questions=0):
        payload, mapping = pack_requests(rows)
        return unpack_response(rows, mapping, self.predictor.predict(payload, batch_questions=batch_questions))

    def test_distributions_ids_boolean_and_ragged_candidates_match(self):
        from jevbench.cached_prefix import StatePrefixExecution
        rows = diagnostic_requests()
        before = copy.deepcopy(rows)
        expected = self.reference(rows)
        for microbatch in (0, 1, 2, 4):
            with self.subTest(microbatch=microbatch):
                engine = StatePrefixExecution(self.predictor, self.upstream, microbatch)
                actual = engine.predict(rows)
                compare(self, rows, actual, expected, 1e-5)
                self.assertEqual(list(engine.live_tensors()), [])
        self.assertEqual(rows, before)

    def test_positions_masks_prefix_once_and_no_cross_request_reuse(self):
        from jevbench.cached_prefix import StatePrefixExecution
        rows = diagnostic_requests()
        calls = []
        def observe(module, args, kwargs):
            cache = kwargs.get("past_key_values")
            calls.append({"tokens": kwargs["input_ids"].tolist(),
                          "positions": kwargs["position_ids"].tolist(),
                          "mask": kwargs["attention_mask"].tolist(),
                          "past": cache.get_seq_length()})
        handle = self.predictor.model.backbone.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            engine = StatePrefixExecution(self.predictor, self.upstream, 1)
            first = engine.predict(rows)
            # Five questions in three states: three prefills, five suffix calls.
            self.assertEqual(len(calls), 8)
            self.assertEqual(sum(c["past"] == 0 for c in calls), 3)
            payload, _ = pack_requests(rows)
            examples = self.upstream.prepare_examples(payload, self.tokenizer, 8192)
            for call, example in zip([c for c in calls if c["past"]], examples):
                prefix = call["past"]
                width = len(call["tokens"][0])
                self.assertEqual(call["positions"], [list(range(prefix, prefix + width))])
                for tokens, mask, path in zip(call["tokens"], call["mask"], example["leaf_tokens"]):
                    self.assertEqual(tokens[:len(path) - prefix], path[prefix:])
                    self.assertEqual(mask, [True] * len(path) + [False] * (prefix + width - len(path)))
            second = engine.predict(rows)
            self.assertEqual(len(calls), 16)
            self.assertEqual(first, second)
        finally:
            handle.remove()

    def test_prefix_storage_is_independent_and_never_extended_by_suffixes(self):
        import torch
        from jevbench.cached_prefix import StatePrefixExecution
        engine = StatePrefixExecution(self.predictor, self.upstream, 1)
        rows = diagnostic_requests()[:1]
        payload, _ = pack_requests(rows)
        examples = self.upstream.prepare_examples(payload, self.tokenizer, 8192)[:3]
        prefix = self.tokenizer.encode(f"State:\n{rows[0]['states'][0]['text']}\n", add_special_tokens=False)
        with torch.inference_mode():
            engine._prefill(prefix)
            saved = [(layer.keys.clone(), layer.values.clone()) for layer in engine.prefix_cache.layers]
            engine._fork(2)
            for base, fork in zip(engine.prefix_cache.layers, engine.branch_cache.layers):
                self.assertNotEqual(base.keys.untyped_storage().data_ptr(), fork.keys.untyped_storage().data_ptr())
                self.assertEqual(fork.keys.shape[0], 2)
                torch.testing.assert_close(base.keys[0], fork.keys[1], rtol=0, atol=0)
            engine.branch_cache = None
            for ex in examples:
                leaves = engine._suffix_leaves([ex], len(prefix))
                paths = ex["leaf_tokens"]
                for i, path in enumerate(paths):
                    full = self.predictor.model.backbone(input_ids=torch.tensor([path]), use_cache=False).last_hidden_state
                    torch.testing.assert_close(leaves[i], full[0, -1], rtol=1e-5, atol=1e-5)
                for layer, (k, v) in zip(engine.prefix_cache.layers, saved):
                    torch.testing.assert_close(layer.keys, k, rtol=0, atol=0)
                    torch.testing.assert_close(layer.values, v, rtol=0, atol=0)
            engine.clear()

    def test_original_head_matches_for_both_head_types(self):
        import torch
        from jevbench.cached_prefix import decision_logits
        payload, _ = pack_requests(diagnostic_requests())
        examples = self.upstream.prepare_examples(payload, self.tokenizer, 8192)
        for head in ("none", "attention"):
            self.predictor.model.set_head = head
            with torch.inference_mode():
                leaves = torch.stack([self.predictor.model.backbone(input_ids=torch.tensor([p]), use_cache=False)
                                      .last_hidden_state[0, -1] for ex in examples for p in ex["leaf_tokens"]])
                actual, valid = decision_logits(self.predictor.model, examples, leaves)
                reference, expected_valid = self.predictor.model(examples, self.tokenizer.pad_token_id)
                torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)
                self.assertTrue(torch.equal(valid, expected_valid))

    def test_overlength_is_rejected_before_forward_and_failure_clears_caches(self):
        from jevbench.cached_prefix import StatePrefixExecution
        engine = StatePrefixExecution(self.predictor, self.upstream, 1)
        self.predictor.limit = 4
        with patch.object(self.predictor.model.backbone, "forward") as forward:
            with self.assertRaises(ValueError):
                engine.predict(diagnostic_requests())
            forward.assert_not_called()
        self.predictor.limit = 8192
        with patch("jevbench.cached_prefix.decision_logits", side_effect=RuntimeError("injected head failure")):
            with self.assertRaisesRegex(RuntimeError, "injected head failure"):
                engine.predict(diagnostic_requests())
        self.assertEqual(list(engine.live_tensors()), [])
        compare(self, diagnostic_requests(), engine.predict(diagnostic_requests()), self.reference(diagnostic_requests()), 1e-5)


@unittest.skipUnless(os.environ.get("JEVBENCH_CUDA_TEST") == "1", "Set JEVBENCH_CUDA_TEST=1 on GPU host")
class CudaPrefixTests(unittest.TestCase):
    def test_full_checkpoint_fp32_bf16_equivalence_and_memory_cleanup(self):
        from jevbench.cached_prefix import CachedPrefixExecutor
        from jevbench.memory import CudaMonitor, MemoryLedger
        from jevbench.runner import replay, batches
        monitor = CudaMonitor(os.environ.get("GPU_DEVICE", "cuda:0"))
        ledger = MemoryLedger()
        executor = CachedPrefixExecutor({"checkpoint_dir": str(CHECKPOINT), "batch_questions": 2}, ledger)
        self.assertEqual(executor.precision, "fp32")
        rows = diagnostic_requests()
        payload, mapping = pack_requests(rows)
        try:
            for precision, atol in (("fp32", 1e-5), ("bf16", 1e-2)):
                executor.precision = executor.predictor.precision = precision
                expected = unpack_response(rows, mapping, executor.predictor.predict(payload, batch_questions=2))
                for microbatch in (1, 2, 0):
                    executor.batch_questions = microbatch
                    executor.execution.batch_questions = microbatch
                    actual = executor.predict_batch(rows)
                    error = compare(self, rows, actual, expected, atol)
                    print(f"P1 diagnostic {precision} questions={microbatch}: max probability error={error:.8g}", flush=True)
                    self.assertEqual(list(executor.execution.live_tensors()), [])
            result = replay(batches(rows, 2), executor, monitor, ledger)
            self.assertTrue(result["complete"])
            self.assertGreater(result["memory"]["peak_allocated_bytes"], 0)
            peak = result["memory_accounting"]["at_peak_reported_storage"]
            self.assertGreater(peak["components_bytes"]["request_state"], 0)
            self.assertEqual(ledger.current["components_bytes"]["request_state"], 0)
            self.assertEqual(peak["pools"], [])
        finally:
            executor.clear_request_cache()
            monitor.close()


if __name__ == "__main__":
    unittest.main()
