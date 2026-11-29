"""P1 semantics against unmodified pinned source, plus opt-in full CUDA tests."""

import copy
import importlib.util
import os
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from unittest.mock import patch

from jevbench.contract import model_input, validate_request, validate_response
from jevbench.nanojev import pack_requests, unpack_response

ROOT = Path(__file__).resolve().parents[2]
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
        for sharing in ("state-only", "blind"):
            for microbatch in (0, 1, 2, 4):
                engine = StatePrefixExecution(self.predictor, self.upstream, microbatch, sharing=sharing)
                for row in rows:
                    actual = engine.predict([row])
                    compare(self, [row], actual, {row["id"]: expected[row["id"]]}, 1e-5)
        self.assertEqual(rows, before)

    def test_cold_request_executes_every_path_and_publishes_only_at_completion(self):
        from jevbench.cached_prefix import StatePrefixExecution
        row = diagnostic_requests()[0]  # multiple states, questions and candidates
        payload, _ = pack_requests([row])
        examples = self.upstream.prepare_examples(payload, self.tokenizer, 8192)
        paths = [p for ex in examples for p in ex["leaf_tokens"]]
        for sharing in ("state-only", "blind"):
            engine = StatePrefixExecution(self.predictor, self.upstream, 1, sharing=sharing)
            calls = []
            def observe(module, args, kwargs):
                calls.append(kwargs["input_ids"].tolist()[0])
                self.assertEqual(engine.entries, [])
                self.assertEqual(kwargs["past_key_values"].get_seq_length(), 0)
            handle = self.predictor.model.backbone.register_forward_pre_hook(observe, with_kwargs=True)
            try:
                result = engine.predict([row])
            finally:
                handle.remove()
            self.assertEqual(calls, paths)
            self.assertEqual(engine.trace[0]["computed_tokens"], sum(map(len, paths)))
            self.assertEqual(engine.trace[0]["reused_tokens"], 0)
            self.assertTrue(engine.entries)
            self.assertTrue(all(e["request_id"] == row["id"] for e in engine.entries))
            compare(self, [row], result, self.reference([row]), 1e-5)

    def test_historical_kv_is_immutable_and_new_suffixes_stay_private(self):
        import torch
        from jevbench.cached_prefix import StatePrefixExecution
        from jevbench.ordered_prefix import common_prefix
        original = diagnostic_requests()[0]
        changed = copy.deepcopy(original)
        changed["id"] = "changed"
        changed["states"][0]["text"] = "A river is now frozen beside the village."
        for sharing in ("state-only", "blind"):
            engine = StatePrefixExecution(self.predictor, self.upstream, 1, sharing=sharing)
            engine.predict([original])
            history = tuple(engine.entries)
            saved = [(layer.keys.clone(), layer.values.clone()) for e in history for layer in e["cache"].layers]
            calls = []
            def observe(module, args, kwargs):
                self.assertEqual(tuple(engine.entries), history)
                calls.append((kwargs["input_ids"].tolist()[0], kwargs["position_ids"].tolist()[0],
                              kwargs["past_key_values"].get_seq_length()))
            handle = self.predictor.model.backbone.register_forward_pre_hook(observe, with_kwargs=True)
            try:
                actual = engine.predict([changed])
            finally:
                handle.remove()
            payload, _ = pack_requests([changed])
            examples = self.upstream.prepare_examples(payload, self.tokenizer, 8192)
            expected_paths = [p for ex in examples for p in ex["leaf_tokens"]]
            for path, (tokens, positions, reused), trace in zip(expected_paths, calls, engine.trace[-1]["paths"]):
                expected = min(trace["eligible_tokens"], max(common_prefix(e["tokens"], path) for e in history))
                self.assertEqual(reused, expected)
                self.assertEqual(tokens, path[reused:])
                self.assertEqual(positions, list(range(reused, len(path))))
                self.assertEqual(trace["source_request_id"], original["id"] if reused else None)
                self.assertEqual(trace["source_request_sequence"], 0 if reused else None)
            for (keys, values), layer in zip(saved, [layer for e in history for layer in e["cache"].layers]):
                torch.testing.assert_close(keys, layer.keys, atol=0, rtol=0)
                torch.testing.assert_close(values, layer.values, atol=0, rtol=0)
            compare(self, [changed], actual, self.reference([changed]), 1e-5)

    def test_blind_reaches_candidates_state_only_stops_and_full_hit_recomputes_final_token(self):
        from jevbench.cached_prefix import StatePrefixExecution
        row = diagnostic_requests()[0]
        row["states"] = row["states"][:1]
        row["states"][0]["questions"] = row["states"][0]["questions"][:1]
        state_length = len(self.tokenizer.encode(f"State:\n{row['states'][0]['text']}\n", add_special_tokens=False))
        for sharing in ("state-only", "blind"):
            engine = StatePrefixExecution(self.predictor, self.upstream, 1, cache_tokens=16384, sharing=sharing)
            engine.predict([row])
            repeated = copy.deepcopy(row)
            repeated["id"] = "next"
            actual = engine.predict([repeated])
            trace = engine.trace[-1]
            for path in trace["paths"]:
                self.assertEqual(path["reused_tokens"], state_length if sharing == "state-only" else path["path_tokens"] - 1)
                self.assertGreaterEqual(path["computed_tokens"], 1)
            compare(self, [repeated], actual, self.reference([repeated]), 1e-5)
            # A candidate edit must invalidate the affected path from its first
            # mismatch, not reuse matching tokens later in that candidate.
            edited = copy.deepcopy(repeated)
            edited["id"] = "edited"
            edited["states"][0]["questions"][0]["candidates"][0]["text"] = "mountain river"
            compare(self, [edited], engine.predict([edited]), self.reference([edited]), 1e-5)
            engine.clear()
            engine.predict([repeated])
            self.assertEqual(engine.trace[-1]["reused_tokens"], 0)

    def test_total_budget_counts_all_entries_and_rejects_batching(self):
        from jevbench.cached_prefix import StatePrefixExecution
        engine = StatePrefixExecution(self.predictor, self.upstream, 1, cache_tokens=16, sharing="blind")
        row = diagnostic_requests()[0]
        engine.predict([row])
        self.assertEqual(sum(len(e["tokens"]) for e in engine.entries), 16)
        self.assertEqual(engine.trace[-1]["retained_tokens"], 16)
        with self.assertRaisesRegex(ValueError, "batch_size=1"):
            engine.predict(diagnostic_requests())
        # Reusing the same request ID must never be recorded as cross-request reuse.
        engine.predict([row])
        self.assertEqual(engine.trace[-1]["reused_tokens"], 0)

    def test_real_execution_trace_passes_runner_gates_across_warmup_and_episodes(self):
        import tempfile
        from jevbench.cached_prefix import StatePrefixExecution
        from jevbench.evolving_workloads import evolving_rows
        from jevbench.runner import run
        from jevbench.workloads import freeze
        from jevbench.contract import read_json
        from jevbench.contract import write_json
        from jevbench.cli import verify
        from test_sharing import identity

        rows = list(evolving_rows(domains=["key-value"], regions=["front"], records=6, steps=3, episodes=2))
        for sharing in ("state-only", "blind"):
            engine = StatePrefixExecution(self.predictor, self.upstream, 1, cache_tokens=4096, sharing=sharing)
            class Adapter:
                def metadata(self):
                    return {**identity(), "cache_tokens": 4096, "name": "tiny-" + sharing,
                            "device": "cpu", "source_revision": "tiny", "checkpoint_sha256": "tiny",
                            "tokenizer_sha256": "pinned", "precision": "fp32"}
                def clear_request_cache(self):
                    engine.clear()
                def reset_execution_diagnostics(self):
                    engine.trace = []
                def execution_diagnostics(self):
                    return {"sharing_scope": "cross_request_only", "cache_tokens": 4096, "reads": engine.trace}
                def predict_batch(self, batch):
                    return engine.predict(batch)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                freeze(rows, root / "workload", {})
                with patch("jevbench.runner.load_factory", return_value=lambda cfg, ledger: Adapter()):
                    summary = run(root / "workload", root / "out", "tiny:factory", device="cpu",
                                  warmup=1, repeats=2, episode_stream=True)
                self.assertTrue(summary["validation"]["cross_request_sharing_checked"])
                trace = read_json(root / "out/replay-000.json")["execution_diagnostics"]["reads"]
                self.assertEqual([r["request_sequence"] for r in trace], [0, 1, 2, 0, 1, 2])
                self.assertEqual(trace[0]["reused_tokens"], 0)
                self.assertEqual(trace[3]["reused_tokens"], 0)
                self.assertGreater(trace[1]["reused_tokens"], 0)
                if sharing == "blind":
                    with patch("jevbench.runner.load_factory", return_value=lambda cfg, ledger: Adapter()):
                        run(root / "workload", root / "repeat", "tiny:factory", device="cpu",
                            warmup=0, repeats=1, episode_stream=True)
                    self.assertTrue(verify(root / "repeat", root / "out", root / "verify.json", 1e-5)["passed"])
                    replay_path = root / "repeat/replay-000.json"
                    replay = read_json(replay_path)
                    read = replay["execution_diagnostics"]["reads"][1]
                    read["paths"][0]["source_request_id"] = read["request_id"]
                    write_json(replay_path, replay)
                    with self.assertRaisesRegex(ValueError, "changed after"):
                        verify(root / "repeat", root / "out", root / "bad-verify.json", 1e-5)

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
        row = diagnostic_requests()[0]
        engine.predict([row])
        self.predictor.limit = 4
        with patch.object(self.predictor.model.backbone, "forward") as forward:
            with self.assertRaises(ValueError):
                engine.predict([row])
            forward.assert_not_called()
        self.assertEqual(engine.entries, [])
        self.predictor.limit = 8192
        with patch("jevbench.cached_prefix.decision_logits", side_effect=RuntimeError("injected head failure")):
            with self.assertRaisesRegex(RuntimeError, "injected head failure"):
                engine.predict([row])
        self.assertEqual(engine.entries, [])
        self.assertEqual(engine.pending, [])
        self.assertIsNone(engine.active_cache)
        with patch.object(self.predictor.model.backbone, "forward", side_effect=RuntimeError("injected attention failure")):
            with self.assertRaisesRegex(RuntimeError, "injected attention failure"):
                engine.predict([row])
        self.assertEqual(engine.entries, [])
        self.assertEqual(self.predictor.model.backbone.config._attn_implementation, "sdpa")
        compare(self, [row], engine.predict([row]), self.reference([row]), 1e-5)


@unittest.skipUnless(os.environ.get("JEVBENCH_CUDA_TEST") == "1", "Set JEVBENCH_CUDA_TEST=1 on GPU host")
class CudaPrefixTests(unittest.TestCase):
    def test_default_allocator_only_mode_preserves_both_cached_policies(self):
        from jevbench.cached_prefix import CachedPrefixExecutor
        from jevbench.memory import CudaMonitor, MemoryLedger
        from jevbench.runner import replay, batches
        monitor, ledger = CudaMonitor(os.environ.get("GPU_DEVICE", "cuda:0")), MemoryLedger()
        executor = CachedPrefixExecutor({"checkpoint_dir": str(CHECKPOINT), "batch_questions": 1}, ledger)
        rows = diagnostic_requests()
        payload, mapping = pack_requests(rows)
        expected = unpack_response(rows, mapping, executor.predictor.predict(payload, batch_questions=1))
        try:
            self.assertFalse(executor.metadata()["memory_components"])
            self.assertEqual(executor.handles, [])
            for policy in ("state-only", "blind"):
                executor.clear_request_cache()
                executor.execution.sharing = policy
                for row in rows:
                    compare(self, [row], executor.predict_batch([row]), {row["id"]: expected[row["id"]]}, 1e-5)
                    repeated = copy.deepcopy(row)
                    repeated["id"] += "-repeated"
                    compare(self, [repeated], executor.predict_batch([repeated]),
                            {repeated["id"]: expected[row["id"]]}, 1e-5)
                    self.assertGreater(executor.execution.trace[-1]["reused_tokens"], 0)
                result = replay(batches(rows, 1), executor, monitor, ledger)
                self.assertTrue(result["complete"])
                self.assertGreater(result["memory"]["peak_allocated_bytes"], 0)
                self.assertEqual(result["memory_accounting"]["status"], "not_instrumented")
        finally:
            executor.clear_request_cache()
            monitor.close()

    def test_full_checkpoint_fp32_bf16_equivalence_and_memory_cleanup(self):
        from jevbench.cached_prefix import CachedPrefixExecutor
        from jevbench.memory import CudaMonitor, MemoryLedger
        from jevbench.runner import replay, batches
        monitor = CudaMonitor(os.environ.get("GPU_DEVICE", "cuda:0"))
        ledger = MemoryLedger()
        executor = CachedPrefixExecutor({"checkpoint_dir": str(CHECKPOINT), "batch_questions": 2,
                                         "memory_components": True}, ledger)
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
                    executor.clear_request_cache()
                    actual = {}
                    for row in rows:
                        actual.update(executor.predict_batch([row]))
                    error = compare(self, rows, actual, expected, atol)
                    print(f"P1 diagnostic {precision} questions={microbatch}: max probability error={error:.8g}", flush=True)
                    self.assertIsNone(executor.execution.active_cache)
            result = replay(batches(rows, 1), executor, monitor, ledger)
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
