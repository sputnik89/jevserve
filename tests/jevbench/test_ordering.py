"""Evolving-state oracles, prompt permutation, paired reporting, and real execution."""

import copy
import importlib.util
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jevbench.contract import model_input, read_json, validate_request, validate_response, write_json
from jevbench.evolving_workloads import DOMAINS, evolving_rows, prepare_evolving, validate_episodes, read_phases
from jevbench.nanojev import pack_requests, unpack_response
from jevbench.ordering import ORDERS, prepare_ordered_examples, predict_ordered
from jevbench.ordering_experiment import compare_matrix, condition_directory, run_experiment
from jevbench.workloads import load_workload

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path(os.environ.get("JEVBENCH_CHECKPOINT", str(ROOT / "models/nanojev")))
HAS_RUNTIME = CHECKPOINT.is_dir() and importlib.util.find_spec("transformers") is not None


class EvolvingWorkloadTests(unittest.TestCase):
    def test_write_bursts_query_switches_and_truncated_episodes(self):
        rows = list(evolving_rows(domains=["inventory"], records=6, steps=9, episodes=1, regions=["front"],
                                  reads_per_write=1, writes_per_update=3, query_count=2, query_switch_every=2))
        validate_episodes(rows)
        self.assertEqual(len({r["metadata"]["query_id"] for r in rows}), 2)
        self.assertTrue(all(len(r["metadata"]["events_before_read"]) == 3 for r in rows[1:]))
        self.assertEqual(rows[-1]["metadata"]["state_version"], 24)
        for row in rows:
            self.assertEqual(row["metadata"]["phase"], read_phases(rows)[row["id"]]["phase"])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            validate_episodes(rows[:-1])

    def test_first_and_later_reads_track_obsolete_answers_per_query(self):
        rows = list(evolving_rows(domains=["key-value"], regions=["front"], records=6, steps=6, episodes=1))
        phases = read_phases(rows)
        self.assertIsNone(phases[rows[1]["id"]]["reads_since_answer_change"])
        for i, age in ((2, 0), (3, 1), (4, 2), (5, 3)):
            self.assertEqual(phases[rows[i]["id"]]["reads_since_answer_change"], age)
            self.assertEqual(phases[rows[i]["id"]]["obsolete_gold"], rows[0]["gold"])

    def test_oracles_from_rendered_states_and_update_semantics(self):
        rows = list(evolving_rows(records=6, steps=7, episodes=1, representations=["snapshot", "history"]))
        validate_episodes(rows)
        previous = {}
        for row in rows:
            validate_request(row)
            m, state = row["metadata"], row["states"][0]
            target = re.escape(m["target_entity"])
            pattern = {"key-value": target + r" = (\w+)", "inventory": r"Item " + target + r": stock (\d+) units; reserved (\d+) units",
                       "workflow": r"Task " + target + r": tests (\w+); review (\w+)",
                       "sensors": r"Sensor " + target + r" reports (\d+) degrees",
                       "documents": r"The delivery city for " + target + r" is (\w+)"}[m["domain"]]
            latest = re.findall(pattern, state["text"])[-1]
            expected = (str(int(latest[0]) - int(latest[1]) >= 6).lower() if m["domain"] == "inventory" else
                        str(latest == ("passed", "approved")).lower() if m["domain"] == "workflow" else
                        str(int(latest) >= 25).lower() if m["domain"] == "sensors" else latest)
            self.assertEqual(row["gold"], {"s0": {"q0": expected}})
            self.assertEqual(set(model_input(row)), {"id", "states"})
            if m["step"]:
                old = previous[m["episode_id"]]
                self.assertEqual(state["questions"], old["states"][0]["questions"])
                self.assertEqual(row["gold"] != old["gold"], m["phase"] == "first_read_after_answer_change")
                if m["representation"] == "history":
                    self.assertTrue(state["text"].startswith(old["states"][0]["text"]))
                else:
                    before = old["states"][0]["text"].splitlines()
                    after = state["text"].splitlines()
                    self.assertEqual(sum(a != b for a, b in zip(before, after)), len(m["events_before_read"]))
            previous[m["episode_id"]] = row
        self.assertEqual({r["id"]: r["metadata"]["phase"] for r in rows},
                         {rid: info["phase"] for rid, info in read_phases(rows).items()})

    def test_reproducibility_matched_conditions_and_strict_chronology(self):
        settings = dict(domains=["documents"], records=6, steps=4, episodes=1)
        rows = list(evolving_rows(**settings))
        self.assertEqual(rows, list(evolving_rows(**settings)))
        grouped = {}
        for row in rows:
            grouped.setdefault(row["metadata"]["step"], set()).add(row["gold"]["s0"]["q0"])
        self.assertTrue(all(len(values) == 1 for values in grouped.values()))
        shuffled = copy.deepcopy(rows)
        shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
        with self.assertRaises(ValueError):
            validate_episodes(shuffled)
        with self.assertRaises(ValueError):
            list(evolving_rows(records=1))
        with self.assertRaises(ValueError):
            list(evolving_rows(domains=["unknown"]))
        with self.assertRaises(ValueError):
            list(evolving_rows(domains=["documents", "documents"]))

    def test_freeze_checksums_and_metadata_are_kept_out_of_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "workload"
            prepare_evolving(p, domains=["inventory"], representations=["snapshot"], regions=["front"],
                             records=6, steps=3, episodes=1)
            rows, manifest = load_workload(p)
            self.assertEqual(manifest["labeled_request_count"], 3)
            self.assertEqual(manifest["provenance"]["kind"], "generated_evolving_states")
            self.assertNotIn("metadata", model_input(rows[1]))
            self.assertNotIn("gold", model_input(rows[1]))


class OrderingExperimentTests(unittest.TestCase):
    def test_trajectory_replay_retains_only_within_episode_and_resets_repeats(self):
        from jevbench.executors import DemoExecutor
        from jevbench.memory import MemoryLedger, CpuMonitor
        from jevbench.runner import replay, batches

        rows = list(evolving_rows(domains=["documents"], representations=["snapshot"], regions=["front"],
                                  records=6, steps=3, episodes=2))
        inputs = batches([model_input(r) for r in rows], 1)
        episodes = {r["id"]: r["metadata"]["episode_id"] for r in rows}

        class Spy(DemoExecutor):
            def __init__(self):
                self.seen, self.live = [], 0

            def clear_request_cache(self):
                self.live = 0

            def predict_batch(self, requests):
                self.seen.append(self.live)
                self.live += 1
                return super().predict_batch(requests)

        spy = Spy()
        for _ in range(2):
            result = replay(inputs, spy, CpuMonitor(), MemoryLedger(), episode_ids=episodes)
            self.assertTrue(result["complete"])
            self.assertEqual(spy.live, 0)
        self.assertEqual(spy.seen, [0, 1, 2, 0, 1, 2] * 2)

    def test_stream_requires_explicit_opt_in_and_warmup_is_cold(self):
        from jevbench.executors import DemoExecutor
        from jevbench.runner import run
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepare_evolving(root / "workload", domains=["documents"], regions=["front"],
                             records=6, steps=3, episodes=2)

            class Spy(DemoExecutor):
                def __init__(self):
                    self.seen, self.live = [], 0

                def metadata(self):
                    return {**super().metadata(), "cross_request_prefix_reuse": True}

                def clear_request_cache(self):
                    self.live = 0

                def predict_batch(self, requests):
                    self.seen.append(self.live)
                    self.live += 1
                    return super().predict_batch(requests)

            spy = Spy()
            with patch("jevbench.runner.load_factory", return_value=lambda cfg, ledger: spy):
                with self.assertRaisesRegex(ValueError, "episode-stream"):
                    run(root / "workload", root / "bad", "dummy:factory", device="cpu")
                run(root / "workload", root / "ok", "dummy:factory", device="cpu", warmup=1, repeats=2,
                    episode_stream=True)
            self.assertEqual(spy.seen, [0, 1, 2, 0, 1, 2] * 3)

    def test_isolated_demo_runs_paired_reporting_and_mismatch_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepare_evolving(root / "workload", domains=["key-value", "sensors"], representations=["snapshot"],
                             regions=["front"], records=6, steps=3, episodes=1)
            result = run_experiment(root / "workload", root / "runs", device="cpu", demo=True,
                                    warmup=1, repeats=2, by_family=True)
            self.assertTrue(result["complete"])
            self.assertEqual(len(result["groups"]), 2)
            group = root / "runs/group-000"
            report = read_json(group / "comparison.json")
            self.assertTrue(report["demo_only"])
            self.assertEqual(report["accuracy_by_group"]["all"]["reads"], 3)
            self.assertTrue(report["cache_acceptance_passed"])
            self.assertEqual(report["accuracy_by_group"]["phase:first_read_after_answer_change"]["reads"], 1)
            self.assertEqual(report["accuracy_by_group"]["phase:unchanged_state"]["reads"], 1)
            for key in "ABCD":
                self.assertIsNone(report["metrics"][key]["peak_allocated_gpu_gib"])
                self.assertEqual(len(report["metrics"][key]), 3)
            path = group / condition_directory("C") / "summary.json"
            summary = read_json(path)
            summary["config"]["batch_size"] = 7
            write_json(path, summary)
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                compare_matrix(group / "workload", group, root / "bad.json")

    def test_failed_workers_are_retained_without_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepare_evolving(root / "workload", domains=["documents"], representations=["snapshot"],
                             regions=["front"], records=6, steps=2, episodes=1)
            with patch("jevbench.ordering_experiment.subprocess.run", return_value=SimpleNamespace(
                    returncode=2, stdout="", stderr="injected worker failure")):
                report = run_experiment(root / "workload", root / "runs", demo=True, device="cpu")
            self.assertFalse(report["complete"])
            self.assertIsNone(report["groups"][0]["comparison"])
            self.assertTrue(all(r["metrics"] is None for r in report["groups"][0]["runs"]))
            self.assertIn("FAILED", (root / "runs/scorecard.md").read_text())


@unittest.skipUnless(HAS_RUNTIME, "Requires pinned source/tokenizer and model runtime")
class OrderedModelTests(unittest.TestCase):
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
        with torch.no_grad():
            model.set_output.weight.normal_(std=0.02)
        self.predictor = SimpleNamespace(model=model, tokenizer=self.tokenizer, limit=8192,
                                         device=torch.device("cpu"), precision="fp32")
        self.rows = [model_input(r) for r in evolving_rows(domains=["key-value", "inventory"],
                     representations=["snapshot"], regions=["middle"], records=6, steps=2, episodes=1)]

    def test_state_first_is_exact_upstream_and_question_first_is_only_permutation(self):
        payload, _ = pack_requests(self.rows)
        original = self.upstream.prepare_examples(payload, self.tokenizer, 8192)
        state = prepare_ordered_examples(payload, self.tokenizer, 8192, self.upstream, "state-first")
        question = prepare_ordered_examples(payload, self.tokenizer, 8192, self.upstream, "question-first")
        self.assertEqual(original, state)
        for a, b in zip(state, question):
            for pa, pb in zip(a["leaf_tokens"], b["leaf_tokens"]):
                self.assertEqual(len(pa), len(pb))
                self.assertEqual(sorted(pa), sorted(pb))
                self.assertEqual(pa[-1], self.tokenizer.eos_token_id)
                sa, sb = self.tokenizer.decode(pa), self.tokenizer.decode(pb)
                self.assertLess(sa.index("State:"), sa.index("Question type:"))
                self.assertLess(sb.index("Question type:"), sb.index("State:"))
                self.assertLess(sb.index("State:"), sb.index("Candidate:"))
                if a["type"] == "boolean":
                    self.assertLess(sb.index("True criterion:"), sb.index("State:"))

    def test_both_orders_use_original_head_without_cache_and_keep_inputs_immutable(self):
        import torch
        before = copy.deepcopy(self.rows)
        calls = []
        handle = self.predictor.model.backbone.register_forward_pre_hook(
            lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True)
        try:
            payload, mapping = pack_requests(self.rows)
            for order in ORDERS:
                actual = predict_ordered(self.predictor, self.upstream, self.rows, order, 2)
                examples = prepare_ordered_examples(payload, self.tokenizer, 8192, self.upstream, order)
                with torch.inference_mode():
                    logits, _ = self.predictor.model(examples, self.tokenizer.pad_token_id)
                for row, ex, z in zip(self.rows, examples, logits):
                    expected = z[:len(ex["candidate_ids"])].softmax(-1).tolist()
                    probs = actual[row["id"]]["s0"]["q0"]
                    for cid, p in zip(ex["candidate_ids"], expected):
                        self.assertAlmostEqual(probs[cid], p, places=6)
                    validate_response(row, actual[row["id"]])
            self.assertTrue(all(c.get("use_cache") is False and c.get("past_key_values") is None for c in calls))
            self.assertEqual(before, self.rows)
            self.predictor.limit = 4
            with patch.object(self.predictor.model, "forward") as forward:
                with self.assertRaises(ValueError):
                    predict_ordered(self.predictor, self.upstream, self.rows, "question-first", 2)
                forward.assert_not_called()
        finally:
            handle.remove()

    def test_serial_reference_recomputes_each_unpadded_path_and_preserves_set_scores(self):
        import torch
        from jevbench.serial_reference import serial_backbone
        model = self.predictor.model
        original = model.backbone
        payload, _ = pack_requests(self.rows)
        for order in ORDERS:
            examples = prepare_ordered_examples(payload, self.tokenizer, 8192, self.upstream, order)
            with torch.inference_mode():
                expected, _ = model(examples, self.tokenizer.pad_token_id)
                calls = []
                hook = original.register_forward_pre_hook(
                    lambda _, args, kw: calls.append((kw["input_ids"].tolist(), kw["use_cache"])),
                    with_kwargs=True)
                try:
                    model.backbone = serial_backbone(original)
                    actual, _ = model(examples, self.tokenizer.pad_token_id)
                finally:
                    model.backbone = original
                    hook.remove()
            self.assertEqual(calls, [([p], False) for e in examples for p in e["leaf_tokens"]])
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

    def test_cached_reads_match_each_order_across_edits_query_changes_and_capacity_limits(self):
        from jevbench.ordered_prefix import OrderedPrefixExecution
        rows = [model_input(r) for r in evolving_rows(domains=["key-value"], regions=["front"], records=6,
                    steps=7, episodes=1, query_count=2, query_switch_every=3)]
        reuse_at_write = {}
        for order in ORDERS:
            expected = [predict_ordered(self.predictor, self.upstream, [row], order, 1) for row in rows]
            for capacity in (16, 4096):
                engine = OrderedPrefixExecution(self.predictor, self.upstream, 1, order, capacity)
                for row, target in zip(rows, expected):
                    result = engine.predict([row])
                    rid = row["id"]
                    self.assertEqual(validate_response(row, result[rid]), validate_response(row, target[rid]))
                    for sid, qs in target[rid].items():
                        for qid, probs in qs.items():
                            for cid, p in probs.items():
                                self.assertLessEqual(abs(result[rid][sid][qid][cid] - p), 1e-5)
                    self.assertLessEqual(sum(len(e["tokens"]) for e in engine.entries), capacity)
                    self.assertIsNone(engine.active_cache)
                self.assertEqual(engine.trace[0]["reused_tokens"], 0)
                self.assertGreater(engine.trace[1]["reused_tokens"], 0)
                for read in engine.trace:
                    for path in read["paths"]:
                        if path["reused_tokens"]:
                            self.assertLess(path["source_request_sequence"], read["request_sequence"])
                            self.assertNotEqual(path["source_request_id"], read["request_id"])
                if capacity == 4096:
                    reuse_at_write[order] = engine.trace[2]["reused_tokens"]
                engine.clear()
                engine.predict([rows[0]])
                self.assertEqual(engine.trace[-1]["reused_tokens"], 0)
                with patch("jevbench.cached_prefix.decision_logits", side_effect=RuntimeError("injected")):
                    with self.assertRaisesRegex(RuntimeError, "injected"):
                        engine.predict([rows[1]])
                self.assertEqual(engine.entries, [])
                self.assertIsNone(engine.active_cache)
                self.assertEqual(engine.pending, [])
        self.assertGreater(reuse_at_write["question-first"], reuse_at_write["state-first"])


@unittest.skipUnless(os.environ.get("JEVBENCH_CUDA_TEST") == "1", "Set JEVBENCH_CUDA_TEST=1 on GPU host")
class OrderedCudaTests(unittest.TestCase):
    def test_full_checkpoint_streaming_prefix_matches_independent_for_both_orders(self):
        from jevbench.memory import MemoryLedger
        from jevbench.ordered_prefix import OrderingPrefixExecutor

        executor = OrderingPrefixExecutor({"checkpoint_dir": str(CHECKPOINT), "batch_questions": 1,
                                            "cache_tokens": 128}, MemoryLedger())
        rows = [model_input(r) for r in evolving_rows(domains=["key-value", "sensors"], regions=["front"],
                                                    records=6, steps=5, episodes=1)]
        for order in ORDERS:
            executor.order = executor.execution.order = order
            executor.clear_request_cache()
            for row in rows:
                expected = predict_ordered(executor.predictor, executor.upstream, [row], order, 1)
                actual = executor.predict_batch([row])
                rid = row["id"]
                self.assertEqual(validate_response(row, actual[rid]), validate_response(row, expected[rid]))
                for cid, p in actual[rid]["s0"]["q0"].items():
                    self.assertLessEqual(abs(p - expected[rid]["s0"]["q0"][cid]), 1e-5)
            self.assertGreater(executor.execution_diagnostics()["path_tokens_reused"], 0)
            executor.clear_request_cache()
            self.assertIsNone(executor.execution.active_cache)

    def test_full_checkpoint_original_order_matches_p0_and_both_orders_repeat_without_cache(self):
        from jevbench.memory import MemoryLedger
        from jevbench.ordering import OrderingExecutor
        executor = OrderingExecutor({"checkpoint_dir": str(CHECKPOINT), "batch_questions": 2}, MemoryLedger())
        rows = [model_input(r) for r in evolving_rows(domains=DOMAINS, representations=["history"], regions=["front"],
                                                    records=6, steps=3, episodes=1)]
        payload, mapping = pack_requests(rows)
        expected = unpack_response(rows, mapping, executor.predictor.predict(payload, batch_questions=2))
        for order in ORDERS:
            executor.order = order
            actual = executor.predict_batch(rows)
            executor.clear_request_cache()
            repeated = executor.predict_batch(rows)
            for row in rows:
                rid = row["id"]
                self.assertEqual(validate_response(row, actual[rid]), validate_response(row, repeated[rid]))
                target = expected[rid] if order == "state-first" else repeated[rid]
                if order == "state-first":
                    self.assertEqual(validate_response(row, actual[rid]), validate_response(row, target))
                for cid, value in actual[rid]["s0"]["q0"].items():
                    self.assertLessEqual(abs(value - target["s0"]["q0"][cid]), 1e-5)
            self.assertFalse(executor.metadata()["prefix_sharing"])
            self.assertFalse(executor.metadata()["cross_request_prefix_reuse"])
        executor.clear_request_cache()
