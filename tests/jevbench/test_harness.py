import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from types import SimpleNamespace
from unittest.mock import patch

from jevbench.cli import verify
from jevbench.contract import loads, model_input, read_json, validate_request, validate_response, write_json
from jevbench.executors import DemoExecutor
from jevbench.memory import CpuMonitor, CudaMonitor, MemoryLedger
from jevbench.process_memory import ProcessMemorySampler
from jevbench.runner import accuracy, batches, replay, run, summarize
from jevbench.workloads import freeze, import_jsonl, load_workload, synthetic_rows

ROOT = Path(__file__).resolve().parents[2]


def examples():
    return [loads(s) for s in (ROOT / "tests/fixtures/requests.jsonl").read_text().splitlines()]


class Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = examples()

    def workload(self):
        path = self.root / "workload"
        freeze(self.rows, path, {"kind": "test"})
        return path

    def demo_run(self, name, size=1, workload=None):
        return run(workload or self.root / "workload", self.root / name,
                   "jevbench.executors:demo", device="cpu", batch_size=size, warmup=1, repeats=2)


class ContractTests(Workspace):
    def test_gold_and_dataset_metadata_never_enter_executor_input(self):
        row = self.rows[0]
        row["metadata"] = {"answer": "secret", "source": "held-out"}
        request = model_input(row)
        self.assertEqual(set(request), {"id", "states"})
        request["states"][0]["text"] = "changed"
        self.assertNotEqual(row["states"][0]["text"], "changed")

    def test_duplicate_keys_and_nonfinite_json_rejected(self):
        for text in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                loads(text)

    def test_partial_gold_and_duplicate_question_ids_rejected(self):
        row = self.rows[2]
        row["gold"]["s0"].pop("q1")
        with self.assertRaises(ValueError):
            validate_request(row)
        row = examples()[2]
        row["states"][0]["questions"][1]["id"] = "q0"
        with self.assertRaises(ValueError):
            validate_request(row)

    def test_decoding_ties_are_frozen(self):
        for row, expected in ((self.rows[0], "four"), (self.rows[1], "true")):
            q = row["states"][0]["questions"][0]
            response = {"s0": {q["id"]: {c["id"]: 0.5 for c in q["candidates"]}}}
            self.assertEqual(validate_response(row, response)["s0"][q["id"]], expected)

    def test_bad_probabilities_and_missing_question_rejected(self):
        row = self.rows[0]
        demo = DemoExecutor({}, None)
        response = demo.predict_batch([row])[row["id"]]
        for value in (float("nan"), -0.5, True, 0.7):
            broken = copy.deepcopy(response)
            broken["s0"]["q0"]["four"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_response(row, broken)
        with self.assertRaises(ValueError):
            validate_response(self.rows[2], {"s0": {}})


class WorkloadTests(Workspace):
    def test_import_records_source_and_detects_modified_requests(self):
        target = self.root / "workload"
        manifest = import_jsonl(ROOT / "tests/fixtures/requests.jsonl", target, {"split": "test"})
        rows, loaded = load_workload(target)
        self.assertEqual(rows, self.rows)
        self.assertEqual(loaded, manifest)
        self.assertEqual(manifest["labeled_request_count"], 3)
        self.assertEqual(len(manifest["provenance"]["source_sha256"]), 64)
        with (target / "requests.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_workload(target)

    def test_no_overwrite_or_duplicate_requests(self):
        path = self.workload()
        with self.assertRaises(FileExistsError):
            freeze(self.rows, path, {})
        with self.assertRaisesRegex(ValueError, "Duplicate request"):
            freeze([self.rows[0], self.rows[0]], self.root / "duplicate", {})
        self.assertFalse((self.root / "duplicate").exists())

    def test_synthetic_is_seeded_unlabeled_and_word_sized(self):
        rows = list(synthetic_rows(samples=1))
        self.assertEqual(len(rows), 27)
        self.assertEqual(rows, list(synthetic_rows(samples=1)))
        self.assertNotEqual(rows, list(synthetic_rows(samples=1, seed=1)))
        self.assertTrue(all(r["gold"] is None and not r["metadata"]["token_calibrated"] for r in rows))
        self.assertEqual(len(rows[0]["states"][0]["text"].split()), 64)
        self.assertIsNone(accuracy(rows, {})["request_accuracy"])


class ReplayTests(Workspace):
    def measure(self, executor, batch_size=1):
        tick = iter([10.0, 12.0])
        return replay(batches([model_input(r) for r in self.rows], batch_size),
                      executor, CpuMonitor(), MemoryLedger(), lambda: next(tick))

    def test_whole_payload_throughput_and_exact_match_accuracy(self):
        result = self.measure(DemoExecutor({}, None), batch_size=2)
        self.assertEqual(result["completed_requests"], 3)
        self.assertEqual(result["request_throughput_rps"], 1.5)
        self.assertEqual(accuracy(self.rows, result["records"]),
                         {"request_accuracy": 1 / 3, "correct_requests": 1, "labeled_requests": 3})
        self.assertIsNone(result["memory"]["peak_allocated_bytes"])

    def test_exception_keeps_elapsed_time_and_missing_requests_in_denominator(self):
        class Failing(DemoExecutor):
            calls = 0

            def predict_batch(self, requests):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("out of memory")
                return super().predict_batch(requests)

        result = self.measure(Failing({}, None))
        self.assertFalse(result["complete"])
        self.assertEqual(result["attempted_requests"], 3)
        self.assertEqual(result["completed_requests"], 1)
        self.assertEqual(result["request_throughput_rps"], 0.5)
        self.assertEqual(accuracy(self.rows, result["records"])["labeled_requests"], 3)
        self.assertEqual(accuracy(self.rows, result["records"])["request_accuracy"], 1 / 3)
        self.assertIn("out of memory", result["replay_error"])

    def test_partial_response_not_counted_as_completion(self):
        class Partial(DemoExecutor):
            def predict_batch(self, requests):
                response = super().predict_batch(requests)
                for r in requests:
                    if len(r["states"][0]["questions"]) > 1:
                        response[r["id"]]["s0"].pop("q1")
                return response

        result = self.measure(Partial({}, None))
        self.assertFalse(result["complete"])
        self.assertEqual(result["completed_requests"], 2)
        self.assertEqual(accuracy(self.rows, result["records"])["request_accuracy"], 1 / 3)

    def test_cache_clear_per_batch_and_at_replay_boundary(self):
        class Tracked(DemoExecutor):
            clears = 0

            def clear_request_cache(self):
                self.clears += 1

        executor = Tracked({}, None)
        self.measure(executor, 2)
        self.assertEqual(executor.clears, 3)

    def test_accuracy_repetitions_are_not_extra_samples(self):
        result = self.measure(DemoExecutor({}, None))
        summary = summarize(self.rows, [result] * 5)
        self.assertEqual(summary["accuracy_counts"]["labeled_requests"], 3)
        self.assertEqual(set(summary["metrics"]), {"request_throughput_rps", "peak_allocated_gpu_gib", "request_accuracy"})
        self.assertIsNone(summary["validation"]["budget_satisfied"])
        self.assertFalse(summary["validation"]["winner_eligible"])


class MemoryTests(unittest.TestCase):
    @staticmethod
    def storage(sid, size, category="request_state"):
        return {"storage_id": sid, "bytes": size, "category": category}

    def test_shared_storage_counted_once_and_peaks_are_simultaneous(self):
        ledger = MemoryLedger()
        shared = self.storage("shared", 100)
        ledger.capture([shared, shared, self.storage("temp", 10, "temporary")])
        ledger.capture([self.storage("temp", 90, "temporary")])
        peak = ledger.report()["at_peak_reported_storage"]
        self.assertEqual(peak["accounted_bytes"], 110)
        self.assertEqual(peak["components_bytes"]["temporary"], 10)

    def test_preallocated_capacity_does_not_disappear_when_occupancy_falls(self):
        ledger = MemoryLedger()
        pool = self.storage("pool", 800)
        ledger.capture([pool], [{"storage_id": "pool", "capacity_bytes": 800,
                                "occupied_bytes": 600, "useful_bytes": 560}])
        ledger.capture([pool], [{"storage_id": "pool", "capacity_bytes": 800,
                                "occupied_bytes": 300, "useful_bytes": 280,
                                "bytes_without_sharing": 560}])
        ledger.reset()  # next replay retains the existing allocation and occupancy
        report = ledger.report()
        self.assertEqual(report["at_peak_reported_storage"]["accounted_bytes"], 800)
        occupancy = report["at_peak_reported_pool_occupancy"]
        self.assertEqual(occupancy["occupied_bytes"], 300)
        self.assertEqual(occupancy["snapshot"]["pools"][0]["free_bytes"], 500)
        self.assertEqual(occupancy["snapshot"]["pools"][0]["assigned_padding_or_reservation_bytes"], 20)

    def test_inconsistent_physical_accounting_rejected(self):
        ledger = MemoryLedger()
        with self.assertRaises(ValueError):
            ledger.capture([self.storage("x", 1), self.storage("x", 2)])
        with self.assertRaises(ValueError):
            ledger.capture([self.storage("p", 100)], [{"storage_id": "p", "capacity_bytes": 100,
                                                      "occupied_bytes": 101, "useful_bytes": 99}])
        self.assertEqual(ledger.report()["status"], "not_instrumented")

    def test_cpu_does_not_invent_memory_or_support_gpu_budget(self):
        self.assertIsNone(CpuMonitor().read()["peak_allocated_bytes"])
        with self.assertRaises(ValueError):
            CpuMonitor(100)

    def test_cuda_budget_peak_reset_and_reserved_capacity_check(self):
        events = []
        cuda = SimpleNamespace(
            is_available=lambda: True,
            set_device=lambda d: events.append("select"),
            get_device_properties=lambda d: SimpleNamespace(name="mock", total_memory=1000),
            memory=SimpleNamespace(set_per_process_memory_fraction=lambda f, d: events.append(("budget", f))),
            synchronize=lambda d: events.append("sync"),
            memory_allocated=lambda d: 400,
            reset_peak_memory_stats=lambda d: events.append("reset"),
            max_memory_allocated=lambda d: 500,
            max_memory_reserved=lambda d: 700,
        )
        torch = SimpleNamespace(cuda=cuda, device=lambda d: SimpleNamespace(type="cuda"),
                                __version__="mock", version=SimpleNamespace(cuda="mock"))
        monitor = CudaMonitor("cuda:0", 600, torch)
        self.assertEqual(events, ["select", ("budget", 0.6)])
        monitor.start()
        self.assertEqual(events[-2:], ["sync", "reset"])
        result = monitor.read()
        self.assertEqual(result["peak_allocated_bytes"], 500)  # no subtraction of persistent baseline
        self.assertEqual(result["baseline_allocated_bytes"], 400)
        self.assertFalse(result["budget_satisfied"])

    def test_process_sampler_selects_pid_and_uuid_and_reports_sampled_peak(self):
        events = []
        sizes = iter([300, 700])
        nvml = SimpleNamespace(
            nvmlInit=lambda: events.append("init"),
            nvmlShutdown=lambda: events.append("shutdown"),
            nvmlDeviceGetHandleByUUID=lambda uuid: events.append(uuid) or "handle",
            nvmlDeviceGetComputeRunningProcesses=lambda handle: [
                SimpleNamespace(pid=9, usedGpuMemory=9999),
                SimpleNamespace(pid=8, usedGpuMemory=next(sizes))],
        )
        sampler = ProcessMemorySampler("GPU-test", interval_seconds=10, nvml_module=nvml, pid=8)
        sampler.start()
        result = sampler.stop()
        sampler.close()
        self.assertEqual(result["peak_bytes"], 700)
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["status"], "sampled")
        self.assertEqual(events, ["init", "GPU-test", "shutdown"])

    def test_process_memory_unavailable_is_not_zero(self):
        sampler = ProcessMemorySampler(None)
        sampler.start()
        result = sampler.stop()
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["peak_bytes"])
        sampler.close()


class IntegrationTests(Workspace):
    def test_run_artifacts_and_equivalence_across_batch_sizes(self):
        self.workload()
        reference = self.demo_run("reference")
        candidate = self.demo_run("candidate", 2)
        self.assertEqual(candidate["metrics"]["request_accuracy"], 1 / 3)
        self.assertTrue(reference["executor"]["demo_only"])
        self.assertGreater(candidate["metrics"]["request_throughput_rps"], 0)
        self.assertIsNone(candidate["metrics"]["peak_allocated_gpu_gib"])
        report = verify(self.root / "candidate", self.root / "reference", self.root / "equivalence.json", 0)
        self.assertTrue(report["passed"])
        self.assertIn("not model benchmark", (self.root / "candidate/scorecard.md").read_text())
        run_info = read_json(self.root / "candidate/run.json")
        self.assertIn("contract.py", run_info["harness_sources"])
        self.assertEqual(run_info["workload_manifest"]["request_count"], 3)
        with self.assertRaises(FileExistsError):
            self.demo_run("reference")

    def test_verification_catches_probability_drift_without_answer_drift(self):
        self.workload()
        self.demo_run("reference")
        self.demo_run("candidate")
        path = self.root / "candidate/replay-000.json"
        data = read_json(path)
        record = next(iter(data["records"].values()))
        probs = record["response"]["s0"]["q0"]
        keys = list(probs)
        probs[keys[0]], probs[keys[1]] = 0.9, 0.1
        write_json(path, data)
        report = verify(self.root / "candidate", self.root / "reference", self.root / "verify.json", 0.01)
        self.assertFalse(report["passed"])
        self.assertEqual(report["failures"][0]["reason"], "distribution_changed")

    def test_setup_failure_is_preserved_without_fake_metrics(self):
        self.workload()
        with self.assertRaises(ValueError):
            run(self.root / "workload", self.root / "fail", "jevbench.executors:demo", device="cpu", budget_bytes=1)
        failure = read_json(self.root / "fail/failure.json")
        self.assertIsNone(failure["metrics"])
        self.assertFalse(failure["winner_eligible"])

    def test_model_receives_no_labels_and_warmup_is_not_a_timing_replay(self):
        self.workload()
        class Spy(DemoExecutor):
            calls = 0

            def predict_batch(self, requests):
                self.calls += 1
                for row in requests:
                    if set(row) != {"id", "states"}:
                        raise AssertionError("leaked labels or metadata")
                return super().predict_batch(requests)

        spy = Spy({}, None)
        with patch("jevbench.runner.load_factory", return_value=lambda config, ledger: spy):
            summary = self.demo_run("spy", 2)
        self.assertEqual(spy.calls, 6)  # 2 batches x (1 warmup + 2 measured)
        self.assertEqual(summary["replay_count"], 2)

    def test_sweep_launches_isolated_runs_and_keeps_only_three_metrics(self):
        path = self.workload()
        target = self.root / "sweep"
        result = subprocess.run([sys.executable, "-m", "jevbench", "sweep", "--workload", str(path),
                                 "--out", str(target), "--executor", "jevbench.executors:demo", "--device", "cpu",
                                 "--batch-sizes", "1,2,4,8", "--warmup", "0", "--repeats", "1"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        index = read_json(target / "sweep.json")
        self.assertEqual({r["batch_size"] for r in index["runs"]}, {1, 2, 4, 8})
        for row in index["runs"]:
            self.assertEqual(len(row["metrics"]), 3)
            self.assertTrue((target / row["directory"] / "run.json").is_file())


if __name__ == "__main__":
    unittest.main()
