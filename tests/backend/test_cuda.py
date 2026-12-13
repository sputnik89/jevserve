"""Opt-in acceptance check on the actual GPU and full pinned checkpoint."""

import os
import unittest
from pathlib import Path

from backend.contract import loads, model_input, validate_response
from backend.paths import checkpoint_dir

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.environ.get("JEVBENCH_CUDA_TEST") == "1", "Set JEVBENCH_CUDA_TEST=1 on the GPU host")
class CudaCheckpointTests(unittest.TestCase):
    def test_p0_matches_unwrapped_upstream_and_records_real_memory(self):
        from backend.utils.memory import CudaMonitor, MemoryLedger
        from backend.model.nanojev import NanoJevExecutor, pack_requests, unpack_response
        from backend.runner import replay, batches
        rows = [model_input(loads(s)) for s in (ROOT / "tests/fixtures/requests.jsonl").read_text().splitlines()]
        device = os.environ.get("GPU_DEVICE", "cuda:0")
        monitor, ledger = CudaMonitor(device), MemoryLedger()
        try:
            executor = NanoJevExecutor({"checkpoint_dir": str(checkpoint_dir()),
                                       "precision": "bf16", "batch_questions": 4}, ledger)
            payload, mapping = pack_requests(rows)
            reference = unpack_response(rows, mapping, executor.predictor.predict(payload, batch_questions=4))
            actual = executor.predict_batch(rows)
            for row in rows:
                self.assertEqual(validate_response(row, actual[row["id"]]), validate_response(row, reference[row["id"]]))
                self.assertEqual(actual[row["id"]], reference[row["id"]])
            result = replay(batches(rows, 2), executor, monitor, ledger)
            self.assertTrue(result["complete"])
            self.assertEqual(result["completed_requests"], 3)
            self.assertGreater(result["memory"]["peak_allocated_bytes"], 0)
            self.assertGreaterEqual(result["memory"]["peak_reserved_bytes"], result["memory"]["peak_allocated_bytes"])
            self.assertFalse(executor.metadata()["memory_components"])
            self.assertEqual(executor.handles, [])
            self.assertEqual(result["memory_accounting"]["status"], "not_instrumented")
        finally:
            monitor.close()


if __name__ == "__main__":
    unittest.main()
