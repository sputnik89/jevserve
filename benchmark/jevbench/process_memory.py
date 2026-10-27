"""Optional NVML sampling of this worker's process footprint on one GPU."""

import os
import threading


class ProcessMemorySampler:
    """Use a GPU UUID, never assume CUDA and NVML ordinal numbers match.

    Missing NVML support is recorded as unavailable, not as zero usage.
    Sampling is diagnostic: it can miss short peaks and is not a memory cap.
    """
    def __init__(self, uuid, interval_seconds=0.1, nvml_module=None, pid=None):
        self.interval = interval_seconds
        self.pid = os.getpid() if pid is None else pid
        self.uuid = str(uuid) if uuid else None
        self.nvml = None
        self.thread = None
        self.stop_event = threading.Event()
        self.peak = None
        self.samples = 0
        self.error = None
        try:
            if not self.uuid:
                raise RuntimeError("CUDA device UUID unavailable; cannot safely map NVML device")
            if nvml_module is None:
                import pynvml as nvml_module
            nvml_module.nvmlInit()
            self.nvml = nvml_module
            self.handle = self.nvml.nvmlDeviceGetHandleByUUID(self.uuid)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            if self.nvml is not None:
                self.nvml.nvmlShutdown()
                self.nvml = None

    def _sample(self):
        try:
            rows = self.nvml.nvmlDeviceGetComputeRunningProcesses(self.handle)
            row = next((r for r in rows if r.pid == self.pid), None)
            size = row.usedGpuMemory if row is not None else None
            # NVML may expose unavailable as None or the unsigned-long-long sentinel.
            if type(size) is not int or size < 0 or size >= (1 << 64) - 1:
                raise RuntimeError("Current process GPU memory is unavailable")
            self.peak = size if self.peak is None else max(self.peak, size)
            self.samples += 1
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def start(self):
        self.peak, self.samples = None, 0
        if self.nvml is None:
            return
        self.error = None
        self.stop_event.clear()
        self._sample()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread is not None:
            self.stop_event.set()
            self.thread.join(timeout=1)
            if self.thread.is_alive():
                raise RuntimeError("NVML sampler failed to stop; discard this worker")
            self.thread = None
            self._sample()
        return self.report()

    def report(self):
        return {"status": "sampled" if self.samples and self.error is None else
                          "partial" if self.samples else "unavailable",
                "peak_bytes": self.peak, "samples": self.samples, "error": self.error,
                "interval_seconds": self.interval, "pid": self.pid, "device_uuid": self.uuid,
                "boundary": "Current worker PID only; no child processes. May miss short peaks. "
                            "Overlaps allocator counters; never add these readings together."}

    def close(self):
        self.stop()
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
            self.nvml = None
