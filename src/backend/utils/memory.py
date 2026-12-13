"""CUDA allocation accounting plus explicit executor-owned pool occupancy."""

import copy

from backend.utils.process_memory import ProcessMemorySampler


GIB = 1024 ** 3


def _bytes(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(name + " must be a nonnegative integer")


class MemoryLedger:
    """Executor reports simultaneous physical-storage snapshots, never estimates.

    Call capture at allocation/release and pool-occupancy transitions. Every call
    replaces the entire current snapshot. Shared views use the same storage_id.
    This hook cannot discover unreported allocations or guarantee CUDA peak timing.
    """
    def __init__(self):
        self.current = None
        self.reset()

    def reset(self):
        self.count = 0
        self.at_peak = None
        self.pool_peak = None
        if self.current is not None:
            self._observe(self.current)

    def capture(self, storages, pools=()):
        unique = {}
        categories = {"model_and_persistent": 0, "request_state": 0, "temporary": 0}
        for entry in storages:
            sid, category, size = entry["storage_id"], entry["category"], entry["bytes"]
            if not isinstance(sid, str) or not sid or category not in categories:
                raise ValueError("Invalid storage identity or category")
            _bytes(size, "storage bytes")
            if sid in unique:
                if unique[sid] != entry:
                    raise ValueError("Conflicting accounting for shared physical storage")
                continue
            unique[sid] = copy.deepcopy(entry)
            categories[category] += size
        seen = set()
        pool_rows = []
        for pool in pools:
            sid = pool["storage_id"]
            if sid in seen or sid not in unique or unique[sid]["category"] != "request_state":
                raise ValueError("Each pool must name one distinct request-state backing allocation")
            seen.add(sid)
            capacity, occupied, useful = (pool[k] for k in ("capacity_bytes", "occupied_bytes", "useful_bytes"))
            for n in (capacity, occupied, useful):
                _bytes(n, "pool bytes")
            if not useful <= occupied <= capacity or capacity != unique[sid]["bytes"]:
                raise ValueError("Pool occupancy must fit its recorded physical capacity")
            row = dict(pool, free_bytes=capacity - occupied, assigned_padding_or_reservation_bytes=occupied - useful)
            logical = pool.get("bytes_without_sharing")
            if logical is not None:
                _bytes(logical, "bytes_without_sharing")
                if logical < useful:
                    raise ValueError("No-sharing storage cannot be smaller than useful physical storage")
            pool_rows.append(row)
        snapshot = {"components_bytes": categories, "accounted_bytes": sum(categories.values()), "pools": pool_rows}
        self.current = copy.deepcopy(snapshot)
        self._observe(snapshot)

    def _observe(self, snapshot):
        self.count += 1
        if self.at_peak is None or snapshot["accounted_bytes"] > self.at_peak["accounted_bytes"]:
            self.at_peak = copy.deepcopy(snapshot)
        occupied = sum(p["occupied_bytes"] for p in snapshot["pools"])
        if self.pool_peak is None or occupied > self.pool_peak["occupied_bytes"]:
            self.pool_peak = {"occupied_bytes": occupied, "snapshot": copy.deepcopy(snapshot)}

    def report(self):
        return {"status": "executor_reported" if self.at_peak is not None else "not_instrumented",
                "snapshot_count": self.count, "at_peak_reported_storage": self.at_peak,
                "at_peak_reported_pool_occupancy": self.pool_peak,
                "boundary": "Simultaneous executor-reported storage; not necessarily the allocator peak. "
                            "Pool capacity is already counted in request_state, never added twice."}


class CpuMonitor:
    def __init__(self, budget_bytes=None):
        if budget_bytes is not None:
            raise ValueError("A GPU memory budget cannot be measured or enforced in CPU mode")

    def synchronize(self):
        pass

    def start(self):
        pass

    def close(self):
        pass

    def read(self):
        return {"status": "unavailable_cpu", "peak_allocated_bytes": None,
                "peak_reserved_bytes": None, "baseline_allocated_bytes": None,
                "budget_bytes": None, "budget_satisfied": None,
                "sampled_process_bytes": None}

    def metadata(self):
        return {"kind": "cpu", "gpu_memory": "unavailable; never reported as zero"}


class CudaMonitor:
    def __init__(self, device="cuda:0", budget_bytes=None, torch_module=None):
        if torch_module is None:
            import torch as torch_module
        self.torch = torch_module
        if not self.torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU demo requires explicit --device cpu")
        self.device = self.torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Expected a CUDA device")
        self.torch.cuda.set_device(self.device)
        self.properties = self.torch.cuda.get_device_properties(self.device)
        self.budget = budget_bytes
        if budget_bytes is not None:
            if not 0 < budget_bytes <= self.properties.total_memory:
                raise ValueError("Budget must be positive and no larger than visible device memory")
            # Applied before the executor/model is constructed, including pool allocations.
            self.torch.cuda.memory.set_per_process_memory_fraction(
                budget_bytes / self.properties.total_memory, self.device)
        self.baseline = None
        self.process_sampler = ProcessMemorySampler(getattr(self.properties, "uuid", None))

    def synchronize(self):
        self.torch.cuda.synchronize(self.device)

    def start(self):
        self.synchronize()
        self.baseline = self.torch.cuda.memory_allocated(self.device)
        self.torch.cuda.reset_peak_memory_stats(self.device)
        self.process_sampler.start()

    def read(self):
        process = self.process_sampler.stop()
        allocated = self.torch.cuda.max_memory_allocated(self.device)
        reserved = self.torch.cuda.max_memory_reserved(self.device)
        return {"status": "measured", "peak_allocated_bytes": allocated,
                "peak_reserved_bytes": reserved, "baseline_allocated_bytes": self.baseline,
                "budget_bytes": self.budget,
                "budget_satisfied": reserved <= self.budget if self.budget is not None else None,
                "sampled_process_bytes": process["peak_bytes"], "process_sampling": process,
                "boundary": "PyTorch allocator only. Non-PyTorch allocations and process footprint "
                            "require the separate sampled-process reading; not a device-wide capacity guarantee."}

    def close(self):
        self.process_sampler.close()

    def metadata(self):
        return {"kind": "cuda", "device": str(self.device), "name": self.properties.name,
                "total_device_bytes": self.properties.total_memory,
                "torch_version": self.torch.__version__, "cuda_version": self.torch.version.cuda,
                "budget_boundary": "PyTorch caching allocator reserved capacity",
                "budget_bytes": self.budget}
