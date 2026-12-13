"""Pinned NanoJev P0: ordinary padded paths and the original decision heads."""

import hashlib
import importlib.util
from pathlib import Path

from backend.contract import canonical, digest, read_json
from backend.paths import checkpoint_dir


def release_lock():
    return read_json(Path(__file__).with_name("nanojev-release.json"))


def verify_bundle(root, metadata_only=False):
    root = Path(root).expanduser().resolve()
    lock = release_lock()
    checked = {}
    for entry in lock["files"]:
        name = entry["path"]
        if metadata_only and name == "best.safetensors":
            continue
        path = root / name
        if not path.is_file() or path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Pinned NanoJev file missing or modified: {path}; run download-model")
        checked[name] = entry["sha256"]
    return checked


def download_model(out, metadata_only=False):
    from huggingface_hub import snapshot_download
    lock = release_lock()
    names = [e["path"] for e in lock["files"] if not metadata_only or e["path"] != "best.safetensors"]
    snapshot_download(repo_id=lock["repo_id"], revision=lock["revision"], token=False,
                      local_dir=str(Path(out).expanduser().resolve()), allow_patterns=names)
    checked = verify_bundle(out, metadata_only)
    return {"revision": lock["revision"], "verified_files": len(checked), "weights_present": not metadata_only}


def load_upstream(root):
    path = Path(root) / "source/scripts/predict_toy_decisions.py"
    spec = importlib.util.spec_from_file_location("jevbench_pinned_nanojev_predictor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bundle_hash(hashes, prefix):
    selected = {k: hashes[k] for k in sorted(hashes) if k.startswith(prefix)}
    return hashlib.sha256(canonical(selected).encode()).hexdigest()


def pack_requests(requests):
    """Co-batch native states while keeping a lossless map to original request IDs."""
    states, mapping = [], {}
    for ri, request in enumerate(requests):
        for si, state in enumerate(request["states"]):
            native_id = f"r{ri}s{si}"
            questions = {}
            for q in state["questions"]:
                questions[q["id"]] = {"type": q["kind"], "instructions": q["instructions"],
                                      "criteria": {c["id"]: c["text"] for c in q["candidates"]}}
            states.append({"id": native_id, "state": state["text"], "questions": questions})
            mapping[native_id] = (request["id"], state["id"])
    return {"states": states}, mapping


def unpack_response(requests, mapping, response):
    output = {r["id"]: {} for r in requests}
    seen = set()
    for state in response["states"]:
        native_id = state["id"]
        if native_id in seen or native_id not in mapping:
            raise ValueError("Unexpected/duplicate state in NanoJev response")
        seen.add(native_id)
        rid, sid = mapping[native_id]
        output[rid][sid] = {qid: answer["probabilities"] for qid, answer in state["answers"].items()}
    if seen != set(mapping):
        raise ValueError("NanoJev omitted a state")
    return output


class NanoJevExecutor:
    def __init__(self, config, ledger):
        allowed = {"checkpoint_dir", "precision", "max_length", "batch_questions", "seed", "memory_components"}
        if set(config) - allowed:
            raise ValueError("Unknown NanoJev settings: " + str(set(config) - allowed))
        self.memory_components = config.get("memory_components", False)
        if type(self.memory_components) is not bool:
            raise ValueError("memory_components must be Boolean")
        root = Path(config.get("checkpoint_dir", checkpoint_dir())).expanduser().resolve()
        self.hashes = verify_bundle(root)  # hash actual weights/source before import or model loading
        self.batch_questions = config.get("batch_questions", 4)
        if type(self.batch_questions) is not int or self.batch_questions < 0:
            raise ValueError("batch_questions must be a nonnegative integer; 0 means all questions")
        self.precision = config.get("precision", "bf16")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError("precision must be bf16 or fp32")
        self.seed = config.get("seed", 0)
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("NanoJev P0 requires CUDA; no CPU fallback is used")
        torch.manual_seed(self.seed)
        self.device = f"cuda:{torch.cuda.current_device()}"
        self.upstream = load_upstream(root)
        self.predictor = self.upstream.DecisionPredictor(
            str(root), device_name=self.device, precision=self.precision,
            max_length=config.get("max_length"), disable_native_triton=True)
        self.ledger, self.torch = ledger, torch
        # Deduplicate real parameter/buffer backing storages, including aliases.
        physical = {}
        for tensor in list(self.predictor.model.parameters()) + list(self.predictor.model.buffers()):
            if tensor.device.type == "cuda":
                storage = tensor.untyped_storage()
                key = str(storage.data_ptr())
                physical[key] = {"storage_id": "model:" + key, "category": "model_and_persistent",
                                 "bytes": storage.nbytes()}
        self.persistent = list(physical.values())
        self.persistent_bytes = sum(s["bytes"] for s in self.persistent)
        # Observe coarse boundaries, not every transformer operation. The allocator
        # high-water mark remains authoritative; hooks do not claim its exact breakdown.
        self.handles = []
        if self.memory_components:
            for module in (self.predictor.model.backbone, self.predictor.model):
                self.handles.append(module.register_forward_pre_hook(lambda m, args: self._capture()))
                self.handles.append(module.register_forward_hook(lambda m, args, result: self._capture()))
        self._capture()

    def _capture(self):
        if not self.memory_components:
            return
        live = self.torch.cuda.memory_allocated(self.device)
        residual = live - self.persistent_bytes
        if residual < 0:
            raise RuntimeError("Model storage exceeds allocator live bytes; accounting boundary invalid")
        storages = list(self.persistent)
        if residual:
            storages.append({"storage_id": "p0:other-live-allocator-storage", "category": "temporary",
                             "bytes": residual})
        self.ledger.capture(storages)

    def metadata(self):
        lock = release_lock()
        return {"name": "nanojev-p0", "demo_only": False, "device": self.device,
                "source_revision": lock["revision"], "model_repo": lock["repo_id"],
                "checkpoint_sha256": self.hashes["best.safetensors"],
                "tokenizer_sha256": bundle_hash(self.hashes, "tokenizer/"),
                "source_files": {k: v for k, v in self.hashes.items() if k.startswith("source/")},
                "precision": {"parameter_storage": "float32", "compute": self.precision, "tf32": False},
                "max_length": self.predictor.limit, "batch_questions": self.batch_questions,
                "seed": self.seed, "temperature": 1.0, "prefix_sharing": False,
                "memory_components": self.memory_components,
                "execution": "Pinned upstream DecisionPredictor; all candidates of a question stay together",
                "boolean_decoding": "Harness p(true)>=0.5; native value field is ignored",
                "memory_accounting": ("Allocator peaks and optional NVML sampling; component snapshots not instrumented"
                                     if not self.memory_components else
                                     "Physical model storages + remaining live allocator bytes at model/backbone "
                                     "boundaries. P0 has no retained request cache/pool. Temporary includes "
                                     "unattributed allocator storage; internal transient peaks may be missed.")}

    def predict_batch(self, requests):
        payload, mapping = pack_requests(requests)
        response = self.predictor.predict(payload, batch_questions=self.batch_questions, temperature=1.0)
        return unpack_response(requests, mapping, response)

    def clear_request_cache(self):
        # P0 holds no request cache. Do not empty the CUDA caching allocator.
        self._capture()


def p0(config, ledger):
    return NanoJevExecutor(config, ledger)
