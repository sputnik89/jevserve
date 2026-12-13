"""Executor API and a deliberately non-model CPU integration fixture."""

import importlib
from typing import Protocol


class Executor(Protocol):
    def metadata(self) -> dict:
        """Identity including model/source hashes, precision, device, and demo_only."""
        ...

    def predict_batch(self, requests: list) -> dict:
        """CPU JSON probabilities keyed request -> state -> question -> candidate.

        Tokenization, planning, GPU work, and conversion MUST happen in this call.
        No gold labels are supplied. Do not retain output tensors after return.
        """
        ...

    def clear_request_cache(self):
        """Drop request-specific content, preserving allocated pools/model buffers."""
        ...


def load_factory(spec):
    module, sep, name = spec.partition(":")
    if not sep or not module or not name:
        raise ValueError("Executor must be module:factory")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise ValueError("Executor factory is not callable")
    return factory


class DemoExecutor:
    """Always picks the first choice / false. For harness verification only."""
    def __init__(self, config, ledger):
        if config:
            raise ValueError("Demo executor accepts no configuration")

    def metadata(self):
        return {"name": "demo-first-candidate", "demo_only": True, "device": "cpu",
                "precision": "python_float", "model": None,
                "note": "Integration fixture, not NanoJev or AI performance evidence"}

    def clear_request_cache(self):
        pass

    def predict_batch(self, requests):
        return {r["id"]: {s["id"]: {q["id"]: {c["id"]: float(i == 0)
                    for i, c in enumerate(q["candidates"])} for q in s["questions"]}
                    for s in r["states"]} for r in requests}


def demo(config, ledger):
    return DemoExecutor(config, ledger)
