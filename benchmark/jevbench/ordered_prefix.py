"""Exact leading-token KV reuse across reads; candidates use shared physical pages.

One bounded context-cache entry is replaced by the most recent context. Retained
KV is an HF DynamicCache; context prefill uses SDPA. Completed context KV is
copied once per read into the paged candidate pool, never once per candidate.
"""

from .cached_prefix import CachedPrefixExecutor, StatePrefixExecution, decision_logits
from .nanojev import pack_requests, unpack_response
from .ordering import ORDERS, prepare_ordered_examples


def common_prefix(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


class OrderedPrefixExecution(StatePrefixExecution):
    def __init__(self, predictor, upstream, batch_questions, order, cache_tokens=4096, capture=lambda: None):
        if order not in ORDERS or type(cache_tokens) is not int or cache_tokens < 1:
            raise ValueError("Require a valid prompt order and positive cache_tokens")
        self.cached_tokens, self.trace = [], []
        self.order, self.cache_tokens = order, cache_tokens
        super().__init__(predictor, upstream, batch_questions, capture)

    def clear(self):
        self.cached_tokens = []
        super().clear()

    def _prefill_context(self, context):
        import torch
        from transformers import DynamicCache

        reused = common_prefix(self.cached_tokens, context)
        if self.prefix_cache is None:
            self.prefix_cache = DynamicCache(config=self.predictor.model.backbone.config)
        else:
            remove = len(self.cached_tokens) - reused
            if remove:
                # Pinned transformers crop takes a negative number of tokens to remove.
                self.prefix_cache.crop(-remove)
        suffix = context[reused:]
        if suffix:
            device = self.predictor.device
            self.predictor.model.backbone(
                input_ids=torch.tensor([suffix], device=device),
                attention_mask=torch.ones((1, len(context)), dtype=torch.bool, device=device),
                position_ids=torch.arange(reused, len(context), device=device)[None, :],
                past_key_values=self.prefix_cache, use_cache=True)
        self.capture()
        self.pool.store_prefix(self.prefix_cache, len(context))
        self.capture()
        return reused

    def _retain(self, context):
        keep = min(len(context), self.cache_tokens)
        remove = len(context) - keep
        if remove:
            self.prefix_cache.crop(-remove)
            # crop creates views of larger allocations. Clone the bounded prefix
            # so evicted context does not stay physically allocated in the cache.
            for layer in self.prefix_cache.layers:
                layer.keys = layer.keys.clone()
                layer.values = layer.values.clone()
        self.cached_tokens = context[:keep]

    def predict(self, requests):
        import torch

        if len(requests) != 1 or len(requests[0]["states"]) != 1 or len(requests[0]["states"][0]["questions"]) != 1:
            self.clear()
            raise ValueError("Trajectory prefix execution requires one state/question per read and batch_size=1")
        try:
            predictor, upstream = self.predictor, self.upstream
            payload, mapping = pack_requests(requests)
            example, = prepare_ordered_examples(payload, predictor.tokenizer, predictor.limit, upstream,
                                                 self.order, include_context=True)
            context = example["context_tokens"]
            capacity = self.pool.pages_for(len(context)) + sum(
                self.pool.pages_for(len(p) - len(context)) for p in example["leaf_tokens"])
            dtype = torch.bfloat16 if predictor.precision == "bf16" else torch.float32
            self.pool.reserve(capacity, dtype)
            self.capture()
            predictor.model.eval()
            with torch.inference_mode(), torch.autocast(predictor.device.type, dtype=torch.bfloat16,
                                                         enabled=predictor.precision == "bf16"):
                reused = self._prefill_context(context)
                logits, _ = decision_logits(predictor.model, [example], self._suffix_leaves([example], len(context)))
                scores = logits[0, :len(example["candidate_ids"])].float()
                if not torch.isfinite(scores).all():
                    raise ValueError("Ordered prefix executor produced nonfinite logits")
                probabilities = scores.softmax(-1).cpu().tolist()
                self._retain(context)
            self.leaves = None
            self.pool.clear()  # release candidate/context pages, retain pool capacity
            self.capture()
            self.trace.append({"request_id": requests[0]["id"], "context_tokens": len(context),
                               "reused_tokens": reused, "computed_tokens": len(context) - reused,
                               "retained_tokens": len(self.cached_tokens),
                               "candidate_tokens": sum(len(p) - len(context) for p in example["leaf_tokens"])})
            answer = upstream.answer_from_probabilities(example, probabilities)
            return unpack_response(requests, mapping, {"states": [{"id": example["state_id"],
                                                                  "answers": {example["qid"]: answer}}]})
        except BaseException:
            self.clear()
            raise


class OrderingPrefixExecutor(CachedPrefixExecutor):
    def __init__(self, config, ledger):
        config = dict(config)
        self.order = config.pop("prompt_order", "state-first")
        self.cache_tokens = config.pop("cache_tokens", 4096)
        strategy = config.pop("execution_strategy", "prefix")
        if strategy != "prefix" or self.order not in ORDERS or type(self.cache_tokens) is not int or self.cache_tokens < 1:
            raise ValueError("Invalid prefix execution configuration")
        super().__init__(config, ledger)
        self.execution = OrderedPrefixExecution(self.predictor, self.upstream, self.batch_questions,
                                                self.order, self.cache_tokens, self._capture)

    def reset_execution_diagnostics(self):
        self.execution.trace = []

    def execution_diagnostics(self):
        trace = self.execution.trace
        return {"cache_entries": 1, "cache_tokens": self.cache_tokens, "reads": list(trace),
                "context_tokens_reused": sum(r["reused_tokens"] for r in trace),
                "context_tokens_computed": sum(r["computed_tokens"] for r in trace),
                "boundary": "Execution diagnostics, not a fourth benchmark metric; candidates always recomputed"}

    def metadata(self):
        result = super().metadata()
        result.update(name="nanojev-ordering-prefix-" + self.order, prompt_order=self.order,
                      prompt_format="nanojev-segment-permutation-v1", execution_strategy="prefix",
                      sharing_level="exact_leading_context_tokens", cross_request_prefix_reuse=True,
                      cache_entries=1, cache_tokens=self.cache_tokens,
                      execution="SDPA prefill reuses matching context KV across reads; paged candidate suffixes and original heads",
                      batching="One state/question per read; all candidates together; reads processed serially",
                      cache_policy="Most recent context only, retain first cache_tokens tokens; invalidate from first mismatch; "
                                   "clear at trajectory/replay boundaries; never cache outputs",
                      memory_accounting=result["memory_accounting"] + " Retained context KV is counted separately from "
                                        "the candidate pool; one context-to-pool copy per read is included.")
        return result


def prefix(config, ledger):
    return OrderingPrefixExecutor(config, ledger)
