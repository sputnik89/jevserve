"""Standalone intra-request state sharing; never an inter-request executor.

Adapted from the historical paged P1 at git commit 843cf8f. Reuses its retained
paged-attention primitive, but adds fixed-shape checks and per-request receipts.
Detailed per-layer memory hooks are disabled equally for both strategies.
"""

from backend.attention.cached_prefix import decision_logits
from backend.model.nanojev import NanoJevExecutor, pack_requests, unpack_response
from benchmarks.sharing.synthetic.workload import validate_shape


class IntraRequestStateExecution:
    def __init__(self, predictor, upstream):
        from backend.attention.paged_attention import PagedKV
        config = predictor.model.backbone.config
        if (config.model_type != "qwen3" or any(t != "full_attention" for t in config.layer_types)
                or predictor.precision != "fp32"):
            raise ValueError("Require the pinned full-attention Qwen3 backbone in FP32")
        self.predictor, self.upstream = predictor, upstream
        self.pool = PagedKV(predictor.model.backbone, predictor.device)
        self.prefix_cache = None
        self.trace = []

    def clear(self):
        self.prefix_cache = None
        self.pool.clear()  # capacity can persist; no prefix/page ownership persists

    def predict(self, requests):
        import torch
        from transformers import DynamicCache
        self.clear()
        try:
            if len(requests) != 1:
                raise ValueError("Require request batch size 1")
            row = requests[0]
            validate_shape(row, inference=True)
            payload, mapping = pack_requests(requests)
            p = self.predictor
            examples = self.upstream.prepare_examples(payload, p.tokenizer, p.limit)
            state = payload["states"][0]
            prefix = p.tokenizer.encode(f"State:\n{state['state']}\n", add_special_tokens=False)
            full_paths = examples[0]["leaf_tokens"]
            if not prefix or any(path[:len(prefix)] != prefix for path in full_paths):
                raise ValueError("State prefix differs from the original encoded paths")
            suffixes = [path[len(prefix):] for path in full_paths]
            if any(not path for path in suffixes):
                raise ValueError("Empty suffix")
            self.pool.reserve(self.pool.pages_for(len(prefix)) + sum(
                self.pool.pages_for(len(path)) for path in suffixes), torch.float32)
            p.model.eval()
            with torch.inference_mode():
                backbone = p.model.backbone
                self.prefix_cache = DynamicCache(config=backbone.config)
                tokens = torch.tensor([prefix], device=p.device)
                backbone(input_ids=tokens, attention_mask=torch.ones_like(tokens, dtype=torch.bool),
                         position_ids=torch.arange(len(prefix), device=p.device)[None, :],
                         past_key_values=self.prefix_cache, use_cache=True)
                self.pool.store_prefix(self.prefix_cache, len(prefix))
                self.prefix_cache = None
                width = max(map(len, suffixes))
                lengths = torch.tensor(list(map(len, suffixes)), device=p.device)
                tokens = torch.full((4, width), p.tokenizer.pad_token_id, dtype=torch.long, device=p.device)
                for i, path in enumerate(suffixes):
                    tokens[i, :len(path)] = torch.tensor(path, device=p.device)
                self.pool.branch(list(map(len, suffixes)))
                previous_attention = backbone.config._attn_implementation
                try:
                    backbone.config._attn_implementation = "jevbench_paged"
                    result = backbone(input_ids=tokens,
                                      position_ids=torch.arange(len(prefix), len(prefix) + width,
                                                                device=p.device)[None, :],
                                      past_key_values=None, use_cache=False)
                    leaves = result.last_hidden_state[torch.arange(4, device=p.device), lengths - 1]
                    del result
                finally:
                    backbone.config._attn_implementation = previous_attention
                    self.pool.release_branches()
                logits, _ = decision_logits(p.model, examples, leaves)
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite candidate scores")
                probabilities = logits[0, :4].float().softmax(-1).cpu().tolist()
            answer = self.upstream.answer_from_probabilities(examples[0], probabilities)
            response = {"states": [{"id": state["id"], "answers": {examples[0]["qid"]: answer}}]}
            self.trace.append({"request_id": row["id"], "sharing_scope": "intra_request_only",
                               "cross_request_reused_tokens": 0, "state_tokens": len(prefix),
                               "state_prefills": 1, "suffix_batch_rows": 4,
                               "suffix_tokens": list(map(len, suffixes)),
                               "prefix_forward_shape": [1, len(prefix)], "suffix_forward_shape": [4, width]})
            return unpack_response(requests, mapping, response)
        finally:
            self.clear()


class IntraRequestExecutor(NanoJevExecutor):
    def __init__(self, config, ledger):
        if config.get("batch_questions") != 1 or config.get("precision") != "fp32" or config.get("memory_components"):
            raise ValueError("Require FP32, batch_questions=1, memory_components=false")
        super().__init__(config, ledger)
        self.execution = IntraRequestStateExecution(self.predictor, self.upstream)

    def predict_batch(self, requests):
        return self.execution.predict(requests)

    def clear_request_cache(self):
        self.execution.clear()

    def reset_execution_diagnostics(self):
        self.execution.trace = []

    def execution_diagnostics(self):
        return {"sharing_scope": "intra_request_only", "reads": list(self.execution.trace)}

    def metadata(self):
        result = super().metadata()
        result.update(name="nanojev-intra-request-state-prefix", prefix_sharing=True,
                      sharing_scope="intra_request_only", within_request_prefix_reuse=True,
                      cross_request_prefix_reuse=False,
                      execution="One state prefill, four batched suffixes, original decision heads",
                      attention_backend="SDPA prefill + compiled FlexAttention suffix",
                      page_size=self.execution.pool.page_size,
                      cache_policy="Request-local prefix pages; clear ownership after every request; capacity retained")
        return result
