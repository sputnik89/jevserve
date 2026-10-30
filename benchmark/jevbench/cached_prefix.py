"""P1: one state prefill, shared paged KV, and NanoJev's original heads."""

from .nanojev import NanoJevExecutor, pack_requests, unpack_response


def decision_logits(model, examples, leaves):
    """The pinned DecisionModel.forward head, supplied with cached leaf features.

    Keep the operations/order from source/scripts/train_toy_decisions.py:86-141.
    All modules and parameters belong to the original loaded DecisionModel. Tests
    compare this path against that unmodified forward, including its set head.
    """
    import torch
    import torch.nn.functional as F

    device = leaves.device
    kmax = max(len(ex["candidate_ids"]) for ex in examples)
    h = leaves.new_zeros((len(examples), kmax, leaves.shape[-1]))
    valid = torch.zeros((len(examples), kmax), dtype=torch.bool, device=device)
    offset = 0
    for i, ex in enumerate(examples):
        n = len(ex["leaf_tokens"])
        h[i, :n] = leaves[offset:offset + n]
        valid[i, :len(ex["candidate_ids"])] = True
        offset += n
    h = model.norm(h)
    z = model.scalar(h).squeeze(-1).float()
    choice = torch.tensor([i for i, ex in enumerate(examples) if ex["type"] == "choice"], device=device)
    if model.set_head == "attention" and len(choice):
        log_k = valid[choice].sum(-1).float().log()[:, None, None].expand(-1, kmax, 1)
        u = model.set_project(torch.cat([h[choice], log_k.to(h.dtype)], dim=-1))
        mixed, _ = model.set_attention(u, u, u, key_padding_mask=~valid[choice], need_weights=False)
        delta = model.set_output(torch.tanh(u + mixed)).squeeze(-1).float()
        z = z.index_add(0, choice, delta)
    out = []
    for i, ex in enumerate(examples):
        if ex["type"] == "boolean":
            out.append(F.pad(torch.stack([z[i, 0] * 0, z[i, 0]]), (0, kmax - 2)))
        else:
            out.append(z[i])
    return torch.stack(out).masked_fill(~valid, -1e9), valid


class StatePrefixExecution:
    """Inference core shared by the CUDA executor and tiny-model acceptance tests."""

    def __init__(self, predictor, upstream, batch_questions, capture=lambda: None):
        if type(batch_questions) is not int or batch_questions < 0:
            raise ValueError("batch_questions must be a nonnegative integer")
        config = predictor.model.backbone.config
        if config.model_type != "qwen3" or any(t != "full_attention" for t in config.layer_types):
            raise ValueError("P1 requires the pinned full-attention Qwen3 backbone")
        self.predictor, self.upstream = predictor, upstream
        self.batch_questions, self.capture = batch_questions, capture
        self.prefix_cache = self.leaves = None
        from .paged_attention import PagedKV
        self.pool = PagedKV(predictor.model.backbone, predictor.device)

    def live_tensors(self):
        yield from self.pool.tensors()
        for cache in (self.prefix_cache,):
            if cache is not None:
                for layer in cache.layers:
                    for name in ("keys", "values"):
                        tensor = getattr(layer, name, None)
                        if tensor is not None and tensor.numel():
                            yield tensor
        if self.leaves is not None:
            yield self.leaves

    def clear(self):
        self.prefix_cache = self.leaves = None
        self.pool.clear()
        self.capture()

    def _prefill(self, prefix):
        import torch
        from transformers import DynamicCache

        model, device = self.predictor.model.backbone, self.predictor.device
        self.prefix_cache = DynamicCache(config=model.config)
        tokens = torch.tensor([prefix], dtype=torch.long, device=device)
        model(input_ids=tokens, attention_mask=torch.ones_like(tokens, dtype=torch.bool),
              position_ids=torch.arange(len(prefix), device=device)[None, :],
              past_key_values=self.prefix_cache, use_cache=True)
        self.capture()
        self.pool.store_prefix(self.prefix_cache, len(prefix))
        self.prefix_cache = None
        self.capture()

    def _suffix_leaves(self, examples, prefix_length):
        import torch

        predictor = self.predictor
        paths = [p[prefix_length:] for ex in examples for p in ex["leaf_tokens"]]
        width = max(map(len, paths))
        lengths = torch.tensor([len(p) for p in paths], device=predictor.device)
        tokens = torch.full((len(paths), width), predictor.tokenizer.pad_token_id,
                            dtype=torch.long, device=predictor.device)
        for i, path in enumerate(paths):
            tokens[i, :len(path)] = torch.tensor(path, device=predictor.device)
        positions = torch.arange(prefix_length, prefix_length + width, device=predictor.device)[None, :]
        self.pool.branch([len(p) for p in paths])
        self.capture()
        backbone = predictor.model.backbone
        original_attention = backbone.config._attn_implementation
        try:
            backbone.config._attn_implementation = "jevbench_paged"
            result = backbone(input_ids=tokens, position_ids=positions, past_key_values=None, use_cache=False)
            self.leaves = result.last_hidden_state[torch.arange(len(paths), device=predictor.device), lengths - 1]
            del result
        finally:
            backbone.config._attn_implementation = original_attention
            self.pool.release_branches()
        self.capture()
        return self.leaves

    def predict(self, requests):
        import torch

        self.clear()
        try:
            payload, mapping = pack_requests(requests)
            predictor, upstream = self.predictor, self.upstream
            # Validate and tokenize ALL complete paths before any GPU execution.
            examples = upstream.prepare_examples(payload, predictor.tokenizer, predictor.limit)
            groups = {state["id"]: [] for state in payload["states"]}
            for example in examples:
                groups[example["state_id"]].append(example)
            prepared = []
            for state in payload["states"]:
                prefix = predictor.tokenizer.encode(f"State:\n{state['state']}\n", add_special_tokens=False)
                group = groups[state["id"]]
                if not prefix or any(p[:len(prefix)] != prefix or len(p) <= len(prefix)
                                     for ex in group for p in ex["leaf_tokens"]):
                    raise ValueError("P1 state prefix does not match the pinned token paths")
                prepared.append((state, prefix, group))
            outputs = []
            predictor.model.eval()
            with torch.inference_mode():
                for state, prefix, group in prepared:
                    answers = {}
                    batches = list(upstream.complete_question_batches(group, self.batch_questions))
                    capacity = self.pool.pages_for(len(prefix)) + max(
                        sum(self.pool.pages_for(len(p) - len(prefix)) for ex in batch for p in ex["leaf_tokens"])
                        for batch in batches)
                    dtype = torch.bfloat16 if predictor.precision == "bf16" else torch.float32
                    self.pool.reserve(capacity, dtype)
                    self.capture()
                    with torch.autocast(predictor.device.type, dtype=torch.bfloat16,
                                        enabled=predictor.precision == "bf16"):
                        self._prefill(prefix)
                    for batch in batches:
                        with torch.autocast(predictor.device.type, dtype=torch.bfloat16,
                                            enabled=predictor.precision == "bf16"):
                            logits, _ = decision_logits(predictor.model, batch, self._suffix_leaves(batch, len(prefix)))
                        self.leaves = None
                        self.capture()
                        for example, values in zip(batch, logits):
                            scores = values[:len(example["candidate_ids"])].float()
                            if not torch.isfinite(scores).all():
                                raise ValueError("P1 produced nonfinite logits")
                            probabilities = scores.softmax(-1).cpu().tolist()
                            answers[example["qid"]] = upstream.answer_from_probabilities(example, probabilities)
                        del scores, values, logits
                    outputs.append({"id": state["id"], "answers": answers})
                    self.clear()
            return unpack_response(requests, mapping, {"states": outputs})
        finally:
            # Also release partial caches on invalid inputs, OOM, or head failure.
            self.clear()


class CachedPrefixExecutor(NanoJevExecutor):
    def __init__(self, config, ledger):
        self.execution = None
        # BF16 split execution can change a near-tied decision even when all
        # probabilities meet a tolerance. FP32 is the acceptance default; compare
        # it against P0 FP32, never against P0's BF16 default.
        super().__init__({"precision": "fp32", **config}, ledger)
        self.execution = StatePrefixExecution(self.predictor, self.upstream, self.batch_questions, self._capture)
        # Observe KV growth after every decoder layer as well as page allocation, leaf, and
        # release boundaries. Internal transient allocations remain in residual.
        for layer in self.predictor.model.backbone.layers:
            self.handles.append(layer.register_forward_hook(lambda m, args, output: self._capture()))

    def _capture(self):
        storages = {s["storage_id"]: s for s in self.persistent}
        if self.execution is not None:
            for tensor in self.execution.live_tensors():
                storage = tensor.untyped_storage()
                sid = "request:" + str(storage.data_ptr())
                storages[sid] = {"storage_id": sid, "category": "request_state", "bytes": storage.nbytes()}
        residual = self.torch.cuda.memory_allocated(self.device) - sum(s["bytes"] for s in storages.values())
        if residual < 0:
            raise RuntimeError("P1 physical storage exceeds live allocator bytes")
        if residual:
            storages["temporary"] = {"storage_id": "p1:other-live-allocator-storage",
                                     "category": "temporary", "bytes": residual}
        self.ledger.capture(list(storages.values()), self.execution.pool.accounting() if self.execution else ())

    def metadata(self):
        result = super().metadata()
        result.update(name="nanojev-p1-state-prefix", prefix_sharing=True, sharing_level="state_only",
                      execution="One prefill per state; FlexAttention reads shared prefix and private suffix pages; original heads",
                      attention_backend="torch.compile FlexAttention (FP32 IEEE)", page_size=128,
                      batching="Complete question microbatches within each state; states/requests processed serially",
                      cache_policy="Reference-counted immutable prefix pages; private suffix pages; no cross-request reuse; "
                                   "pool capacity retained at its high-water mark",
                      memory_accounting="Deduplicated model, paged KV capacity, metadata and retained leaf storage; "
                                        "pool occupancy/useful bytes and allocator residual at decoder/lifetime boundaries. "
                                        "Internal transient peaks may be missed by component snapshots.")
        return result

    def predict_batch(self, requests):
        return self.execution.predict(requests)

    def clear_request_cache(self):
        self.execution.clear()


def p1(config, ledger):
    return CachedPrefixExecutor(config, ledger)
