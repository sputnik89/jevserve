"""Cross-request-only prefix caching and NanoJev original decision heads."""

from backend.model.nanojev import NanoJevExecutor, pack_requests, unpack_response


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
    """Cross-request cache with private path execution and atomic publication.

    Only the preceding completed request is retained. cache_tokens bounds the
    SUM of physically retained token slots across entries (duplicates included).
    Admission follows input path order. No entry from the active request is
    visible to lookup, including entries computed by earlier questions/states.
    """

    def __init__(self, predictor, upstream, batch_questions, capture=lambda: None,
                 cache_tokens=4096, order="state-first", sharing="state-only"):
        if type(batch_questions) is not int or batch_questions < 0:
            raise ValueError("batch_questions must be a nonnegative integer")
        if type(cache_tokens) is not int or cache_tokens < 1:
            raise ValueError("cache_tokens must be a positive integer")
        if sharing not in ("state-only", "blind") or order not in ("state-first", "question-first"):
            raise ValueError("Invalid prefix sharing policy or prompt order")
        if sharing == "state-only" and order != "state-first":
            raise ValueError("State-only sharing requires a leading state segment")
        self.predictor, self.upstream = predictor, upstream
        self.batch_questions, self.capture = batch_questions, capture
        self.cache_tokens, self.order, self.sharing = cache_tokens, order, sharing
        self.entries, self.pending, self.features, self.trace = [], [], [], []
        self.active_cache = self.leaves = None
        self.completed_requests = 0

    def live_tensors(self):
        caches = [e["cache"] for e in self.entries + self.pending]
        if self.active_cache is not None:
            caches.append(self.active_cache)
        for cache in caches:
            for layer in cache.layers:
                for name in ("keys", "values"):
                    tensor = getattr(layer, name, None)
                    if tensor is not None and tensor.numel():
                        yield tensor
        yield from self.features
        if self.leaves is not None:
            yield self.leaves

    def clear(self):
        self.entries, self.pending, self.features = [], [], []
        self.active_cache = self.leaves = None
        self.completed_requests = 0
        self.capture()

    def _copy_prefix(self, cache, length):
        from transformers import DynamicCache
        copied = DynamicCache(config=self.predictor.model.backbone.config)
        if length:
            for i, layer in enumerate(cache.layers):
                # Private storage: appending a suffix must never modify history.
                copied.update(layer.keys[:, :, :length].clone(), layer.values[:, :, :length].clone(), i)
        return copied

    def predict(self, requests):
        import torch
        from backend.contract import validate_response
        from backend.model.ordering import prepare_ordered_examples
        from backend.attention.sharing import common_prefix

        if len(requests) != 1:
            raise ValueError("Cross-request prefix execution requires batch_size=1")
        request = requests[0]
        try:
            payload, mapping = pack_requests(requests)
            predictor = self.predictor
            examples = prepare_ordered_examples(payload, predictor.tokenizer, predictor.limit,
                                                self.upstream, self.order)
            state_lengths = {}
            if self.sharing == "state-only":
                for state in payload["states"]:
                    state_lengths[state["id"]] = len(predictor.tokenizer.encode(
                        f"State:\n{state['state']}\n", add_special_tokens=False))
            # Freeze lookup until ALL states/questions/paths and response validation
            # succeed. pending is deliberately absent from the lookup snapshot.
            snapshot = tuple(e for e in self.entries if e["request_id"] != request["id"])
            self.pending, self.features = [], []
            remaining = self.cache_tokens
            paths_trace = []
            outputs = {s["id"]: {"id": s["id"], "answers": {}} for s in payload["states"]}
            predictor.model.eval()
            with torch.inference_mode(), torch.autocast(predictor.device.type, dtype=torch.bfloat16,
                                                         enabled=predictor.precision == "bf16"):
                for batch in self.upstream.complete_question_batches(examples, self.batch_questions):
                    self.features = []
                    for ex in batch:
                        for path_index, path in enumerate(ex["leaf_tokens"]):
                            # Always recompute the final token's hidden state and
                            # original decision head, even on a complete match.
                            eligible = min(len(path) - 1, state_lengths[ex["state_id"]]
                                           if self.sharing == "state-only" else len(path) - 1)
                            source, reused = None, 0
                            for entry in snapshot:
                                n = min(eligible, common_prefix(entry["tokens"], path))
                                if n > reused:
                                    source, reused = entry, n
                            self.active_cache = self._copy_prefix(source["cache"] if source else None, reused)
                            self.capture()
                            tokens = torch.tensor([path[reused:]], device=predictor.device)
                            result = predictor.model.backbone(
                                input_ids=tokens,
                                attention_mask=torch.ones((1, len(path)), dtype=torch.bool, device=predictor.device),
                                position_ids=torch.arange(reused, len(path), device=predictor.device)[None, :],
                                past_key_values=self.active_cache, use_cache=True)
                            self.features.append(result.last_hidden_state[0, -1].clone())
                            del result
                            keep = min(eligible, remaining)
                            if keep:
                                self.pending.append({"request_id": request["id"],
                                    "request_sequence": self.completed_requests, "tokens": tuple(path[:keep]),
                                    "cache": self._copy_prefix(self.active_cache, keep)})
                                remaining -= keep
                            paths_trace.append({"state_id": mapping[ex["state_id"]][1], "question_id": ex["qid"],
                                "path_index": path_index, "path_tokens": len(path), "eligible_tokens": eligible,
                                "reused_tokens": reused, "computed_tokens": len(path) - reused,
                                "source_request_id": source["request_id"] if source else None,
                                "source_request_sequence": source["request_sequence"] if source else None})
                            self.active_cache = None
                            self.capture()
                    self.leaves = torch.stack(self.features)
                    logits, _ = decision_logits(predictor.model, batch, self.leaves)
                    for ex, values in zip(batch, logits):
                        scores = values[:len(ex["candidate_ids"])].float()
                        if not torch.isfinite(scores).all():
                            raise ValueError("Prefix executor produced nonfinite logits")
                        probabilities = scores.softmax(-1).cpu().tolist()
                        outputs[ex["state_id"]]["answers"][ex["qid"]] = self.upstream.answer_from_probabilities(
                            ex, probabilities)
                    del scores, values, logits
                    self.features, self.leaves = [], None
                    self.capture()
            response = unpack_response(requests, mapping, {"states": list(outputs.values())})
            validate_response(request, response[request["id"]])
            # Commit only at request completion; no current-request KV was used.
            self.entries, self.pending = self.pending, []
            self.trace.append({"request_id": request["id"], "request_sequence": self.completed_requests,
                "paths": paths_trace, "reused_tokens": sum(p["reused_tokens"] for p in paths_trace),
                "computed_tokens": sum(p["computed_tokens"] for p in paths_trace),
                "retained_tokens": sum(len(e["tokens"]) for e in self.entries)})
            self.completed_requests += 1
            self.capture()
            return response
        except BaseException:
            self.clear()  # conservative failure invalidation; publish nothing
            raise


class CachedPrefixExecutor(NanoJevExecutor):
    def __init__(self, config, ledger):
        config = dict(config)
        cache_tokens = config.pop("cache_tokens", 4096)
        sharing = config.pop("sharing_policy", "state-only")
        order = config.pop("prompt_order", "state-first")
        self.execution = None
        super().__init__({"precision": "fp32", **config}, ledger)
        self.execution = StatePrefixExecution(self.predictor, self.upstream, self.batch_questions, self._capture,
                                               cache_tokens, order, sharing)
        if self.memory_components:
            for layer in self.predictor.model.backbone.layers:
                self.handles.append(layer.register_forward_hook(lambda m, args, output: self._capture()))

    def _capture(self):
        if not self.memory_components:
            return
        storages = {s["storage_id"]: s for s in self.persistent}
        if self.execution is not None:
            for tensor in self.execution.live_tensors():
                storage = tensor.untyped_storage()
                sid = "request:" + str(storage.data_ptr())
                storages[sid] = {"storage_id": sid, "category": "request_state", "bytes": storage.nbytes()}
        residual = self.torch.cuda.memory_allocated(self.device) - sum(s["bytes"] for s in storages.values())
        if residual < 0:
            raise RuntimeError("Physical storage exceeds live allocator bytes")
        if residual:
            storages["temporary"] = {"storage_id": "prefix:other-live-allocator-storage",
                                     "category": "temporary", "bytes": residual}
        self.ledger.capture(list(storages.values()))

    def reset_execution_diagnostics(self):
        self.execution.trace = []

    def execution_diagnostics(self):
        trace = self.execution.trace
        return {"sharing_scope": "cross_request_only", "cache_tokens": self.execution.cache_tokens,
                "reads": list(trace), "path_tokens_reused": sum(r["reused_tokens"] for r in trace),
                "path_tokens_computed": sum(r["computed_tokens"] for r in trace),
                "boundary": "Path token counts include every path; no current-request sharing or output cache"}

    def metadata(self):
        result = super().metadata()
        result.update(name="nanojev-cross-request-" + self.execution.sharing,
                      prefix_sharing=True, sharing_level=self.execution.sharing,
                      sharing_scope="cross_request_only", within_request_prefix_reuse=False,
                      cross_request_prefix_reuse=True, cache_semantics_version=3,
                      cache_tokens=self.execution.cache_tokens, prompt_order=self.execution.order,
                      execution="Private SDPA path forwards from historical KV; original decision heads",
                      attention_backend="sdpa", batching="One request per call; paths execute independently",
                      cache_policy="Previous completed request only; input-order admission under a total token-slot budget; "
                                   "immutable history snapshot; publish after full success; no saved outputs",
                      memory_accounting=("Allocator peaks and optional NVML sampling; component snapshots not instrumented"
                                         if not self.memory_components else
                                         "Physical model, retained/staged/private KV and leaf storage; allocator residual. "
                                         "No shared current-request pool; internal transient peaks may be missed."))
        return result

    def predict_batch(self, requests):
        return self.execution.predict(requests)

    def clear_request_cache(self):
        self.execution.clear()


def p1(config, ledger):
    return CachedPrefixExecutor(config, ledger)


def blind(config, ledger):
    return CachedPrefixExecutor({**config, "sharing_policy": "blind"}, ledger)
