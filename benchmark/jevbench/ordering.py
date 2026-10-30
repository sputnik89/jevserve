"""Prompt-order ablation with the original NanoJev backbone and decision heads.

Both orders execute independent full paths through SDPA, without any KV reuse.
Only the order of the original state and question token segments changes.
"""

from .nanojev import NanoJevExecutor, pack_requests, unpack_response

ORDERS = ("state-first", "question-first")


def prepare_ordered_examples(payload, tokenizer, limit, upstream, order, include_context=False):
    if order not in ORDERS:
        raise ValueError("prompt_order must be state-first or question-first")
    examples = upstream.prepare_examples(payload, tokenizer, limit)
    states = {s["id"]: tokenizer.encode(f"State:\n{s['state']}\n", add_special_tokens=False)
              for s in payload["states"]}
    for example in examples:
        state = states[example["state_id"]]
        paths, question = [], None
        for path, text in zip(example["leaf_tokens"], example["candidate_texts"]):
            candidate = tokenizer.encode(f"Candidate:\n{text}\nDecision:", add_special_tokens=False)
            candidate += [tokenizer.eos_token_id]
            if path[:len(state)] != state or path[-len(candidate):] != candidate:
                raise ValueError("Pinned NanoJev path segments changed")
            current = path[len(state):-len(candidate)]
            if not current or (question is not None and current != question):
                raise ValueError("Candidate paths do not share the same question segment")
            question = current
            # Tokenize segments exactly as upstream does; no re-tokenization of a
            # concatenated string that could introduce different boundary tokens.
            paths.append((state + question if order == "state-first" else question + state) + candidate)
        example["leaf_tokens"] = paths
        if include_context:
            # Boundary before Candidate:, independent of candidate count or text.
            # Both orders can share this complete context within one question.
            example["context_tokens"] = state + question if order == "state-first" else question + state
    return examples


def predict_ordered(predictor, upstream, requests, order, batch_questions):
    import torch

    payload, mapping = pack_requests(requests)
    upstream.validate_request(payload)
    # Validate all complete paths before executing any model forward.
    examples = prepare_ordered_examples(payload, predictor.tokenizer, predictor.limit, upstream, order)
    outputs = {s["id"]: {"id": s["id"], "answers": {}} for s in payload["states"]}
    predictor.model.eval()
    with torch.inference_mode():
        for batch in upstream.complete_question_batches(examples, batch_questions):
            with torch.autocast(predictor.device.type, dtype=torch.bfloat16, enabled=predictor.precision == "bf16"):
                logits, _ = predictor.model(batch, predictor.tokenizer.pad_token_id)
            for example, values in zip(batch, logits):
                scores = values[:len(example["candidate_ids"])].float()
                if not torch.isfinite(scores).all():
                    raise ValueError("Ordering executor produced nonfinite logits")
                probabilities = scores.softmax(-1).cpu().tolist()
                outputs[example["state_id"]]["answers"][example["qid"]] = upstream.answer_from_probabilities(
                    example, probabilities)
    return unpack_response(requests, mapping, {"states": list(outputs.values())})


class OrderingExecutor(NanoJevExecutor):
    def __init__(self, config, ledger):
        config = {"precision": "fp32", **config}
        self.order = config.pop("prompt_order", "state-first")
        strategy = config.pop("execution_strategy", "independent")
        cache_tokens = config.pop("cache_tokens", 4096)
        if strategy != "independent" or type(cache_tokens) is not int or cache_tokens < 1:
            raise ValueError("Invalid independent execution configuration")
        if self.order not in ORDERS:
            raise ValueError("prompt_order must be state-first or question-first")
        super().__init__(config, ledger)

    def predict_batch(self, requests):
        return predict_ordered(self.predictor, self.upstream, requests, self.order, self.batch_questions)

    def metadata(self):
        result = super().metadata()
        result.update(name="nanojev-ordering-" + self.order, prompt_order=self.order,
                      prompt_format="nanojev-segment-permutation-v1", prefix_sharing=False,
                      execution_strategy="independent",
                      cross_request_prefix_reuse=False,
                      execution="Independent complete paths through SDPA; original trained decision heads; "
                                "state/question token segments permuted; no KV cache or retraining")
        return result


def ordered(config, ledger):
    if config.get("execution_strategy", "independent") == "prefix":
        from .ordered_prefix import prefix
        return prefix(config, ledger)
    return OrderingExecutor(config, ledger)


def demo(config, ledger):
    """Explicit CPU plumbing fixture; never a prompt-order model evaluation."""
    from .executors import DemoExecutor

    if (set(config) - {"prompt_order", "execution_strategy", "cache_tokens"} or config.get("prompt_order") not in ORDERS
            or config.get("execution_strategy", "independent") not in ("independent", "prefix")):
        raise ValueError("Invalid ordering demo configuration")

    class OrderingDemo(DemoExecutor):
        def metadata(self):
            shared = config.get("execution_strategy", "independent") == "prefix"
            return {**super().metadata(), "prompt_order": config["prompt_order"],
                    "execution_strategy": config.get("execution_strategy", "independent"),
                    "prefix_sharing": shared, "cross_request_prefix_reuse": shared,
                    "note": "CPU plumbing only; declared strategy exercises lifecycle, not real KV reuse"}

    return OrderingDemo({}, ledger)
