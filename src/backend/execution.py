"""Choice and Boolean requests: independent, request-local, and historical prefix execution.

The cross-request-only harness has a separate acceptance contract.
"""
from backend.attention.cached_prefix import decision_logits
from backend.contract import validate_response
from backend.model.nanojev import NanoJevExecutor, pack_requests, unpack_response
from backend.model.ordering import prepare_ordered_examples
from backend.attention.sharing import common_prefix

STRATEGIES = ('full-path-batching', 'full-path-microbatching',
              'within-request-sharing', 'within-and-cross-request-sharing')


class DecisionExecution:
    def __init__(self, predictor, upstream, strategy, order='state-first',
                 cache_tokens=0, microbatch=1):
        if strategy not in STRATEGIES or order not in ('state-first', 'question-first'):
            raise ValueError('Unknown execution strategy/order')
        if type(microbatch) is not int or microbatch < 1:
            raise ValueError('microbatch must be positive')
        combined = strategy == STRATEGIES[3]
        if type(cache_tokens) is not int or cache_tokens < 0 or (combined != (cache_tokens > 0)):
            raise ValueError('Only combined sharing has a positive historical cache budget')
        if predictor.precision != 'fp32':
            raise ValueError('This study requires FP32')
        self.predictor, self.upstream = predictor, upstream
        self.strategy, self.order = strategy, order
        self.cache_tokens, self.microbatch = cache_tokens, microbatch
        self.history = None
        self.trace = []
        self.pool = None
        if strategy in STRATEGIES[2:]:
            from backend.attention.paged_attention import PagedKV
            self.pool = PagedKV(predictor.model.backbone, predictor.device)

    def clear(self):
        self.history = None
        if self.pool:
            self.pool.clear()

    def clone_cache(self, source, length):
        from transformers import DynamicCache
        cache = DynamicCache(config=self.predictor.model.backbone.config)
        if length:
            for i, layer in enumerate(source.layers):
                cache.update(layer.keys[:, :, :length].clone(), layer.values[:, :, :length].clone(), i)
        return cache

    def predict(self, requests):
        import torch
        try:
            if len(requests) != 1:
                raise ValueError('One whole request required')
            row = requests[0]
            if len(row['states']) != 1 or len(row['states'][0]['questions']) != 1:
                raise ValueError('Study requires one state and one question')
            if row['states'][0]['questions'][0]['kind'] not in ('choice', 'boolean'):
                raise ValueError('Require a choice or boolean question')
            payload, mapping = pack_requests(requests)
            p = self.predictor
            examples = prepare_ordered_examples(payload, p.tokenizer, p.limit, self.upstream, self.order)
            ex, = examples
            paths = ex['leaf_tokens']
            k = len(paths)
            # Upstream tokenizes candidate segments separately. Bound the shared
            # trunk at the question boundary, even when candidate texts overlap.
            tails = [p.tokenizer.encode(f'Candidate:\n{text}\nDecision:', add_special_tokens=False)
                     + [p.tokenizer.eos_token_id] for text in ex['candidate_texts']]
            prefix = paths[0][:-len(tails[0])]
            if not prefix or any(path != prefix + tail for path, tail in zip(paths, tails)):
                raise ValueError('Encoded state/question prefix is not common to every candidate')
            snapshot = self.history  # immutable throughout all candidate work
            reused = 0
            if snapshot and snapshot['request_id'] == row['id']:
                raise ValueError('Request IDs must be unique inside a trajectory')
            pending = None
            p.model.eval()
            with torch.inference_mode():
                backbone = p.model.backbone
                if self.pool is None:
                    if self.strategy == STRATEGIES[0]:
                        logits, _ = p.model(examples, p.tokenizer.pad_token_id)
                        padded = k * max(map(len, paths))
                    else:
                        leaves, padded = [], 0
                        for start in range(0, k, self.microbatch):
                            chunk = paths[start:start + self.microbatch]
                            lengths = torch.tensor(list(map(len, chunk)), device=p.device)
                            width = max(map(len, chunk))
                            tokens = torch.full((len(chunk), width), p.tokenizer.pad_token_id,
                                                dtype=torch.long, device=p.device)
                            mask = torch.zeros_like(tokens, dtype=torch.bool)
                            for i, path in enumerate(chunk):
                                tokens[i, :len(path)] = torch.tensor(path, device=p.device)
                                mask[i, :len(path)] = True
                            result = backbone(input_ids=tokens, attention_mask=mask, use_cache=False)
                            leaves.append(result.last_hidden_state[torch.arange(len(chunk), device=p.device), lengths - 1])
                            padded += len(chunk) * width
                            del result
                        logits, _ = decision_logits(p.model, examples, torch.cat(leaves))
                    computed = sum(map(len, paths))
                else:
                    self.pool.clear()
                    self.pool.reserve(self.pool.pages_for(len(prefix)) + sum(
                        self.pool.pages_for(len(t)) for t in tails), torch.float32)
                    if snapshot:
                        reused = common_prefix(prefix, snapshot['tokens'])
                    cache = self.clone_cache(snapshot['cache'] if snapshot else None, reused)
                    if reused < len(prefix):
                        tokens = torch.tensor([prefix[reused:]], device=p.device)
                        backbone(input_ids=tokens,
                                 attention_mask=torch.ones((1, len(prefix)), device=p.device, dtype=torch.bool),
                                 position_ids=torch.arange(reused, len(prefix), device=p.device)[None, :],
                                 past_key_values=cache, use_cache=True)
                    self.pool.store_prefix(cache, len(prefix))
                    if self.cache_tokens:
                        retained = min(len(prefix), self.cache_tokens)
                        pending = {'request_id': row['id'], 'tokens': prefix[:retained],
                                   'cache': self.clone_cache(cache, retained)}
                    del cache
                    width = max(map(len, tails))
                    lengths = torch.tensor(list(map(len, tails)), device=p.device)
                    tokens = torch.full((k, width), p.tokenizer.pad_token_id, dtype=torch.long, device=p.device)
                    for i, tail in enumerate(tails):
                        tokens[i, :len(tail)] = torch.tensor(tail, device=p.device)
                    self.pool.branch(list(map(len, tails)))
                    original = backbone.config._attn_implementation
                    try:
                        backbone.config._attn_implementation = 'jevbench_paged'
                        result = backbone(input_ids=tokens,
                                          position_ids=torch.arange(len(prefix), len(prefix) + width,
                                                                    device=p.device)[None, :],
                                          past_key_values=None, use_cache=False)
                        leaves = result.last_hidden_state[torch.arange(k, device=p.device), lengths - 1]
                        del result
                    finally:
                        backbone.config._attn_implementation = original
                        self.pool.release_branches()
                    logits, _ = decision_logits(p.model, examples, leaves)
                    computed = len(prefix) - reused + sum(map(len, tails))
                    padded = len(prefix) - reused + k * width
                scores = logits[0, :len(ex['candidate_ids'])].float()
                if not torch.isfinite(scores).all():
                    raise ValueError('Nonfinite decision logits')
                answer = self.upstream.answer_from_probabilities(ex, scores.softmax(-1).cpu().tolist())
                response = unpack_response(requests, mapping, {'states': [{
                    'id': ex['state_id'], 'answers': {ex['qid']: answer}}]})
                validate_response(row, response[row['id']])
                # No historical publication before full response validation.
                self.history = pending
                self.trace.append({'request_id': row['id'], 'strategy': self.strategy,
                                   'historical_source_request': snapshot['request_id'] if reused else None,
                                   'prefix_tokens': len(prefix), 'candidate_paths': k,
                                   'path_tokens': sum(map(len, paths)), 'historical_reused_tokens': reused,
                                   'computed_tokens': computed, 'padded_forward_tokens': padded,
                                   'within_request_tokens_avoided': (k - 1) * len(prefix) if self.pool else 0,
                                   'retained_tokens': len(pending['tokens']) if pending else 0})
                return response
        except BaseException:
            self.clear()
            raise
        finally:
            if self.pool:
                self.pool.clear()


class DecisionExecutor(NanoJevExecutor):
    def __init__(self, config, ledger):
        config = dict(config)
        strategy = config.pop('strategy')
        order = config.pop('prompt_order', 'state-first')
        cache = config.pop('cache_tokens', 0)
        microbatch = config.pop('candidate_microbatch', 1)
        if config.get('precision') != 'fp32' or config.get('memory_components', False):
            raise ValueError('Require FP32 and allocator-only memory accounting')
        super().__init__(config, ledger)
        self.execution = DecisionExecution(self.predictor, self.upstream, strategy, order, cache, microbatch)

    def predict_batch(self, requests):
        return self.execution.predict(requests)

    def clear_request_cache(self):
        self.execution.clear()

    def reset_execution_diagnostics(self):
        self.execution.trace = []

    def execution_diagnostics(self):
        return {'reads': list(self.execution.trace)}

    def metadata(self):
        result = super().metadata()
        e = self.execution
        result.update(name=e.strategy, prompt_order=e.order, historical_cache_tokens=e.cache_tokens,
                      candidate_microbatch=e.microbatch, within_request_prefix_reuse=e.pool is not None,
                      cross_request_prefix_reuse=bool(e.cache_tokens),
                      sharing_scope='intra_and_cross_request' if e.cache_tokens else (
                          'intra_request_only' if e.pool else 'none'),
                      historical_policy='previous completed request common-prefix KV',
                      execution='Exact encoded state/question trunk; private candidate suffixes; original choice or boolean head')
        return result
