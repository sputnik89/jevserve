"""Serving backends wrapping the validated NanoJev execution strategies."""
from pathlib import Path

from .types import Shape, History, Plan, ExecutionResult

from .provenance import REPO
from backend.contract import validate_response
from backend.model.nanojev import pack_requests
from backend.model.ordering import prepare_ordered_examples

# This executor preserves the original choice and Boolean heads. Boolean
# questions have one encoded path but two output probabilities.
from backend import execution
SOURCE = Path(execution.__file__).resolve()


def storage_bytes(tensors):
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def prepare_shape(predictor, upstream, order, row):
    if len(row['states']) != 1 or len(row['states'][0]['questions']) != 1:
        raise ValueError('One state and one complete question per scheduling unit')
    if row['states'][0]['questions'][0]['kind'] not in ('choice', 'boolean'):
        raise ValueError('Only complete choice or boolean requests are supported')
    payload, _ = pack_requests([row])
    ex, = prepare_ordered_examples(payload, predictor.tokenizer, predictor.limit, upstream, order)
    tails = [predictor.tokenizer.encode(f'Candidate:\n{text}\nDecision:', add_special_tokens=False)
             + [predictor.tokenizer.eos_token_id] for text in ex['candidate_texts']]
    prefix = ex['leaf_tokens'][0][:-len(tails[0])]
    if any(path != prefix + tail for path, tail in zip(ex['leaf_tokens'], tails)):
        raise ValueError('Candidates do not have the exact common encoded trunk')
    return Shape(tuple(prefix), tuple(map(len, tails)))


def pages_for(length, page_size):
    return (length + page_size - 1) // page_size


def adaptive_workspace_bytes(shape, plan, page_size, pool_alloc_tokens,
                             model_bytes, kv_bytes_per_token, workspace_reserve):
    p, k = len(shape.prefix), len(shape.suffix_lengths)
    width = max(shape.suffix_lengths)
    if plan.strategy == 'full-path-batching':
        kv_tokens = pool_alloc_tokens + k * (p + width)
    elif plan.strategy == 'full-path-microbatching':
        kv_tokens = pool_alloc_tokens + min(k, plan.microbatch) * (p + width)
    elif plan.strategy in ('within-request-sharing', 'within-and-cross-request-sharing'):
        pages = pages_for(p, page_size) + sum(pages_for(n, page_size) for n in shape.suffix_lengths)
        pool_tokens = max(pages * page_size, pool_alloc_tokens)
        retained = min(p, plan.cache_tokens) if plan.strategy == 'within-and-cross-request-sharing' else 0
        kv_tokens = pool_tokens + 2 * p + retained
    else:
        raise ValueError('Unknown execution strategy')
    return model_bytes + kv_tokens * kv_bytes_per_token + workspace_reserve


class FixedBackend:
    strategy = 'within-and-cross-request-sharing'

    def __init__(self, predictor, upstream, prompt_order='state-first', cache_tokens=8192,
                 workspace_reserve_bytes=2 * 1024**3, identity=None):
        if type(workspace_reserve_bytes) is not int or workspace_reserve_bytes < 0:
            raise ValueError('Workspace reserve must be a nonnegative integer')
        self.predictor, self.upstream = predictor, upstream
        self.engine = execution.DecisionExecution(predictor, upstream, self.strategy, prompt_order, cache_tokens, 1)
        self.workspace_reserve = workspace_reserve_bytes
        self.identity = identity or {'kind': 'test-fixture', 'performance_evidence': False}
        config = predictor.model.backbone.config
        self.kv_bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * 4
        self.model_bytes = storage_bytes(list(predictor.model.parameters()) + list(predictor.model.buffers()))

    def prepare(self, row):
        return prepare_shape(self.predictor, self.upstream, self.engine.order, row)

    def workspace_bytes(self, shape):
        pool = self.engine.pool
        pages = pool.pages_for(len(shape.prefix)) + sum(pool.pages_for(n) for n in shape.suffix_lengths)
        pool_tokens = max(pages, len(pool.allocator.refs)) * pool.page_size
        # Include possible DynamicCache concatenation, publication clone and the
        # persistent paged pool. Caller adds all surviving old historical KV.
        kv_tokens = pool_tokens + 2 * len(shape.prefix) + min(len(shape.prefix), self.engine.cache_tokens)
        return self.model_bytes + kv_tokens * self.kv_bytes_per_token + self.workspace_reserve

    def synchronize(self):
        if self.predictor.device.type == 'cuda':
            import torch
            torch.cuda.synchronize(self.predictor.device)

    def execute(self, payload, snapshot):
        self.engine.history = snapshot.value if snapshot else None
        self.engine.trace.clear()
        self.synchronize()
        try:
            response = self.engine.predict([payload])[payload['id']]
            pending = self.engine.history
            tensors = [tensor for layer in pending['cache'].layers for tensor in (layer.keys, layer.values)]
            history = History(pending['request_id'], tuple(pending['tokens']), pending, storage_bytes(tensors))
            self.synchronize()
            return ExecutionResult(response, history, dict(self.engine.trace[-1]))
        finally:
            # The store is the sole owner between requests. No hidden history may
            # survive an eviction or be accidentally reused by another trajectory.
            self.engine.history = None

    @staticmethod
    def validate(payload, response):
        return validate_response(payload, response)

    def clear(self):
        self.engine.clear()
        self.engine.trace.clear()

    def metadata(self):
        return {'strategy': self.strategy, 'precision': 'fp32', 'prompt_order': self.engine.order,
                'question_kinds': ['choice', 'boolean'],
                'execution_source': str(SOURCE.relative_to(REPO)),
                'cache_tokens_per_trajectory': self.engine.cache_tokens, 'model': self.identity,
                'workspace_estimator': 'model + paged-pool high-water + transient KV + configured reserve',
                'workspace_reserve_bytes': self.workspace_reserve,
                'kv_bytes_per_token': self.kv_bytes_per_token,
                'memory_estimator_calibrated': False,
                'feature_preparation': 'At admission; backend repeats canonical packing during timed execution'}

    @classmethod
    def load(cls, checkpoint, **kwargs):
        import torch
        from backend.utils.memory import MemoryLedger
        from backend.model.nanojev import NanoJevExecutor
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        base = NanoJevExecutor({'checkpoint_dir': str(checkpoint), 'precision': 'fp32',
                               'batch_questions': 1, 'seed': 0}, MemoryLedger())
        return cls(base.predictor, base.upstream, identity=base.metadata(), **kwargs)


class AdaptiveBackend:
    """Multi-strategy backend sharing one NanoJev checkpoint and one PagedKV pool."""
    adaptive_plans = True
    strategy = 'adaptive-execution'

    def __init__(self, predictor, upstream, prompt_order='state-first',
                 workspace_reserve_bytes=2 * 1024**3, microbatch=1, identity=None):
        if type(workspace_reserve_bytes) is not int or workspace_reserve_bytes < 0:
            raise ValueError('Workspace reserve must be a nonnegative integer')
        if type(microbatch) is not int or microbatch < 1:
            raise ValueError('Microbatch size must be a positive integer')
        self.predictor, self.upstream = predictor, upstream
        self.order = prompt_order
        self.microbatch = microbatch
        self.workspace_reserve = workspace_reserve_bytes
        self.identity = identity or {'kind': 'test-fixture', 'performance_evidence': False}
        self.batch_engine = execution.DecisionExecution(predictor, upstream, 'full-path-batching', prompt_order, 0, 1)
        self.micro_engine = execution.DecisionExecution(predictor, upstream, 'full-path-microbatching',
                                                     prompt_order, 0, microbatch)
        self.within_engine = execution.DecisionExecution(predictor, upstream, 'within-request-sharing', prompt_order, 0, 1)
        self.comb4k_engine = execution.DecisionExecution(predictor, upstream, 'within-and-cross-request-sharing',
                                                      prompt_order, 4096, 1)
        self.comb8k_engine = execution.DecisionExecution(predictor, upstream, 'within-and-cross-request-sharing',
                                                      prompt_order, 8192, 1)
        # Share the final PagedKV pool across all paged modes so backbone hooks
        # and allocator high-water accounting stay unified.
        self.pool = self.comb8k_engine.pool
        self.within_engine.pool = self.pool
        self.comb4k_engine.pool = self.pool
        config = predictor.model.backbone.config
        self.kv_bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * 4
        self.model_bytes = storage_bytes(list(predictor.model.parameters()) + list(predictor.model.buffers()))

    def _engine_for(self, plan):
        if not isinstance(plan, Plan):
            raise ValueError('Require an explicit execution Plan')
        if plan.strategy == 'full-path-batching' and plan.cache_tokens == 0 and plan.microbatch == 1:
            return self.batch_engine
        if plan.strategy == 'full-path-microbatching' and plan.cache_tokens == 0 and plan.microbatch == self.microbatch:
            return self.micro_engine
        if plan.strategy == 'within-request-sharing' and plan.cache_tokens == 0 and plan.microbatch == 1:
            return self.within_engine
        if plan.strategy == 'within-and-cross-request-sharing' and plan.microbatch == 1:
            if plan.cache_tokens == 4096:
                return self.comb4k_engine
            if plan.cache_tokens == 8192:
                return self.comb8k_engine
        raise ValueError(f'Unsupported execution plan: {plan}')

    def prepare(self, row):
        return prepare_shape(self.predictor, self.upstream, self.order, row)

    def pool_allocated_tokens(self):
        return len(self.pool.allocator.refs) * self.pool.page_size

    def workspace_bytes(self, shape, plan):
        self._engine_for(plan)
        return adaptive_workspace_bytes(shape, plan, self.pool.page_size, self.pool_allocated_tokens(),
                                        self.model_bytes, self.kv_bytes_per_token, self.workspace_reserve)

    def synchronize(self):
        if self.predictor.device.type == 'cuda':
            import torch
            torch.cuda.synchronize(self.predictor.device)

    def execute(self, payload, snapshot, plan):
        engine = self._engine_for(plan)
        uses_history = plan.strategy in ('within-request-sharing', 'within-and-cross-request-sharing')
        engine.history = (snapshot.value if snapshot else None) if uses_history else None
        engine.trace.clear()
        self.synchronize()
        try:
            response = engine.predict([payload])[payload['id']]
            pending = engine.history
            if pending is not None:
                tensors = [tensor for layer in pending['cache'].layers for tensor in (layer.keys, layer.values)]
                history = History(pending['request_id'], tuple(pending['tokens']), pending, storage_bytes(tensors))
            else:
                history = History(payload['id'], (), None, 0)
            self.synchronize()
            return ExecutionResult(response, history, dict(engine.trace[-1]))
        finally:
            engine.history = None

    @staticmethod
    def validate(payload, response):
        return validate_response(payload, response)

    def clear(self):
        for engine in (self.batch_engine, self.micro_engine, self.within_engine,
                       self.comb4k_engine, self.comb8k_engine):
            engine.history = None
            engine.trace.clear()
        self.pool.reset()

    def metadata(self):
        return {'strategy': self.strategy, 'precision': 'fp32', 'prompt_order': self.order,
                'question_kinds': ['choice', 'boolean'],
                'execution_source': str(SOURCE.relative_to(REPO)),
                'supported_strategies': ['full-path-batching', 'full-path-microbatching',
                                         'within-request-sharing', 'within-and-cross-request-sharing'],
                'retention_tiers': [4096, 8192],
                'fallback_microbatch': self.microbatch,
                'cache_tokens_per_trajectory': 8192,
                'page_size': self.pool.page_size,
                'model_bytes': self.model_bytes,
                'model': self.identity,
                'workspace_estimator': 'strategy-specific SDPA or paged-pool high-water + transient KV + reserve',
                'workspace_reserve_bytes': self.workspace_reserve,
                'kv_bytes_per_token': self.kv_bytes_per_token,
                'memory_estimator_calibrated': False,
                'feature_preparation': 'At admission; backend repeats canonical packing during timed execution'}

    @classmethod
    def load(cls, checkpoint, **kwargs):
        import torch
        from backend.utils.memory import MemoryLedger
        from backend.model.nanojev import NanoJevExecutor
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        base = NanoJevExecutor({'checkpoint_dir': str(checkpoint), 'precision': 'fp32',
                               'batch_questions': 1, 'seed': 0}, MemoryLedger())
        return cls(base.predictor, base.upstream, identity=base.metadata(), **kwargs)
