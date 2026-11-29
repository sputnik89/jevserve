"""Adapter around the validated combined-sharing executor; one model, one strategy."""
from pathlib import Path
import sys

from .types import Shape, History, ExecutionResult

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'src'))
from jevbench.contract import validate_response
from jevbench.nanojev import pack_requests
from jevbench.ordering import prepare_ordered_examples

# This executor preserves the original choice and Boolean heads. Boolean
# questions have one encoded path but two output probabilities.
from jevserve import execution as legacy
SOURCE = Path(legacy.__file__).resolve()


def storage_bytes(tensors):
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


class FixedBackend:
    strategy = 'within-and-cross-request-sharing'

    def __init__(self, predictor, upstream, prompt_order='state-first', cache_tokens=8192,
                 workspace_reserve_bytes=2 * 1024**3, identity=None):
        if type(workspace_reserve_bytes) is not int or workspace_reserve_bytes < 0:
            raise ValueError('Workspace reserve must be a nonnegative integer')
        self.predictor, self.upstream = predictor, upstream
        self.engine = legacy.DecisionExecution(predictor, upstream, self.strategy, prompt_order, cache_tokens, 1)
        self.workspace_reserve = workspace_reserve_bytes
        self.identity = identity or {'kind': 'test-fixture', 'performance_evidence': False}
        config = predictor.model.backbone.config
        self.kv_bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * 4
        self.model_bytes = storage_bytes(list(predictor.model.parameters()) + list(predictor.model.buffers()))

    def prepare(self, row):
        if len(row['states']) != 1 or len(row['states'][0]['questions']) != 1:
            raise ValueError('One state and one complete question per scheduling unit')
        if row['states'][0]['questions'][0]['kind'] not in ('choice', 'boolean'):
            raise ValueError('Only complete choice or boolean requests are supported')
        payload, _ = pack_requests([row])
        p = self.predictor
        ex, = prepare_ordered_examples(payload, p.tokenizer, p.limit, self.upstream, self.engine.order)
        tails = [p.tokenizer.encode(f'Candidate:\n{text}\nDecision:', add_special_tokens=False)
                 + [p.tokenizer.eos_token_id] for text in ex['candidate_texts']]
        prefix = ex['leaf_tokens'][0][:-len(tails[0])]
        if any(path != prefix + tail for path, tail in zip(ex['leaf_tokens'], tails)):
            raise ValueError('Candidates do not have the exact common encoded trunk')
        return Shape(tuple(prefix), tuple(map(len, tails)))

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
        from jevbench.memory import MemoryLedger
        from jevbench.nanojev import NanoJevExecutor
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        base = NanoJevExecutor({'checkpoint_dir': str(checkpoint), 'precision': 'fp32',
                               'batch_questions': 1, 'seed': 0}, MemoryLedger())
        return cls(base.predictor, base.upstream, identity=base.metadata(), **kwargs)
