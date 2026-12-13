"""Execution-plan and ready-request selection policies."""
import math

from .types import Plan, common_prefix

ABLATIONS = {
    'without-fast-wait': 'fast-wait-guard',
    'without-warm-continuation': 'warm-cache-continuation',
    'without-eviction-avoidance': 'non-evicting-fifo',
    'without-emergency-wait': 'maximum-wait',
}
POLICIES = ('fifo', 'sjf', 'edf', 'cache-first', 'adaptive', 'prefix-adaptive', *ABLATIONS)
STRATEGIES = ('full-path-batching', 'full-path-microbatching',
              'within-request-sharing', 'within-and-cross-request-sharing')

INTRA_SHARING_MIN_SAVED_TOKENS = 512
FULL_BATCH_MAX_PADDED_TOKENS = 4096
FAST_WAIT_FRACTION = 0.8
EMERGENCY_WAIT_MULTIPLIER = 3.0


class TimingModel:
    """Small EWMA calibration over explicit work features, without future labels.

    Default coefficients are uncalibrated priors, not measured model performance.
    Token and attention terms are proxies; measured feedback calibrates their scale.
    """
    def __init__(self, seconds_per_unit=1e-5, fixed_seconds=0.001, alpha=0.2):
        if not all(math.isfinite(x) for x in (seconds_per_unit, fixed_seconds, alpha)):
            raise ValueError('Timing parameters must be finite')
        if seconds_per_unit <= 0 or fixed_seconds < 0 or not 0 < alpha <= 1:
            raise ValueError('Invalid timing parameters')
        self.initial = seconds_per_unit
        self.fixed = fixed_seconds
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.rate = self.initial
        self.buckets = {}
        self.observations = 0

    @staticmethod
    def work(shape, reuse, strategy=None):
        p, k = len(shape.prefix), len(shape.suffix_lengths)
        if not 0 <= reuse <= p:
            raise ValueError('Invalid historical match length')
        width = max(shape.suffix_lengths)
        if strategy is not None and strategy not in STRATEGIES:
            raise ValueError('Unknown execution strategy')
        if strategy in ('full-path-batching', 'full-path-microbatching'):
            if reuse != 0:
                raise ValueError('Independent path execution cannot reuse history')
            length = p + width
            tokens = k * length
            attention = k * length * (length + 1) / 2
            return max(1., tokens + attention / 8192.)
        tokens = p - reuse + k * width
        attention = (p * (p + 1) - reuse * (reuse + 1)) / 2 + k * width * (p + (width + 1) / 2)
        return max(1., tokens + attention / 8192.)

    @staticmethod
    def bucket(shape, reuse, strategy=None):
        base = (len(shape.prefix).bit_length(), len(shape.suffix_lengths).bit_length(), bool(reuse))
        if strategy is None:
            return base
        if strategy not in STRATEGIES:
            raise ValueError('Unknown execution strategy')
        return (strategy, *base)

    def predict(self, shape, reuse, strategy=None):
        rate = self.buckets.get(self.bucket(shape, reuse, strategy), self.rate)
        return self.fixed + rate * self.work(shape, reuse, strategy)

    def observe(self, shape, reuse, seconds, strategy=None):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid observed service time')
        sample = max(1e-12, seconds - self.fixed) / self.work(shape, reuse, strategy)
        key = self.bucket(shape, reuse, strategy)
        self.buckets[key] = (1 - self.alpha) * self.buckets.get(key, self.rate) + self.alpha * sample
        self.rate = (1 - self.alpha) * self.rate + self.alpha * sample
        self.observations += 1

    def metadata(self):
        return {'seconds_per_unit': self.initial, 'fixed_seconds': self.fixed, 'alpha': self.alpha,
                'observations': self.observations, 'updated_rate': self.rate,
                'buckets': {str(k): v for k, v in self.buckets.items()}}


def choose_plan(shape, trajectory, last, history, workspace_fn, kv_bytes_per_token,
                memory_budget_bytes, history_budget_bytes, microbatch=1):
    """Select the fastest memory-feasible DecisionExecution plan for a ready request."""
    if type(kv_bytes_per_token) is not int or kv_bytes_per_token <= 0:
        raise ValueError('Require a positive integer KV byte size per token')
    if type(microbatch) is not int or microbatch < 1:
        raise ValueError('Require a positive integer microbatch size')
    p, k = len(shape.prefix), len(shape.suffix_lengths)
    width = max(shape.suffix_lengths)
    cached = history.peek(trajectory)
    raw_match = common_prefix(shape.prefix, cached.tokens) if cached else 0
    short_batch_eligible = (
        (last or history_budget_bytes == 0) and
        (k - 1) * p < INTRA_SHARING_MIN_SAVED_TOKENS and
        k * (p + width) <= FULL_BATCH_MAX_PADDED_TOKENS
    )
    candidates = []
    if raw_match == 0 and short_batch_eligible:
        candidates.append(Plan('full-path-batching', 0, 1))
    if not last:
        if p > 4096 and min(p, 8192) * kv_bytes_per_token <= history_budget_bytes:
            candidates.append(Plan('within-and-cross-request-sharing', 8192, 1))
        if min(p, 4096) * kv_bytes_per_token <= history_budget_bytes:
            candidates.append(Plan('within-and-cross-request-sharing', 4096, 1))
    candidates.append(Plan('within-request-sharing', 0, 1))
    if raw_match > 0 and short_batch_eligible:
        candidates.append(Plan('full-path-batching', 0, 1))
    candidates.append(Plan('full-path-microbatching', 0, microbatch))

    for plan in candidates:
        workspace = workspace_fn(shape, plan)
        if type(workspace) is not int or workspace < 0:
            raise ValueError('Backend returned an invalid workspace estimate')
        preview = history.preview(trajectory, workspace, memory_budget_bytes)
        if preview is None:
            continue
        victims, peak = preview
        if (plan.strategy == 'within-request-sharing' and raw_match > 0 and
                trajectory in victims and short_batch_eligible):
            batch_plan = Plan('full-path-batching', 0, 1)
            batch_ws = workspace_fn(shape, batch_plan)
            if type(batch_ws) is not int or batch_ws < 0:
                raise ValueError('Backend returned an invalid workspace estimate')
            batch_preview = history.preview(trajectory, batch_ws, memory_budget_bytes)
            if batch_preview is not None:
                b_victims, b_peak = batch_preview
                return batch_plan, batch_ws, b_victims, b_peak, 0, 0, 0, ()
        shares_history = plan.strategy in ('within-request-sharing', 'within-and-cross-request-sharing')
        surviving = (None if trajectory in victims else cached) if shares_history else None
        reuse = common_prefix(shape.prefix, surviving.tokens) if surviving else 0
        ret_tokens = 0 if (last or plan.cache_tokens == 0) else min(p, plan.cache_tokens)
        ret_bytes = ret_tokens * kv_bytes_per_token
        pub_victims, will_retain = history.preview_publish(trajectory, ret_bytes)
        if not will_retain:
            ret_tokens, ret_bytes, pub_victims = 0, 0, ()
        return plan, workspace, victims, peak, reuse, ret_tokens, ret_bytes, pub_victims
    return None


def select(offers, now, policy, max_wait):
    if not offers or policy not in POLICIES:
        raise ValueError('Require feasible offers and a known policy')
    fifo = lambda x: (x.request.arrival, x.request.sequence)
    shortest = lambda x: (x.seconds, *fifo(x))
    earliest = lambda x: (x.request.deadline, *fifo(x))
    if policy == 'fifo':
        return min(offers, key=fifo), 'fifo'
    if policy == 'sjf':
        return min(offers, key=shortest), 'shortest-predicted-service'
    if policy == 'edf':
        if any(o.request.deadline is None for o in offers):
            raise ValueError('EDF requires deadlines')
        return min(offers, key=earliest), 'earliest-deadline'
    if policy == 'cache-first':
        return min(offers, key=lambda x: (-x.reuse, *fifo(x))), 'largest-historical-match'
    if policy == 'prefix-adaptive' or policy in ABLATIONS:
        disabled = ABLATIONS.get(policy)
        fast_wait = FAST_WAIT_FRACTION * max_wait
        emergency_wait = EMERGENCY_WAIT_MULTIPLIER * max_wait
        is_fast_non_evicting = lambda o: (
            not o.evictions and not o.publication_evictions and o.retained_bytes == 0 and
            ((o.plan is not None and o.plan.strategy == 'full-path-batching') or
             (o.plan is None and o.seconds <= 0.1))
        )
        aged_fast = [o for o in offers if is_fast_non_evicting(o) and now - o.request.arrival >= fast_wait]
        if aged_fast and disabled != 'fast-wait-guard':
            return min(aged_fast, key=fifo), 'fast-wait-guard'
        emergency = [o for o in offers if now - o.request.arrival >= emergency_wait]
        if emergency and disabled != 'maximum-wait':
            return min(emergency, key=fifo), 'maximum-wait'
        warm = [o for o in offers if o.reuse > 0]
        if warm and disabled != 'warm-cache-continuation':
            return min(warm, key=fifo), 'warm-cache-continuation'
        non_evicting = [o for o in offers if not o.evictions and not o.publication_evictions]
        if disabled != 'non-evicting-fifo' and non_evicting and len(non_evicting) < len(offers):
            return min(non_evicting, key=fifo), 'non-evicting-fifo'
        return min(offers, key=fifo), 'fifo'
    aged = [o for o in offers if now - o.request.arrival >= max_wait]
    if aged:
        return min(aged, key=fifo), 'maximum-wait'
    return min(offers, key=shortest), 'shortest-predicted-service'
