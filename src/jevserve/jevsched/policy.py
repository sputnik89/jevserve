"""Policies select a ready request, never an execution strategy."""
import math

POLICIES = ('fifo', 'sjf', 'edf', 'cache-first', 'adaptive')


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
    def work(shape, reuse):
        p, k = len(shape.prefix), len(shape.suffix_lengths)
        if not 0 <= reuse <= p:
            raise ValueError('Invalid historical match length')
        width = max(shape.suffix_lengths)
        tokens = p - reuse + k * width
        attention = (p * (p + 1) - reuse * (reuse + 1)) / 2 + k * width * (p + (width + 1) / 2)
        return max(1., tokens + attention / 8192.)

    @staticmethod
    def bucket(shape, reuse):
        return (len(shape.prefix).bit_length(), len(shape.suffix_lengths).bit_length(), bool(reuse))

    def predict(self, shape, reuse):
        rate = self.buckets.get(self.bucket(shape, reuse), self.rate)
        return self.fixed + rate * self.work(shape, reuse)

    def observe(self, shape, reuse, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid observed service time')
        sample = max(1e-12, seconds - self.fixed) / self.work(shape, reuse)
        key = self.bucket(shape, reuse)
        self.buckets[key] = (1 - self.alpha) * self.buckets.get(key, self.rate) + self.alpha * sample
        self.rate = (1 - self.alpha) * self.rate + self.alpha * sample
        self.observations += 1

    def metadata(self):
        return {'seconds_per_unit': self.initial, 'fixed_seconds': self.fixed, 'alpha': self.alpha,
                'observations': self.observations, 'updated_rate': self.rate,
                'buckets': {str(k): v for k, v in self.buckets.items()}}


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
    aged = [o for o in offers if now - o.request.arrival >= max_wait]
    if aged:
        return min(aged, key=fifo), 'maximum-wait'
    return min(offers, key=shortest), 'shortest-predicted-service'
