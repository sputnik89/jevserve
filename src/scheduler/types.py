from dataclasses import dataclass
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class Shape:
    prefix: Tuple[int, ...]
    suffix_lengths: Tuple[int, ...]

    def __post_init__(self):
        if not self.prefix or not self.suffix_lengths or any(n < 1 for n in self.suffix_lengths):
            raise ValueError('Require a nonempty common prefix and complete candidate suffixes')

    def features(self):
        return {'prefix_tokens': len(self.prefix), 'candidate_count': len(self.suffix_lengths),
                'suffix_tokens': sum(self.suffix_lengths), 'max_suffix_tokens': max(self.suffix_lengths)}


@dataclass(frozen=True)
class Request:
    payload: dict
    trajectory: str
    step: int
    last: bool
    arrival: float
    deadline: Optional[float]
    sequence: int
    shape: Shape

    @property
    def id(self):
        return self.payload['id']


@dataclass(frozen=True)
class History:
    request_id: str
    tokens: Tuple[int, ...]
    value: Any
    nbytes: int


@dataclass(frozen=True)
class Plan:
    strategy: str = 'within-and-cross-request-sharing'
    cache_tokens: int = 8192
    microbatch: int = 1

    def as_dict(self):
        return {'strategy': self.strategy, 'cache_tokens': self.cache_tokens,
                'microbatch': self.microbatch}


@dataclass(frozen=True)
class Offer:
    request: Request
    seconds: float
    reuse: int
    peak_bytes: int
    evictions: Tuple[str, ...]
    workspace_bytes: int
    plan: Optional[Plan] = None
    retained_tokens: int = 0
    retained_bytes: int = 0
    publication_evictions: Tuple[str, ...] = ()


@dataclass
class ExecutionResult:
    response: dict
    history: History
    trace: dict


def common_prefix(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))
