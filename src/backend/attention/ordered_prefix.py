"""Boundary-blind token-prefix reuse exclusively across completed requests."""

from backend.attention.cached_prefix import CachedPrefixExecutor, StatePrefixExecution
from backend.model.ordering import ORDERS
from backend.attention.sharing import common_prefix  # compatibility import for existing callers


class OrderedPrefixExecution(StatePrefixExecution):
    def __init__(self, predictor, upstream, batch_questions, order, cache_tokens=4096, capture=lambda: None):
        super().__init__(predictor, upstream, batch_questions, capture, cache_tokens, order, "blind")


class OrderingPrefixExecutor(CachedPrefixExecutor):
    def __init__(self, config, ledger):
        config = dict(config)
        order = config.get("prompt_order", "state-first")
        strategy = config.pop("execution_strategy", "prefix")
        if strategy != "prefix" or order not in ORDERS:
            raise ValueError("Invalid prefix execution configuration")
        if config.get("sharing_policy", "blind") != "blind":
            raise ValueError("Ordering prefix conditions require blind sharing")
        config["sharing_policy"] = "blind"
        super().__init__(config, ledger)
        self.order = order

    def metadata(self):
        result = super().metadata()
        result.update(name="nanojev-ordering-prefix-" + self.execution.order,
                      prompt_format="nanojev-segment-permutation-v1", execution_strategy="prefix")
        return result


def prefix(config, ledger):
    return OrderingPrefixExecutor(config, ledger)
