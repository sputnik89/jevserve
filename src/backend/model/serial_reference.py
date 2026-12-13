"""Memory-bounded independent reference for correctness checks on OOM baselines."""
from types import SimpleNamespace

from backend.model.ordering import OrderingExecutor


def serial_backbone(body):
    import torch

    class SerialBackbone(torch.nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original

        def forward(self, input_ids, attention_mask, use_cache):
            if use_cache:
                raise ValueError("Correctness reference requires independent full forwards")
            hidden = None
            for index, length in enumerate(attention_mask.sum(dim=1).tolist()):
                tokens = input_ids[index:index + 1, :length]
                mask = attention_mask[index:index + 1, :length]
                result = self.original(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
                if hidden is None:
                    hidden = result.new_zeros((*input_ids.shape, result.shape[-1]))
                hidden[index, :length] = result[0]
                del result
            return SimpleNamespace(last_hidden_state=hidden)

    return SerialBackbone(body)


class SerialReference(OrderingExecutor):
    def __init__(self, config, ledger):
        super().__init__(config, ledger)
        model = self.predictor.model
        model.backbone = serial_backbone(model.backbone)

    def metadata(self):
        return {**super().metadata(), "name": "nanojev-independent-serial-reference",
                "correctness_only": True, "execution": "Independent unpadded backbone forwards, use_cache=False; "
                "complete original DecisionModel.forward set head"}


def reference(config, ledger):
    return SerialReference(config, ledger)
