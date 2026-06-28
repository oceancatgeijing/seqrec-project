import torch
from torch import nn


class CrossEntropyLoss(nn.Module):
    """Vocabulary-level item classification loss that ignores padding id."""

    def __init__(self, ignore_index: int = 0) -> None:
        super().__init__()
        self.loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.loss(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
