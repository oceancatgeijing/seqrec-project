import torch
from torch import nn


class BCELossWithLogits(nn.Module):
    """Sampled BCE loss with positive labels=1 and negative labels=0."""

    def __init__(self) -> None:
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss(reduction="none")

    def forward(
        self,
        positive_scores: torch.Tensor,
        negative_scores: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = torch.cat([positive_scores.unsqueeze(-1), negative_scores], dim=-1)
        labels = torch.zeros_like(logits)
        labels[..., 0] = 1.0
        loss = self.loss(logits, labels)

        if mask is not None:
            expanded_mask = mask.unsqueeze(-1).expand_as(loss)
            return loss[expanded_mask].mean()
        return loss.mean()
