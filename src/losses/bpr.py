import torch
from torch import nn


class BPRLoss(nn.Module):
    """Bayesian Personalized Ranking loss for one positive and many negatives."""

    def forward(
        self,
        positive_scores: torch.Tensor,
        negative_scores: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = -torch.log(torch.sigmoid(positive_scores.unsqueeze(-1) - negative_scores) + 1e-8)

        if mask is not None:
            expanded_mask = mask.unsqueeze(-1).expand_as(loss)
            return loss[expanded_mask].mean()
        return loss.mean()
