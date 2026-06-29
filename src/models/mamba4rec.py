from collections.abc import Sequence

import torch
from torch import nn

try:
    from mamba_ssm import Mamba
except Exception:  # pragma: no cover - optional CUDA extension dependency.
    Mamba = None


class FeedForward(nn.Module):
    """Position-wise feed-forward block used by the official Mamba4Rec code."""

    def __init__(self, hidden_size: int, inner_size: int, dropout: float):
        super().__init__()
        self.dense_1 = nn.Linear(hidden_size, inner_size)
        self.dense_2 = nn.Linear(inner_size, hidden_size)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        residual = hidden
        hidden = self.dense_1(hidden)
        hidden = self.activation(hidden)
        hidden = self.dropout(hidden)
        hidden = self.dense_2(hidden)
        hidden = self.dropout(hidden)
        return self.layer_norm(hidden + residual)


class MambaLayer(nn.Module):
    """Official Mamba4Rec layer: Mamba block, residual LayerNorm, and FFN."""

    def __init__(
        self,
        hidden_size: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dropout: float,
        use_residual: bool,
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                "Mamba4Rec requires optional dependency 'mamba-ssm'. "
                "Install it with: pip install causal-conv1d mamba-ssm"
            )
        self.use_residual = bool(use_residual)
        self.mamba = Mamba(
            d_model=hidden_size,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.ffn = FeedForward(hidden_size=hidden_size, inner_size=hidden_size * 4, dropout=dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        residual = hidden
        hidden = self.mamba(hidden)
        hidden = self.dropout(hidden)
        if self.use_residual:
            hidden = hidden + residual
        hidden = self.layer_norm(hidden)
        return self.ffn(hidden)


class Mamba4Rec(nn.Module):
    """Mamba4Rec adapted from the official RecBole implementation.

    The official model uses item embeddings followed by stacked selective SSM
    (Mamba) layers and scores next items with the last sequence representation.
    This project-native version keeps the same backbone while using our shared
    data pipeline, losses, and evaluator.
    """

    def __init__(
        self,
        num_items: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        d_state: int,
        d_conv: int,
        expand: int,
        max_seq_len: int,
        scoring: str = "dot",
    ):
        super().__init__()
        if scoring not in {"dot", "linear"}:
            raise ValueError("scoring must be either 'dot' or 'linear'.")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        self.num_items = int(num_items)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.max_seq_len = int(max_seq_len)
        self.scoring = scoring

        self.item_embedding = nn.Embedding(self.num_items + 1, hidden_size, padding_idx=0)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        self.mamba_layers = nn.ModuleList(
            [
                MambaLayer(
                    hidden_size=hidden_size,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dropout=dropout,
                    use_residual=num_layers > 1,
                )
                for _ in range(num_layers)
            ]
        )
        if scoring == "linear":
            self.output = nn.Linear(hidden_size, self.num_items + 1)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def encode(self, item_seq: torch.Tensor) -> torch.Tensor:
        """Encode all positions with the left-to-right Mamba backbone."""
        if item_seq.size(1) > self.max_seq_len:
            raise ValueError(f"Sequence length {item_seq.size(1)} exceeds max_seq_len={self.max_seq_len}.")

        padding_mask = item_seq.eq(0)
        hidden = self.item_embedding(item_seq)
        hidden = self.dropout(hidden)
        hidden = self.layer_norm(hidden)
        hidden = hidden.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        for layer in self.mamba_layers:
            hidden = layer(hidden)
            hidden = hidden.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return hidden

    def sequence_logits(self, item_seq: torch.Tensor) -> torch.Tensor:
        hidden = self.encode(item_seq)
        if self.scoring == "linear":
            return self.output(hidden)
        return hidden @ self.item_embedding.weight.t()

    def score_sequence_items(self, item_seq: torch.Tensor, candidate_items: torch.Tensor) -> torch.Tensor:
        hidden = self.encode(item_seq)
        if self.scoring == "linear":
            logits = self.output(hidden)
            return logits.gather(dim=2, index=candidate_items)

        candidate_embeddings = self.item_embedding(candidate_items)
        return (hidden.unsqueeze(2) * candidate_embeddings).sum(dim=-1)

    def score_items(self, item_seq: torch.Tensor, candidate_items: torch.Tensor) -> torch.Tensor:
        hidden = self.encode(item_seq)
        batch_index = torch.arange(item_seq.size(0), device=item_seq.device)
        last_hidden = hidden[batch_index, item_seq.size(1) - 1]

        if self.scoring == "linear":
            logits = self.output(last_hidden)
            return logits.gather(dim=1, index=candidate_items)

        candidate_embeddings = self.item_embedding(candidate_items)
        return (last_hidden.unsqueeze(1) * candidate_embeddings).sum(dim=-1)

    def forward(self, item_seq: torch.Tensor, candidate_items: torch.Tensor | None = None) -> torch.Tensor:
        if candidate_items is not None:
            return self.score_items(item_seq, candidate_items)
        return self.sequence_logits(item_seq)

    @torch.no_grad()
    def score(
        self,
        item_seq: Sequence[int],
        candidate_items: Sequence[int],
        max_seq_len: int,
        device: torch.device,
    ) -> list[float]:
        self.eval()
        seq = list(item_seq)[-max_seq_len:]
        padded = [0] * (max_seq_len - len(seq)) + seq
        item_seq_tensor = torch.tensor([padded], dtype=torch.long, device=device)
        candidate_tensor = torch.tensor([list(candidate_items)], dtype=torch.long, device=device)
        scores = self.score_items(item_seq_tensor, candidate_tensor)
        return scores.squeeze(0).detach().cpu().tolist()
