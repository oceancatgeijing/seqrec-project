from collections.abc import Sequence

import torch
from torch import nn


class GRU4Rec(nn.Module):
    """GRU4Rec for next-item prediction with sampled candidate scoring."""

    def __init__(
        self,
        num_items: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        scoring: str = "dot",
    ):
        super().__init__()
        if scoring not in {"dot", "linear"}:
            raise ValueError("scoring must be either 'dot' or 'linear'.")

        self.num_items = int(num_items)
        self.embedding_dim = int(embedding_dim)
        self.hidden_size = int(hidden_size)
        self.scoring = scoring

        self.item_embedding = nn.Embedding(self.num_items + 1, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        if scoring == "dot":
            self.hidden_projection = (
                nn.Identity() if hidden_size == embedding_dim else nn.Linear(hidden_size, embedding_dim)
            )
        else:
            self.output = nn.Linear(hidden_size, self.num_items + 1)

    def encode(self, item_seq: torch.Tensor) -> torch.Tensor:
        """Encode sequences and return the last non-padding hidden state."""
        mask = item_seq.ne(0)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        embeddings = self.item_embedding(item_seq)
        packed = nn.utils.rnn.pack_padded_sequence(
            embeddings,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        return hidden[-1]

    def score_items(self, item_seq: torch.Tensor, candidate_items: torch.Tensor) -> torch.Tensor:
        """Score candidate items for each sequence in a batch."""
        user_state = self.encode(item_seq)

        if self.scoring == "linear":
            logits = self.output(user_state)
            return logits.gather(dim=1, index=candidate_items)

        query = self.hidden_projection(user_state)
        candidate_embeddings = self.item_embedding(candidate_items)
        return (query.unsqueeze(1) * candidate_embeddings).sum(dim=-1)

    def forward(self, item_seq: torch.Tensor, candidate_items: torch.Tensor | None = None) -> torch.Tensor:
        if candidate_items is not None:
            return self.score_items(item_seq, candidate_items)

        user_state = self.encode(item_seq)
        if self.scoring == "linear":
            return self.output(user_state)
        query = self.hidden_projection(user_state)
        return query @ self.item_embedding.weight.t()

    @torch.no_grad()
    def score(
        self,
        item_seq: Sequence[int],
        candidate_items: Sequence[int],
        max_seq_len: int,
        device: torch.device,
    ) -> list[float]:
        """Score one example for the shared evaluator."""
        self.eval()
        seq = list(item_seq)[-max_seq_len:]
        padded = [0] * (max_seq_len - len(seq)) + seq
        item_seq_tensor = torch.tensor([padded], dtype=torch.long, device=device)
        candidate_tensor = torch.tensor([list(candidate_items)], dtype=torch.long, device=device)
        scores = self.score_items(item_seq_tensor, candidate_tensor)
        return scores.squeeze(0).detach().cpu().tolist()
