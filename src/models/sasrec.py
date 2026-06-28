from collections.abc import Sequence

import torch
from torch import nn


def build_sinusoidal_position_embedding(max_seq_len: int, hidden_size: int) -> torch.Tensor:
    positions = torch.arange(max_seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, hidden_size, 2, dtype=torch.float) * (-torch.log(torch.tensor(10000.0)) / hidden_size))
    embeddings = torch.zeros(max_seq_len, hidden_size)
    embeddings[:, 0::2] = torch.sin(positions * div_term)
    embeddings[:, 1::2] = torch.cos(positions * div_term[: embeddings[:, 1::2].shape[1]])
    return embeddings


class SelfAttentionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(
        self,
        hidden: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attended, attention = self.self_attn(
            hidden,
            hidden,
            hidden,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        hidden = self.norm1(hidden + self.dropout1(attended))
        hidden = self.norm2(hidden + self.dropout2(self.ffn(hidden)))
        return hidden, attention


class SASRec(nn.Module):
    """Unidirectional self-attention model for sequential recommendation."""

    def __init__(
        self,
        num_items: int,
        hidden_size: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        max_seq_len: int,
        scoring: str = "dot",
        position_embedding_type: str = "learnable",
    ):
        super().__init__()
        if scoring not in {"dot", "linear"}:
            raise ValueError("scoring must be either 'dot' or 'linear'.")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        if position_embedding_type not in {"none", "learnable", "sinusoidal"}:
            raise ValueError("position_embedding_type must be one of: none, learnable, sinusoidal.")

        self.num_items = int(num_items)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.max_seq_len = int(max_seq_len)
        self.scoring = scoring
        self.position_embedding_type = position_embedding_type

        self.item_embedding = nn.Embedding(self.num_items + 1, hidden_size, padding_idx=0)
        if position_embedding_type == "learnable":
            self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        elif position_embedding_type == "sinusoidal":
            self.register_buffer(
                "sinusoidal_position_embedding",
                build_sinusoidal_position_embedding(max_seq_len, hidden_size),
                persistent=False,
            )
        self.dropout = nn.Dropout(dropout)
        self.encoder_layers = nn.ModuleList(
            [SelfAttentionBlock(hidden_size, num_heads, dropout) for _ in range(num_layers)]
        )
        self.layer_norm = nn.LayerNorm(hidden_size)

        if scoring == "linear":
            self.output = nn.Linear(hidden_size, self.num_items + 1)

    def encode(self, item_seq: torch.Tensor, return_attention: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Encode all positions with causal self-attention."""
        batch_size, seq_len = item_seq.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}.")

        positions = torch.arange(seq_len, device=item_seq.device).unsqueeze(0).expand(batch_size, seq_len)
        hidden = self.item_embedding(item_seq) + self._position_embeddings(positions)
        hidden = self.dropout(hidden)

        padding_mask = item_seq.eq(0)
        # Causal mask blocks attention to future positions. Entry (i, j)=True means
        # position i cannot attend to position j, so SASRec only uses historical items.
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=item_seq.device),
            diagonal=1,
        )
        # Use a per-sample mask instead of key_padding_mask. With left padding,
        # key_padding_mask plus a causal mask can fully mask padding query rows
        # on CUDA, which may produce NaNs. Non-padding queries cannot attend to
        # padding keys; padding queries attend only to themselves and are zeroed
        # after each block.
        attention_mask = causal_mask.unsqueeze(0).expand(batch_size, seq_len, seq_len).clone()
        attention_mask = attention_mask | padding_mask.unsqueeze(1).expand(batch_size, seq_len, seq_len)
        if padding_mask.any():
            batch_indices, position_indices = padding_mask.nonzero(as_tuple=True)
            attention_mask[batch_indices, position_indices, :] = True
            attention_mask[batch_indices, position_indices, position_indices] = False
        attention_mask = attention_mask.repeat_interleave(self.num_heads, dim=0)
        last_attention = None
        for index, layer in enumerate(self.encoder_layers):
            hidden, attention = layer(
                hidden,
                attn_mask=attention_mask,
                key_padding_mask=None,
                return_attention=return_attention and index == len(self.encoder_layers) - 1,
            )
            if attention is not None:
                last_attention = attention
            hidden = hidden.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        hidden = self.layer_norm(hidden)
        hidden = hidden.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        if return_attention:
            return hidden, last_attention
        return hidden

    def _position_embeddings(self, positions: torch.Tensor) -> torch.Tensor:
        if self.position_embedding_type == "none":
            return torch.zeros(*positions.shape, self.hidden_size, device=positions.device)
        if self.position_embedding_type == "learnable":
            return self.position_embedding(positions)
        return self.sinusoidal_position_embedding[positions]

    def sequence_logits(self, item_seq: torch.Tensor) -> torch.Tensor:
        """Return logits for next-item prediction at every sequence position."""
        hidden = self.encode(item_seq)
        if self.scoring == "linear":
            return self.output(hidden)
        return hidden @ self.item_embedding.weight.t()

    def get_attention_weights(self, item_seq: torch.Tensor) -> torch.Tensor | None:
        """Return last-layer attention weights with shape [batch, heads, seq_len, seq_len]."""
        _, attention = self.encode(item_seq, return_attention=True)
        return attention

    def score_sequence_items(self, item_seq: torch.Tensor, candidate_items: torch.Tensor) -> torch.Tensor:
        """Score position-wise candidates with shape [batch, seq_len, num_candidates]."""
        hidden = self.encode(item_seq)
        if self.scoring == "linear":
            logits = self.output(hidden)
            return logits.gather(dim=2, index=candidate_items)

        candidate_embeddings = self.item_embedding(candidate_items)
        return (hidden.unsqueeze(2) * candidate_embeddings).sum(dim=-1)

    def score_items(self, item_seq: torch.Tensor, candidate_items: torch.Tensor) -> torch.Tensor:
        """Score candidates from the last non-padding position for evaluation."""
        hidden = self.encode(item_seq)
        batch_index = torch.arange(item_seq.size(0), device=item_seq.device)
        # Inputs are left-padded, so the most recent real item is always at the
        # final column after truncation/padding, not at ``length - 1``.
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
        """Score one user history for the shared Top-K evaluator."""
        self.eval()
        seq = list(item_seq)[-max_seq_len:]
        padded = [0] * (max_seq_len - len(seq)) + seq
        item_seq_tensor = torch.tensor([padded], dtype=torch.long, device=device)
        candidate_tensor = torch.tensor([list(candidate_items)], dtype=torch.long, device=device)
        scores = self.score_items(item_seq_tensor, candidate_tensor)
        return scores.squeeze(0).detach().cpu().tolist()
