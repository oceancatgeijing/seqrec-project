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
        key_padding_mask: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attended, attention = self.self_attn(
            hidden,
            hidden,
            hidden,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        hidden = self.norm1(hidden + self.dropout1(attended))
        hidden = self.norm2(hidden + self.dropout2(self.ffn(hidden)))
        return hidden, attention


class BERT4Rec(nn.Module):
    """Bidirectional Transformer model for masked item prediction.

    SASRec uses a causal mask for left-to-right next-item prediction, so a
    position can only attend to historical items. BERT4Rec uses bidirectional
    self-attention without a causal mask and learns by reconstructing randomly
    masked items in the sequence.
    """

    def __init__(
        self,
        num_items: int,
        hidden_size: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        max_seq_len: int,
        position_embedding_type: str = "learnable",
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        if position_embedding_type not in {"none", "learnable", "sinusoidal"}:
            raise ValueError("position_embedding_type must be one of: none, learnable, sinusoidal.")

        self.num_items = int(num_items)
        self.mask_token_id = self.num_items + 1
        self.vocab_size = self.num_items + 2
        self.hidden_size = int(hidden_size)
        self.max_seq_len = int(max_seq_len)
        self.position_embedding_type = position_embedding_type

        self.item_embedding = nn.Embedding(self.vocab_size, hidden_size, padding_idx=0)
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
        self.output = nn.Linear(hidden_size, self.vocab_size)

    def encode(self, item_seq: torch.Tensor, return_attention: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Encode sequences with bidirectional attention and padding mask only."""
        batch_size, seq_len = item_seq.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}.")

        positions = torch.arange(seq_len, device=item_seq.device).unsqueeze(0).expand(batch_size, seq_len)
        hidden = self.item_embedding(item_seq) + self._position_embeddings(positions)
        hidden = self.dropout(hidden)

        padding_mask = item_seq.eq(0)
        # No causal mask here: unlike SASRec, BERT4Rec uses bidirectional
        # context to recover masked items during masked item prediction.
        last_attention = None
        for index, layer in enumerate(self.encoder_layers):
            hidden, attention = layer(
                hidden,
                key_padding_mask=padding_mask,
                return_attention=return_attention and index == len(self.encoder_layers) - 1,
            )
            if attention is not None:
                last_attention = attention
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

    def forward(self, item_seq: torch.Tensor) -> torch.Tensor:
        hidden = self.encode(item_seq)
        return self.output(hidden)

    def get_attention_weights(self, item_seq: torch.Tensor) -> torch.Tensor | None:
        """Return last-layer attention weights with shape [batch, heads, seq_len, seq_len]."""
        _, attention = self.encode(item_seq, return_attention=True)
        return attention

    def score_items(self, item_seq: torch.Tensor, candidate_items: torch.Tensor) -> torch.Tensor:
        """Score candidates at the final [MASK] position for Top-K evaluation."""
        hidden = self.encode(item_seq)
        mask_positions = item_seq.eq(self.mask_token_id)
        has_mask = mask_positions.any(dim=1)
        fallback_positions = item_seq.ne(0).sum(dim=1).clamp(min=1) - 1
        mask_positions_idx = mask_positions.float().argmax(dim=1).long()
        positions = torch.where(has_mask, mask_positions_idx, fallback_positions)

        batch_index = torch.arange(item_seq.size(0), device=item_seq.device)
        logits = self.output(hidden[batch_index, positions])
        return logits.gather(dim=1, index=candidate_items)

    @torch.no_grad()
    def score(
        self,
        item_seq: Sequence[int],
        candidate_items: Sequence[int],
        max_seq_len: int,
        device: torch.device,
    ) -> list[float]:
        """Append/keep a final [MASK] token and score candidate next items."""
        self.eval()
        history = list(item_seq)[-(max_seq_len - 1) :]
        seq = history + [self.mask_token_id]
        padded = [0] * (max_seq_len - len(seq)) + seq
        item_seq_tensor = torch.tensor([padded], dtype=torch.long, device=device)
        candidate_tensor = torch.tensor([list(candidate_items)], dtype=torch.long, device=device)
        scores = self.score_items(item_seq_tensor, candidate_tensor)
        return scores.squeeze(0).detach().cpu().tolist()
