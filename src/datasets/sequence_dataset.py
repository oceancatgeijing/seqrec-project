from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SequenceExample:
    user_id: int
    item_seq: list[int]
    target_item: int


class SequenceDataset(Dataset):
    """Dataset for next-item prediction from historical item sequences."""

    def __init__(self, examples: list[SequenceExample], max_seq_len: int, pad_token: int = 0):
        self.examples = examples
        self.max_seq_len = max_seq_len
        self.pad_token = pad_token

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        seq = example.item_seq[-self.max_seq_len :]
        padding = [self.pad_token] * (self.max_seq_len - len(seq))
        padded_seq = padding + seq

        return {
            "user_id": torch.tensor(example.user_id, dtype=torch.long),
            "item_seq": torch.tensor(padded_seq, dtype=torch.long),
            "target_item": torch.tensor(example.target_item, dtype=torch.long),
        }
