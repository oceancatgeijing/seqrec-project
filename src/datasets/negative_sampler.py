import random
from collections.abc import Iterable


class NegativeSampler:
    """Uniform negative sampler over item ids."""

    def __init__(self, num_items: int, seed: int = 42):
        self.num_items = num_items
        self.rng = random.Random(seed)

    def sample(self, positives: Iterable[int], num_samples: int) -> list[int]:
        positive_set = set(positives)
        negatives: list[int] = []

        while len(negatives) < num_samples:
            item_id = self.rng.randint(1, self.num_items)
            if item_id not in positive_set:
                negatives.append(item_id)

        return negatives
