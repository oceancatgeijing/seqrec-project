from collections import Counter
from collections.abc import Iterable, Sequence


class PopularityRecommender:
    """Popularity baseline ranked by global item frequency."""

    def __init__(self) -> None:
        self.item_counts: Counter[int] = Counter()
        self.ranked_items: list[int] = []

    def fit(self, sequences: Iterable[Sequence[int]]) -> None:
        self.item_counts.clear()
        for seq in sequences:
            self.item_counts.update(int(item_id) for item_id in seq)

        self.ranked_items = [
            item_id
            for item_id, _ in sorted(self.item_counts.items(), key=lambda pair: (-pair[1], pair[0]))
        ]

    def score(self, item_seq: Sequence[int], candidate_items: Sequence[int]) -> list[float]:
        return [float(self.item_counts.get(int(item_id), 0)) for item_id in candidate_items]

    def recommend(self, seen_items: set[int] | None = None, topk: int = 10) -> list[int]:
        seen_items = seen_items or set()
        return [item for item in self.ranked_items if item not in seen_items][:topk]
