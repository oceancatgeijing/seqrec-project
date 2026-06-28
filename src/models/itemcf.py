from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from math import log, sqrt


class ItemCFRecommender:
    """Item-based collaborative filtering recommender."""

    def __init__(
        self,
        similarity: str = "cosine",
        topk_neighbors: int = 100,
        top_n_recent: int | None = None,
    ) -> None:
        if similarity not in {"cosine", "iuf"}:
            raise ValueError("similarity must be one of: cosine, iuf.")
        self.similarity = similarity
        self.topk_neighbors = int(topk_neighbors)
        self.top_n_recent = top_n_recent
        self.item_counts: Counter[int] = Counter()
        self.sim_matrix: dict[int, dict[int, float]] = {}

    def fit(self, sequences: Iterable[Sequence[int]]) -> None:
        co_counts: dict[int, Counter[int]] = defaultdict(Counter)
        self.item_counts.clear()

        for seq in sequences:
            unique_items = list(dict.fromkeys(int(item_id) for item_id in seq))
            self.item_counts.update(unique_items)
            if len(unique_items) < 2:
                continue

            weight = 1.0
            if self.similarity == "iuf":
                weight = 1.0 / log(1.0 + len(unique_items))

            for item_i in unique_items:
                for item_j in unique_items:
                    if item_i != item_j:
                        co_counts[item_i][item_j] += weight

        self.sim_matrix = {}
        for item_i, neighbors in co_counts.items():
            scored_neighbors = {}
            for item_j, co_count in neighbors.items():
                denominator = sqrt(self.item_counts[item_i] * self.item_counts[item_j])
                if denominator > 0:
                    scored_neighbors[item_j] = float(co_count / denominator)

            top_neighbors = sorted(scored_neighbors.items(), key=lambda pair: (-pair[1], pair[0]))
            if self.topk_neighbors > 0:
                top_neighbors = top_neighbors[: self.topk_neighbors]
            self.sim_matrix[item_i] = dict(top_neighbors)

    def score(self, item_seq: Sequence[int], candidate_items: Sequence[int]) -> list[float]:
        candidate_set = set(int(item_id) for item_id in candidate_items)
        scores = {item_id: 0.0 for item_id in candidate_set}
        recent_items = self._recent_items(item_seq)

        for offset, history_item in enumerate(reversed(recent_items), start=1):
            recency_weight = 1.0 / offset
            for neighbor_item, similarity in self.sim_matrix.get(history_item, {}).items():
                if neighbor_item in candidate_set:
                    scores[neighbor_item] += recency_weight * similarity

        return [float(scores[int(item_id)]) for item_id in candidate_items]

    def recommend(self, item_seq: Sequence[int], topk: int = 10) -> list[int]:
        seen_items = set(int(item_id) for item_id in item_seq)
        scores: Counter[int] = Counter()
        recent_items = self._recent_items(item_seq)

        for offset, history_item in enumerate(reversed(recent_items), start=1):
            recency_weight = 1.0 / offset
            for neighbor_item, similarity in self.sim_matrix.get(history_item, {}).items():
                if neighbor_item not in seen_items:
                    scores[neighbor_item] += recency_weight * similarity

        return [
            item_id
            for item_id, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:topk]
        ]

    def _recent_items(self, item_seq: Sequence[int]) -> list[int]:
        seq = [int(item_id) for item_id in item_seq]
        if self.top_n_recent is None or self.top_n_recent <= 0:
            return seq
        return seq[-self.top_n_recent :]
