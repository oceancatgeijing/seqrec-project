import math
from collections.abc import Mapping, Sequence


def apply_popularity_penalty(
    candidate_items: Sequence[int],
    scores: Sequence[float],
    item_popularity: Mapping[int, int],
    alpha: float,
) -> list[float]:
    """Subtract alpha * log(1 + popularity) from each model score."""
    if alpha <= 0:
        return [float(score) for score in scores]
    return [
        float(score) - alpha * math.log1p(float(item_popularity.get(int(item_id), 0)))
        for item_id, score in zip(candidate_items, scores, strict=True)
    ]


def category_diversity_rerank(
    candidate_items: Sequence[int],
    scores: Sequence[float],
    item_category: Mapping[int, str],
    diversity_weight: float = 0.05,
) -> list[int]:
    """Greedily rerank items to avoid consecutive recommendations from the same category."""
    remaining = [
        (int(item_id), float(score))
        for item_id, score in zip(candidate_items, scores, strict=True)
    ]
    ranked_items: list[int] = []
    seen_categories: set[str] = set()
    previous_category: str | None = None

    while remaining:
        best_index = 0
        best_value = float("-inf")
        for index, (item_id, score) in enumerate(remaining):
            category = item_category.get(item_id)
            adjusted_score = score
            if category is not None:
                if category == previous_category:
                    adjusted_score -= diversity_weight
                if category not in seen_categories:
                    adjusted_score += diversity_weight
            if adjusted_score > best_value or (adjusted_score == best_value and item_id < remaining[best_index][0]):
                best_index = index
                best_value = adjusted_score

        item_id, _ = remaining.pop(best_index)
        ranked_items.append(item_id)
        previous_category = item_category.get(item_id)
        if previous_category is not None:
            seen_categories.add(previous_category)

    return ranked_items
