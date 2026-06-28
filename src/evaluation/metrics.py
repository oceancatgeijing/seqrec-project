from collections.abc import Mapping, Sequence

import numpy as np


def rank_items(candidate_items: Sequence[int], scores: Sequence[float]) -> list[int]:
    """Rank candidate items by score in descending order."""
    if len(candidate_items) != len(scores):
        raise ValueError("candidate_items and scores must have the same length.")

    scored_items = zip(candidate_items, scores, strict=True)
    return [item for item, _ in sorted(scored_items, key=lambda pair: (-float(pair[1]), int(pair[0])))]


def positive_rank(ranked_items: Sequence[int], target_item: int) -> int | None:
    """Return the 1-based rank of the target item, or None when absent."""
    for index, item_id in enumerate(ranked_items, start=1):
        if item_id == target_item:
            return index
    return None


def hit_rate_at_k(rank: int | None, k: int) -> float:
    return float(rank is not None and rank <= k)


def ndcg_at_k(rank: int | None, k: int) -> float:
    if rank is None or rank > k:
        return 0.0
    return float(1.0 / np.log2(rank + 1))


def mrr_at_k(rank: int | None, k: int) -> float:
    if rank is None or rank > k:
        return 0.0
    return float(1.0 / rank)


def coverage_at_k(recommended_items: set[int], num_items: int) -> float:
    if num_items <= 0:
        return 0.0
    return float(len(recommended_items) / num_items)


def average_popularity_at_k(ranked_lists: Sequence[Sequence[int]], item_popularity: Mapping[int, int], k: int) -> float:
    popularity_values: list[float] = []
    for ranked_items in ranked_lists:
        popularity_values.extend(float(item_popularity.get(item_id, 0)) for item_id in ranked_items[:k])

    if not popularity_values:
        return 0.0
    return float(np.mean(popularity_values))


def category_coverage_at_k(
    ranked_lists: Sequence[Sequence[int]],
    item_category: Mapping[int, str],
    k: int,
) -> float:
    all_categories = {category for category in item_category.values() if category}
    if not all_categories:
        return 0.0
    recommended_categories = {
        item_category[item_id]
        for ranked_items in ranked_lists
        for item_id in ranked_items[:k]
        if item_id in item_category and item_category[item_id]
    }
    return float(len(recommended_categories) / len(all_categories))


def compute_topk_metrics(
    ranked_lists: Sequence[Sequence[int]],
    target_items: Sequence[int],
    topk: Sequence[int],
    num_items: int,
    item_popularity: Mapping[int, int] | None = None,
    item_category: Mapping[int, str] | None = None,
) -> dict[str, float]:
    """Compute ranking metrics for multiple K values."""
    if len(ranked_lists) != len(target_items):
        raise ValueError("ranked_lists and target_items must have the same length.")
    if not ranked_lists:
        return {f"{metric}@{k}": 0.0 for k in topk for metric in ["HR", "NDCG", "MRR", "Coverage", "AvgPop"]}

    item_popularity = item_popularity or {}
    item_category = item_category or {}
    results: dict[str, float] = {}
    ranks = [positive_rank(ranked_items, target_item) for ranked_items, target_item in zip(ranked_lists, target_items, strict=True)]

    for k in topk:
        recommended_at_k = {item_id for ranked_items in ranked_lists for item_id in ranked_items[:k]}
        results[f"HR@{k}"] = float(np.mean([hit_rate_at_k(rank, k) for rank in ranks]))
        results[f"NDCG@{k}"] = float(np.mean([ndcg_at_k(rank, k) for rank in ranks]))
        results[f"MRR@{k}"] = float(np.mean([mrr_at_k(rank, k) for rank in ranks]))
        results[f"Coverage@{k}"] = coverage_at_k(recommended_at_k, num_items)
        results[f"AvgPop@{k}"] = average_popularity_at_k(ranked_lists, item_popularity, k)
        if item_category:
            results[f"CategoryCoverage@{k}"] = category_coverage_at_k(ranked_lists, item_category, k)

    return results


def compute_metrics_from_scores(
    candidate_items_list: Sequence[Sequence[int]],
    scores_list: Sequence[Sequence[float]],
    target_items: Sequence[int],
    topk: Sequence[int],
    num_items: int,
    item_popularity: Mapping[int, int] | None = None,
    item_category: Mapping[int, str] | None = None,
) -> dict[str, float]:
    """Rank scored candidates and compute Top-K recommendation metrics."""
    ranked_lists = [
        rank_items(candidate_items, scores)
        for candidate_items, scores in zip(candidate_items_list, scores_list, strict=True)
    ]
    return compute_topk_metrics(ranked_lists, target_items, topk, num_items, item_popularity, item_category)
