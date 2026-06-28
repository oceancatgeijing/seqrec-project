import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from src.evaluation.metrics import compute_topk_metrics, rank_items
from src.evaluation.rerank import apply_popularity_penalty, category_diversity_rerank


ScoreFn = Callable[[list[int], list[int]], Sequence[float] | np.ndarray | torch.Tensor]
LOGGER = logging.getLogger(__name__)


class Evaluator:
    """Model-agnostic Top-K evaluator for next-item prediction."""

    def __init__(
        self,
        topk: Sequence[int],
        num_items: int,
        item_popularity: Mapping[int, int] | None = None,
        item_category: Mapping[int, str] | None = None,
        num_negative_samples: int = 99,
        allow_sampling_with_replacement: bool = False,
        full_ranking: bool = False,
        popularity_penalty_alpha: float = 0.0,
        category_diversity: bool = False,
        category_diversity_weight: float = 0.05,
        max_eval_users: int | None = None,
        log_interval: int | None = None,
        batch_size: int = 1,
        seed: int = 42,
        logger: logging.Logger | None = None,
    ):
        if not topk:
            raise ValueError("topk must not be empty.")
        self.topk = sorted(set(int(k) for k in topk))
        self.num_items = int(num_items)
        self.item_popularity = {int(item_id): int(count) for item_id, count in (item_popularity or {}).items()}
        self.item_category = {int(item_id): str(category) for item_id, category in (item_category or {}).items()}
        self.num_negative_samples = int(num_negative_samples)
        self.allow_sampling_with_replacement = bool(allow_sampling_with_replacement)
        self.full_ranking = full_ranking
        self.popularity_penalty_alpha = float(popularity_penalty_alpha)
        self.category_diversity = bool(category_diversity)
        self.category_diversity_weight = float(category_diversity_weight)
        self.max_eval_users = int(max_eval_users) if max_eval_users is not None else None
        self.log_interval = int(log_interval) if log_interval is not None else 0
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.logger = logger or LOGGER
        self._warned_insufficient_negatives = False
        self._warned_no_negatives = False

    def evaluate(
        self,
        examples: Sequence[dict[str, Any] | tuple[list[int], int]],
        score_fn: ScoreFn,
        full_ranking: bool | None = None,
        split_name: str = "eval",
    ) -> dict[str, float]:
        """Evaluate one validation or test split."""
        use_full_ranking = self.full_ranking if full_ranking is None else full_ranking
        actual_eval_users_before_sampling = len(examples)
        examples_to_evaluate = self._select_eval_examples(examples)
        total_examples = len(examples_to_evaluate)
        ranked_lists: list[list[int]] = []
        target_items: list[int] = []
        num_negative_items: list[int] = []
        num_skipped_users = 0
        num_insufficient_negatives = 0
        rng = random.Random(self.seed)
        start_time = time.perf_counter()

        self.logger.info(
            "Starting %s evaluation: total_users=%d, full_ranking=%s, requested_negatives=%d, batch_size=%d",
            split_name,
            total_examples,
            use_full_ranking,
            self.num_negative_samples,
            self.batch_size,
        )

        for index, example in enumerate(examples_to_evaluate, start=1):
            item_seq, target_item = self._parse_example(example)
            candidate_items = self._build_candidates(item_seq, target_item, use_full_ranking, rng)
            if candidate_items is None:
                num_skipped_users += 1
                self._maybe_log_progress(split_name, index, total_examples, start_time)
                continue
            actual_negatives = max(len(candidate_items) - 1, 0)
            num_negative_items.append(actual_negatives)
            if not use_full_ranking and actual_negatives < self.num_negative_samples:
                num_insufficient_negatives += 1
            with torch.no_grad():
                scores = self._to_score_list(score_fn(item_seq, candidate_items))
            scores = apply_popularity_penalty(
                candidate_items,
                scores,
                self.item_popularity,
                self.popularity_penalty_alpha,
            )
            if self.category_diversity and self.item_category:
                ranked_items = category_diversity_rerank(
                    candidate_items,
                    scores,
                    self.item_category,
                    self.category_diversity_weight,
                )
            else:
                ranked_items = rank_items(candidate_items, scores)
            ranked_lists.append(ranked_items)
            target_items.append(target_item)
            self._maybe_log_progress(split_name, index, total_examples, start_time)

        if not ranked_lists:
            self.logger.warning("No examples were evaluated because no candidate negatives were available.")

        metrics = compute_topk_metrics(
            ranked_lists=ranked_lists,
            target_items=target_items,
            topk=self.topk,
            num_items=self.num_items,
            item_popularity=self.item_popularity,
            item_category=self.item_category,
        )
        metrics.update(
            self._build_protocol_stats(
                num_negative_items=num_negative_items,
                num_skipped_users=num_skipped_users,
                num_insufficient_negatives=num_insufficient_negatives,
                full_ranking=use_full_ranking,
                actual_eval_users_before_sampling=actual_eval_users_before_sampling,
            )
        )
        elapsed = time.perf_counter() - start_time
        users_per_second = len(num_negative_items) / elapsed if elapsed > 0 else 0.0
        self.logger.info(
            "Finished %s evaluation: evaluated_users=%d, skipped_users=%d, elapsed=%.2fs, users/s=%.2f",
            split_name,
            len(num_negative_items),
            num_skipped_users,
            elapsed,
            users_per_second,
        )
        return metrics

    def evaluate_valid_test(
        self,
        valid_examples: Sequence[dict[str, Any] | tuple[list[int], int]],
        test_examples: Sequence[dict[str, Any] | tuple[list[int], int]],
        score_fn: ScoreFn,
        full_ranking: bool | None = None,
    ) -> dict[str, dict[str, float]]:
        """Evaluate validation and test splits with the same protocol."""
        return {
            "valid": self.evaluate(valid_examples, score_fn, full_ranking, split_name="valid"),
            "test": self.evaluate(test_examples, score_fn, full_ranking, split_name="test"),
        }

    def _maybe_log_progress(
        self,
        split_name: str,
        current: int,
        total: int,
        start_time: float,
    ) -> None:
        if self.log_interval <= 0:
            return
        if current < total and current % self.log_interval != 0:
            return
        elapsed = time.perf_counter() - start_time
        users_per_second = current / elapsed if elapsed > 0 else 0.0
        self.logger.info(
            "%s evaluation progress: %d/%d users, elapsed=%.2fs, users/s=%.2f",
            split_name,
            current,
            total,
            elapsed,
            users_per_second,
        )

    def _parse_example(self, example: dict[str, Any] | tuple[list[int], int]) -> tuple[list[int], int]:
        if isinstance(example, dict):
            return list(example["item_seq"]), int(example["target_item"])

        item_seq, target_item = example
        return list(item_seq), int(target_item)

    def _select_eval_examples(
        self,
        examples: Sequence[dict[str, Any] | tuple[list[int], int]],
    ) -> Sequence[dict[str, Any] | tuple[list[int], int]]:
        if self.max_eval_users is None or self.max_eval_users <= 0 or len(examples) <= self.max_eval_users:
            return examples

        rng = random.Random(self.seed)
        selected_indices = sorted(rng.sample(range(len(examples)), self.max_eval_users))
        return [examples[index] for index in selected_indices]

    def _build_candidates(
        self,
        item_seq: Sequence[int],
        target_item: int,
        full_ranking: bool,
        rng: random.Random,
    ) -> list[int] | None:
        seen_items = set(int(item_id) for item_id in item_seq)

        if full_ranking:
            return [target_item] + [
                item_id
                for item_id in range(1, self.num_items + 1)
                if item_id != target_item and item_id not in seen_items
            ]
        if self.num_negative_samples <= 0:
            return [target_item]

        negatives = self._sample_negatives(positives=seen_items | {target_item}, rng=rng)
        if not negatives:
            if not self._warned_no_negatives:
                self.logger.warning(
                    "Skipping users with no available negative items under sampled evaluation. "
                    "Use full_ranking=True for dense or very small datasets."
                )
                self._warned_no_negatives = True
            return None
        return [target_item] + negatives

    def _sample_negatives(self, positives: set[int], rng: random.Random) -> list[int]:
        if self.num_negative_samples <= 0:
            return []
        positives_in_vocab = {item_id for item_id in positives if 1 <= item_id <= self.num_items}
        available_count = self.num_items - len(positives_in_vocab)
        if available_count <= 0:
            return []
        if self.allow_sampling_with_replacement:
            if available_count < self.num_negative_samples and not self._warned_insufficient_negatives:
                self.logger.warning(
                    "Only %d unique negative items are available, sampling %d negatives with replacement.",
                    available_count,
                    self.num_negative_samples,
                )
                self._warned_insufficient_negatives = True
            return self._sample_by_rejection(positives_in_vocab, self.num_negative_samples, rng, unique=False)
        sample_size = min(available_count, self.num_negative_samples)
        if sample_size < self.num_negative_samples and not self._warned_insufficient_negatives:
            self.logger.warning(
                "Only %d negative items are available; using %d instead of requested %d.",
                available_count,
                sample_size,
                self.num_negative_samples,
            )
            self._warned_insufficient_negatives = True
        return self._sample_by_rejection(positives_in_vocab, sample_size, rng, unique=True)

    def _sample_by_rejection(
        self,
        positives: set[int],
        sample_size: int,
        rng: random.Random,
        unique: bool,
    ) -> list[int]:
        negatives: list[int] = []
        selected: set[int] = set()
        max_attempts = max(100, sample_size * 100)
        attempts = 0
        while len(negatives) < sample_size and attempts < max_attempts:
            item_id = rng.randint(1, self.num_items)
            if item_id in positives:
                attempts += 1
                continue
            if unique and item_id in selected:
                attempts += 1
                continue
            negatives.append(item_id)
            selected.add(item_id)
            attempts += 1
        if len(negatives) == sample_size:
            return negatives

        candidates = [
            item_id
            for item_id in range(1, self.num_items + 1)
            if item_id not in positives and (not unique or item_id not in selected)
        ]
        if not candidates:
            return negatives
        while len(negatives) < sample_size:
            if unique:
                item_id = rng.choice(candidates)
                candidates.remove(item_id)
                negatives.append(item_id)
            else:
                negatives.append(rng.choice(candidates))
        return negatives

    def _build_protocol_stats(
        self,
        num_negative_items: Sequence[int],
        num_skipped_users: int,
        num_insufficient_negatives: int,
        full_ranking: bool,
        actual_eval_users_before_sampling: int,
    ) -> dict[str, float | int | bool]:
        num_evaluated_users = len(num_negative_items)
        avg_num_negatives = float(np.mean(num_negative_items)) if num_negative_items else 0.0
        min_num_negatives = int(min(num_negative_items)) if num_negative_items else 0
        max_num_negatives = int(max(num_negative_items)) if num_negative_items else 0
        insufficient_ratio = (
            float(num_insufficient_negatives / num_evaluated_users)
            if num_evaluated_users
            else 0.0
        )
        return {
            "num_evaluated_users": num_evaluated_users,
            "num_skipped_users": int(num_skipped_users),
            "requested_num_negatives": int(self.num_negative_samples),
            "avg_num_negatives": avg_num_negatives,
            "min_num_negatives": min_num_negatives,
            "max_num_negatives": max_num_negatives,
            "num_users_with_insufficient_negatives": int(num_insufficient_negatives),
            "insufficient_negative_ratio": insufficient_ratio,
            "full_ranking": bool(full_ranking),
            "avg_candidate_size": float(avg_num_negatives + 1.0) if num_evaluated_users else 0.0,
            "max_eval_users": self.max_eval_users,
            "actual_eval_users_before_sampling": int(actual_eval_users_before_sampling),
        }

    def _to_score_list(self, scores: Sequence[float] | np.ndarray | torch.Tensor) -> list[float]:
        if isinstance(scores, torch.Tensor):
            scores = scores.detach().cpu().float().numpy()
        if isinstance(scores, np.ndarray):
            scores = scores.reshape(-1).tolist()
        return [float(score) for score in scores]
