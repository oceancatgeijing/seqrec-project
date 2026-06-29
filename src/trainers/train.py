import argparse
import json
import pickle
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.evaluation.evaluator import Evaluator
from src.losses.bce import BCELossWithLogits
from src.losses.bpr import BPRLoss
from src.losses.ce import CrossEntropyLoss
from src.models.bert4rec import BERT4Rec
from src.models.gru4rec import GRU4Rec
from src.models.mamba4rec import Mamba4Rec
from src.models.sasrec import SASRec
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_optional_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return load_json(path)


def load_item_popularity(processed_dir: Path, logger: Any) -> dict[int, int]:
    train_path = processed_dir / "item_popularity_train.json"
    legacy_path = processed_dir / "item_popularity.json"
    if train_path.exists():
        path = train_path
    elif legacy_path.exists():
        path = legacy_path
        logger.warning(
            "item_popularity_train.json not found; falling back to item_popularity.json. "
            "Re-run preprocessing to avoid validation/test popularity leakage."
        )
    else:
        logger.warning("No item popularity file found; AvgPop and popularity penalty will use zeros.")
        return {}
    return {int(k): int(v) for k, v in load_json(path).items()}


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def resolve_device(device_name: str = "auto") -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


class NextItemTrainingDataset(Dataset):
    """Sliding-window next-item training samples built from user sequences."""

    def __init__(self, train_data: list[dict[str, Any]], max_seq_len: int):
        self.max_seq_len = int(max_seq_len)
        self.examples: list[tuple[list[int], int, set[int], int]] = []

        for record in train_data:
            seq = [int(item_id) for item_id in record["item_seq"]]
            user_id = int(record.get("user_id", len(self.examples)))
            for index in range(1, len(seq)):
                prefix = seq[:index]
                target = seq[index]
                self.examples.append((prefix, target, set(seq), user_id))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        prefix, target, positives, user_id = self.examples[index]
        prefix = prefix[-self.max_seq_len :]
        padded = [0] * (self.max_seq_len - len(prefix)) + prefix
        return {
            "item_seq": torch.tensor(padded, dtype=torch.long),
            "target_item": torch.tensor(target, dtype=torch.long),
            "positive_items": positives,
            "user_id": user_id,
        }


class SequenceTrainingDataset(Dataset):
    """Sequence-to-sequence samples for causal next-item prediction."""

    def __init__(self, train_data: list[dict[str, Any]], max_seq_len: int):
        self.max_seq_len = int(max_seq_len)
        self.examples: list[tuple[list[int], list[int], set[int], int]] = []

        for record in train_data:
            seq = [int(item_id) for item_id in record["item_seq"]]
            if len(seq) < 2:
                continue
            user_id = int(record.get("user_id", len(self.examples)))
            input_seq = seq[:-1][-self.max_seq_len :]
            target_seq = seq[1:][-self.max_seq_len :]
            self.examples.append((input_seq, target_seq, set(seq), user_id))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        input_seq, target_seq, positives, user_id = self.examples[index]
        padding_len = self.max_seq_len - len(input_seq)
        return {
            "item_seq": torch.tensor([0] * padding_len + input_seq, dtype=torch.long),
            "target_seq": torch.tensor([0] * padding_len + target_seq, dtype=torch.long),
            "positive_items": positives,
            "user_id": user_id,
        }


class MaskedItemTrainingDataset(Dataset):
    """Full user sequences for BERT4Rec masked item prediction."""

    def __init__(self, train_data: list[dict[str, Any]], max_seq_len: int):
        self.max_seq_len = int(max_seq_len)
        self.examples: list[list[int]] = []

        for record in train_data:
            seq = [int(item_id) for item_id in record["item_seq"]][-self.max_seq_len :]
            if seq:
                self.examples.append(seq)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seq = self.examples[index]
        padding_len = self.max_seq_len - len(seq)
        return {
            "item_seq": torch.tensor([0] * padding_len + seq, dtype=torch.long),
            "positive_items": set(seq),
            "user_id": index,
        }


def collate_train_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    collated = {
        "item_seq": torch.stack([record["item_seq"] for record in batch]),
        "positive_items": [record["positive_items"] for record in batch],
        "user_id": [record["user_id"] for record in batch],
    }
    if "target_item" in batch[0]:
        collated["target_item"] = torch.stack([record["target_item"] for record in batch])
    if "target_seq" in batch[0]:
        collated["target_seq"] = torch.stack([record["target_seq"] for record in batch])
    return collated


def sample_fast_negatives(
    all_items: list[int],
    blocked: set[int],
    num_negatives: int,
    rng: random.Random,
) -> list[int]:
    negatives: list[int] = []
    max_attempts = max(20, num_negatives * 20)
    attempts = 0
    while len(negatives) < num_negatives and attempts < max_attempts:
        item_id = rng.choice(all_items)
        if item_id not in blocked:
            negatives.append(item_id)
        attempts += 1
    if len(negatives) == num_negatives:
        return negatives

    available = [item_id for item_id in all_items if item_id not in blocked]
    if not available:
        raise ValueError("No negative items available for sampling.")
    while len(negatives) < num_negatives:
        negatives.append(rng.choice(available))
    return negatives


def sample_strict_random_negatives(
    all_items: list[int],
    blocked: set[int],
    num_negatives: int,
    rng: random.Random,
) -> list[int]:
    """Uniformly sample negatives without replacement while excluding blocked items."""
    negatives: list[int] = []
    selected: set[int] = set()
    max_attempts = max(100, num_negatives * 100)
    attempts = 0
    while len(negatives) < num_negatives and attempts < max_attempts:
        item_id = rng.choice(all_items)
        if item_id not in blocked and item_id not in selected:
            negatives.append(item_id)
            selected.add(item_id)
        attempts += 1
    if len(negatives) == num_negatives:
        return negatives

    available = [item_id for item_id in all_items if item_id not in blocked and item_id not in selected]
    if not available:
        raise ValueError("No negative items available for sampling.")
    remaining = num_negatives - len(negatives)
    if len(available) >= remaining:
        negatives.extend(rng.sample(available, remaining))
    else:
        negatives.extend(rng.choice(available) for _ in range(remaining))
    return negatives


def sample_negative_items(
    positive_sets: list[set[int]],
    target_items: torch.Tensor,
    all_items: list[int],
    num_negatives: int,
    strategy: str,
    item_popularity: dict[int, int],
    rng: random.Random,
    fast_negative_sampling: bool = False,
) -> torch.Tensor:
    negatives: list[list[int]] = []

    for positives, target_item in zip(positive_sets, target_items.tolist(), strict=True):
        blocked = set(positives)
        blocked.add(int(target_item))
        if fast_negative_sampling:
            negatives.append(sample_fast_negatives(all_items, blocked, num_negatives, rng))
            continue
        if strategy == "random":
            negatives.append(sample_strict_random_negatives(all_items, blocked, num_negatives, rng))
            continue

        available = [item_id for item_id in all_items if item_id not in blocked]
        if not available:
            raise ValueError("No negative items available for sampling.")

        sampled = sample_from_available(available, num_negatives, strategy, item_popularity, rng)
        negatives.append(sampled)

    return torch.tensor(negatives, dtype=torch.long)


def sample_negative_sequence_items(
    positive_sets: list[set[int]],
    target_seq: torch.Tensor,
    all_items: list[int],
    num_negatives: int,
    strategy: str,
    item_popularity: dict[int, int],
    rng: random.Random,
    fast_negative_sampling: bool = False,
) -> torch.Tensor:
    batch_negatives: list[list[list[int]]] = []
    for positives, targets in zip(positive_sets, target_seq.tolist(), strict=True):
        blocked = set(positives)
        sequence_negatives: list[list[int]] = []
        for target_item in targets:
            if target_item == 0:
                sequence_negatives.append([1] * num_negatives)
                continue
            current_blocked = blocked | {int(target_item)}
            if fast_negative_sampling:
                sequence_negatives.append(sample_fast_negatives(all_items, current_blocked, num_negatives, rng))
                continue
            if strategy == "random":
                sequence_negatives.append(
                    sample_strict_random_negatives(all_items, current_blocked, num_negatives, rng)
                )
                continue

            available = [item_id for item_id in all_items if item_id not in current_blocked]
            if not available:
                raise ValueError("No negative items available for sequence sampling.")
            sampled = sample_from_available(available, num_negatives, strategy, item_popularity, rng)
            sequence_negatives.append(sampled)
        batch_negatives.append(sequence_negatives)
    return torch.tensor(batch_negatives, dtype=torch.long)


def sample_from_available(
    available: list[int],
    num_negatives: int,
    strategy: str,
    item_popularity: dict[int, int],
    rng: random.Random,
) -> list[int]:
    if strategy not in {"random", "popular", "mixed"}:
        raise ValueError("negative_sampling_strategy must be one of: random, popular, mixed.")

    if strategy == "random":
        if len(available) >= num_negatives:
            return rng.sample(available, num_negatives)
        return [rng.choice(available) for _ in range(num_negatives)]

    if strategy == "mixed":
        random_count = num_negatives // 2
        popular_count = num_negatives - random_count
        random_part = sample_from_available(available, random_count, "random", item_popularity, rng)
        popular_part = sample_from_available(available, popular_count, "popular", item_popularity, rng)
        return random_part + popular_part

    weights = [max(item_popularity.get(item_id, 0), 1) for item_id in available]
    return rng.choices(available, weights=weights, k=num_negatives)


def build_model(config: dict[str, Any], num_items: int, max_seq_len: int) -> GRU4Rec | SASRec | BERT4Rec | Mamba4Rec:
    model_config = config["model"]
    model_name = model_config["name"]
    if model_name == "gru4rec":
        return GRU4Rec(
            num_items=num_items,
            embedding_dim=int(model_config.get("embedding_dim", 64)),
            hidden_size=int(model_config.get("hidden_size", 128)),
            num_layers=int(model_config.get("num_layers", 1)),
            dropout=float(model_config.get("dropout", 0.0)),
            scoring=model_config.get("scoring", "dot"),
        )
    if model_name == "sasrec":
        return SASRec(
            num_items=num_items,
            hidden_size=int(model_config.get("hidden_size", model_config.get("embedding_dim", 64))),
            num_heads=int(model_config.get("num_heads", 2)),
            num_layers=int(model_config.get("num_layers", 2)),
            dropout=float(model_config.get("dropout", 0.0)),
            max_seq_len=max_seq_len,
            scoring=model_config.get("scoring", "dot"),
            position_embedding_type=model_config.get("position_embedding", "learnable"),
        )
    if model_name == "bert4rec":
        return BERT4Rec(
            num_items=num_items,
            hidden_size=int(model_config.get("hidden_size", model_config.get("embedding_dim", 64))),
            num_heads=int(model_config.get("num_heads", 2)),
            num_layers=int(model_config.get("num_layers", 2)),
            dropout=float(model_config.get("dropout", 0.0)),
            max_seq_len=max_seq_len,
            position_embedding_type=model_config.get("position_embedding", "learnable"),
        )
    if model_name == "mamba4rec":
        return Mamba4Rec(
            num_items=num_items,
            hidden_size=int(model_config.get("hidden_size", model_config.get("embedding_dim", 64))),
            num_layers=int(model_config.get("num_layers", 1)),
            dropout=float(model_config.get("dropout", model_config.get("dropout_prob", 0.2))),
            d_state=int(model_config.get("d_state", 32)),
            d_conv=int(model_config.get("d_conv", 4)),
            expand=int(model_config.get("expand", 2)),
            max_seq_len=max_seq_len,
            scoring=model_config.get("scoring", "dot"),
        )

    raise ValueError(f"src.trainers.train currently supports gru4rec, sasrec, bert4rec, and mamba4rec, got: {model_name}")


class NeuralTrainer:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.experiment_config = config["experiment"]
        self.data_config = config["data"]
        self.training_config = config["training"]
        self.evaluation_config = config["evaluation"]
        self.output_dir = Path(self.experiment_config["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger("train", str(self.output_dir / "train.log"))
        self.seed = int(self.experiment_config.get("seed", 42))
        set_seed(self.seed)
        self.device = resolve_device(self.training_config.get("device", "auto"))

    def _log_runtime_info(self, num_items: int, max_seq_len: int, loss_type: str) -> None:
        model_config = self.config["model"]
        num_workers = int(self.training_config.get("num_workers", 0))
        persistent_workers = bool(self.training_config.get("persistent_workers", False)) and num_workers > 0
        cuda_available = torch.cuda.is_available()
        self.logger.info("torch.cuda.is_available(): %s", cuda_available)
        if cuda_available:
            device_index = torch.cuda.current_device() if self.device.type == "cuda" else 0
            gpu_properties = torch.cuda.get_device_properties(device_index)
            total_memory_gb = gpu_properties.total_memory / (1024**3)
            self.logger.info("GPU name: %s", gpu_properties.name)
            self.logger.info("GPU total memory: %.2f GB", total_memory_gb)
        else:
            self.logger.info("GPU name: no cuda")
            self.logger.info("GPU total memory: 0.00 GB")

        self.logger.info("Current device: %s", self.device)
        self.logger.info("batch_size: %s", self.training_config.get("batch_size"))
        self.logger.info("max_seq_len: %s", max_seq_len)
        self.logger.info("hidden_size: %s", model_config.get("hidden_size"))
        self.logger.info("embedding_dim: %s", model_config.get("embedding_dim"))
        self.logger.info("num_items: %s", num_items)
        self.logger.info("loss_type: %s", loss_type)
        self.logger.info("negative_sampling_mode: %s", self._negative_sampling_mode())
        self.logger.info("DataLoader num_workers: %d", num_workers)
        self.logger.info("DataLoader pin_memory: %s", bool(self.training_config.get("pin_memory", False)))
        self.logger.info("DataLoader persistent_workers: %s", persistent_workers)

    def _negative_sampling_mode(self) -> str:
        if bool(self.training_config.get("fast_negative_sampling", False)):
            return "fast_rejection"
        strategy = self.training_config.get("negative_sampling_strategy", "random")
        if strategy == "random":
            return "strict_rejection"
        return "strict_available_pool"

    def _select_train_data(self, train_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        max_train_users = self.training_config.get("max_train_users")
        if max_train_users is None:
            return train_data

        max_train_users = int(max_train_users)
        if max_train_users <= 0 or len(train_data) <= max_train_users:
            return train_data

        rng = random.Random(self.seed)
        selected_indices = sorted(rng.sample(range(len(train_data)), max_train_users))
        return [train_data[index] for index in selected_indices]

    def _limit_train_examples(self, train_dataset: Dataset) -> None:
        max_train_examples = self.training_config.get("max_train_examples")
        if max_train_examples is None:
            return

        max_train_examples = int(max_train_examples)
        examples = getattr(train_dataset, "examples", None)
        if max_train_examples <= 0 or examples is None or len(examples) <= max_train_examples:
            return

        setattr(train_dataset, "examples", examples[:max_train_examples])

    def run(self) -> dict[str, dict[str, float]]:
        processed_dir = Path(self.data_config["processed_dir"])
        train_data = load_pickle(processed_dir / "train.pkl")
        valid_data = load_pickle(processed_dir / "valid.pkl")
        test_data = load_pickle(processed_dir / "test.pkl")
        stats = load_json(processed_dir / "dataset_stats.json")
        item_popularity = load_item_popularity(processed_dir, self.logger)
        item_category = {int(k): str(v) for k, v in load_optional_json(processed_dir / "item_category.json").items()}
        num_items = int(stats["num_items"])
        max_seq_len = int(self.data_config.get("max_seq_len", 50))
        original_num_train_users = len(train_data)
        train_data = self._select_train_data(train_data)
        used_num_train_users = len(train_data)

        model_name = self.config["model"]["name"]
        if model_name == "bert4rec":
            train_dataset = MaskedItemTrainingDataset(train_data, max_seq_len=max_seq_len)
        elif model_name in {"sasrec", "mamba4rec"}:
            train_dataset = SequenceTrainingDataset(train_data, max_seq_len=max_seq_len)
        else:
            train_dataset = NextItemTrainingDataset(train_data, max_seq_len=max_seq_len)
        original_num_train_examples = len(train_dataset)
        self._limit_train_examples(train_dataset)
        used_num_train_examples = len(train_dataset)
        if len(train_dataset) == 0:
            raise ValueError("No training examples were created. Check preprocessed train.pkl sequences.")
        init_from_checkpoint = self.training_config.get("init_from_checkpoint")
        train_sampling_stats = {
            "original_num_train_users": original_num_train_users,
            "used_num_train_users": used_num_train_users,
            "original_num_train_examples": original_num_train_examples,
            "used_num_train_examples": used_num_train_examples,
            "max_train_users": self.training_config.get("max_train_users"),
            "max_train_examples": self.training_config.get("max_train_examples"),
            "fast_negative_sampling": bool(self.training_config.get("fast_negative_sampling", False)),
            "negative_sampling_mode": self._negative_sampling_mode(),
            "init_from_checkpoint": init_from_checkpoint,
            "eval_every_epochs": self.evaluation_config.get("eval_every_epochs", 1),
        }

        num_workers = int(self.training_config.get("num_workers", 0))
        pin_memory = bool(self.training_config.get("pin_memory", False))
        persistent_workers = bool(self.training_config.get("persistent_workers", False)) and num_workers > 0

        train_loader = DataLoader(
            train_dataset,
            batch_size=int(self.training_config.get("batch_size", 256)),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            collate_fn=collate_train_batch,
        )

        model = build_model(self.config, num_items, max_seq_len=max_seq_len).to(self.device)
        if init_from_checkpoint:
            checkpoint_path = Path(init_from_checkpoint)
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"init_from_checkpoint does not exist: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state_dict)
            self.logger.info("Initialized model weights from checkpoint: %s", checkpoint_path)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(self.training_config.get("learning_rate", 1e-3)),
            weight_decay=float(self.training_config.get("weight_decay", 0.0)),
        )
        loss_type = self.training_config.get("loss_type", self.training_config.get("loss", "bce")).lower()
        bce_loss = BCELossWithLogits()
        bpr_loss = BPRLoss()
        ce_loss = CrossEntropyLoss(ignore_index=0)
        rng = random.Random(self.seed)
        all_items = list(range(1, num_items + 1))

        evaluator = Evaluator(
            topk=self.evaluation_config.get("topk", [5, 10, 20]),
            num_items=num_items,
            item_popularity=item_popularity,
            item_category=item_category,
            num_negative_samples=int(self.evaluation_config.get("num_negative_samples", 99)),
            allow_sampling_with_replacement=bool(self.evaluation_config.get("allow_sampling_with_replacement", False)),
            full_ranking=bool(self.evaluation_config.get("full_ranking", False)),
            popularity_penalty_alpha=float(self.evaluation_config.get("rerank", {}).get("popularity_penalty_alpha", 0.0)),
            category_diversity=bool(self.evaluation_config.get("rerank", {}).get("category_diversity", False)),
            category_diversity_weight=float(self.evaluation_config.get("rerank", {}).get("category_diversity_weight", 0.05)),
            max_eval_users=self.evaluation_config.get("max_eval_users"),
            log_interval=self.evaluation_config.get("log_interval"),
            batch_size=int(self.evaluation_config.get("batch_size", 1)),
            seed=self.seed,
            logger=self.logger,
        )
        def score_fn(item_seq: list[int], candidate_items: list[int]) -> list[float]:
            return model.score(item_seq, candidate_items, max_seq_len=max_seq_len, device=self.device)

        best_metric_name = self.training_config.get("early_stop_metric", "NDCG@10")
        patience = int(self.training_config.get("patience", self.training_config.get("early_stopping_patience", 10)))
        best_metric = float("-inf")
        best_epoch = 0
        bad_epochs = 0
        checkpoint_dir = Path(self.training_config.get("checkpoint_dir", self.output_dir))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_checkpoint_path = checkpoint_dir / "best_model.pt"

        self.logger.info("Starting experiment: %s", self.experiment_config["name"])
        self.logger.info("Model: %s", self.config["model"]["name"])
        self.logger.info("Device: %s", self.device)
        self._log_runtime_info(num_items=num_items, max_seq_len=max_seq_len, loss_type=loss_type)
        self.logger.info("Training sampling: %s", train_sampling_stats)
        self.logger.info("Training examples: %d", len(train_dataset))

        total_epochs = int(self.training_config.get("epochs", 50))
        eval_every_epochs = int(self.evaluation_config.get("eval_every_epochs", 1))
        if eval_every_epochs <= 0:
            raise ValueError("evaluation.eval_every_epochs must be a positive integer.")
        self.logger.info("Validation frequency: every %d epoch(s)", eval_every_epochs)

        for epoch in range(1, total_epochs + 1):
            epoch_start_time = time.perf_counter()
            train_loss = self._train_one_epoch(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                loss_type=loss_type,
                bce_loss=bce_loss,
                bpr_loss=bpr_loss,
                ce_loss=ce_loss,
                all_items=all_items,
                item_popularity=item_popularity,
                rng=rng,
            )
            train_elapsed = time.perf_counter() - epoch_start_time
            self.logger.info("Epoch %d training finished in %.2fs", epoch, train_elapsed)
            should_validate = epoch % eval_every_epochs == 0 or epoch == total_epochs
            if not should_validate:
                self.logger.info(
                    "Epoch %d | train_loss=%.6f | validation skipped (eval_every_epochs=%d)",
                    epoch,
                    train_loss,
                    eval_every_epochs,
                )
                continue

            valid_start_time = time.perf_counter()
            valid_metrics = evaluator.evaluate(valid_data, score_fn, split_name="valid")
            valid_elapsed = time.perf_counter() - valid_start_time
            valid_users = int(valid_metrics.get("num_evaluated_users", 0))
            valid_speed = valid_users / valid_elapsed if valid_elapsed > 0 else 0.0
            self.logger.info(
                "Epoch %d validation finished in %.2fs, users/s=%.2f",
                epoch,
                valid_elapsed,
                valid_speed,
            )
            current_metric = valid_metrics.get(best_metric_name)
            if current_metric is None:
                raise ValueError(f"Early stopping metric {best_metric_name} not found in validation metrics.")

            self.logger.info(
                "Epoch %d | train_loss=%.6f | %s=%.6f | valid=%s",
                epoch,
                train_loss,
                best_metric_name,
                current_metric,
                valid_metrics,
            )

            if current_metric > best_metric:
                best_metric = current_metric
                best_epoch = epoch
                bad_epochs = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": self.config,
                        "best_metric": best_metric,
                    },
                    best_checkpoint_path,
                )
                self.logger.info("Saved best checkpoint to %s", best_checkpoint_path)
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    self.logger.info("Early stopping at epoch %d. Best epoch: %d", epoch, best_epoch)
                    break

        checkpoint = torch.load(best_checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        final_valid_start_time = time.perf_counter()
        valid_metrics = evaluator.evaluate(valid_data, score_fn, split_name="valid")
        final_valid_elapsed = time.perf_counter() - final_valid_start_time
        self.logger.info("Final validation finished in %.2fs", final_valid_elapsed)
        test_start_time = time.perf_counter()
        test_metrics = evaluator.evaluate(test_data, score_fn, split_name="test")
        test_elapsed = time.perf_counter() - test_start_time
        test_users = int(test_metrics.get("num_evaluated_users", 0))
        test_speed = test_users / test_elapsed if test_elapsed > 0 else 0.0
        self.logger.info("Test evaluation finished in %.2fs, users/s=%.2f", test_elapsed, test_speed)
        valid_metrics.update(train_sampling_stats)
        test_metrics.update(train_sampling_stats)
        metrics = {
            "valid": valid_metrics,
            "test": test_metrics,
            "best_epoch": best_epoch,
            "train_sampling": train_sampling_stats,
        }
        save_json(metrics, self.output_dir / "metrics.json")
        self.logger.info("Best epoch: %d | best %s=%.6f", best_epoch, best_metric_name, best_metric)
        self.logger.info("Test metrics: %s", test_metrics)
        self.logger.info("Saved metrics to %s", self.output_dir / "metrics.json")
        return metrics

    def _train_one_epoch(
        self,
        model: GRU4Rec | SASRec | BERT4Rec | Mamba4Rec,
        train_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_type: str,
        bce_loss: BCELossWithLogits,
        bpr_loss: BPRLoss,
        ce_loss: CrossEntropyLoss,
        all_items: list[int],
        item_popularity: dict[int, int],
        rng: random.Random,
    ) -> float:
        model.train()
        total_loss = 0.0
        total_batches = 0
        num_negatives = int(self.training_config.get("num_negative_samples", 1))

        progress = tqdm(train_loader, desc="train", leave=False)
        for batch in progress:
            item_seq = batch["item_seq"].to(self.device)
            optimizer.zero_grad()
            if isinstance(model, BERT4Rec):
                if loss_type not in {"ce", "cross_entropy"}:
                    raise ValueError("BERT4Rec currently supports Cross Entropy loss only. Set training.loss_type: ce.")
                masked_seq, labels = self._mask_bert4rec_batch(item_seq, model.mask_token_id, rng)
                logits = model(masked_seq)
                loss = ce_loss(logits, labels)
            elif "target_seq" in batch:
                target_seq = batch["target_seq"].to(self.device)
                loss = self._compute_sequence_loss(
                    model=model,
                    item_seq=item_seq,
                    target_seq=target_seq,
                    positive_sets=batch["positive_items"],
                    loss_type=loss_type,
                    bce_loss=bce_loss,
                    bpr_loss=bpr_loss,
                    ce_loss=ce_loss,
                    all_items=all_items,
                    item_popularity=item_popularity,
                    num_negatives=num_negatives,
                    rng=rng,
                )
            else:
                target_item = batch["target_item"].to(self.device)
                negative_items = sample_negative_items(
                    positive_sets=batch["positive_items"],
                    target_items=target_item.cpu(),
                    all_items=all_items,
                    num_negatives=num_negatives,
                    strategy=self.training_config.get("negative_sampling_strategy", "random"),
                    item_popularity=item_popularity,
                    rng=rng,
                    fast_negative_sampling=bool(self.training_config.get("fast_negative_sampling", False)),
                ).to(self.device)

                positive_scores = model.score_items(item_seq, target_item.unsqueeze(1)).squeeze(1)

                if loss_type == "ce":
                    logits = model(item_seq)
                    loss = ce_loss(logits, target_item)
                elif loss_type == "bce":
                    negative_scores = model.score_items(item_seq, negative_items)
                    loss = bce_loss(positive_scores, negative_scores)
                elif loss_type == "bpr":
                    negative_scores = model.score_items(item_seq, negative_items)
                    loss = bpr_loss(positive_scores, negative_scores)
                else:
                    raise ValueError("training.loss_type must be one of: bce, bpr, ce.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(self.training_config.get("grad_clip", 5.0)))
            optimizer.step()

            total_loss += float(loss.item())
            total_batches += 1
            progress.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(total_batches, 1)

    def _compute_sequence_loss(
        self,
        model: GRU4Rec | SASRec | Mamba4Rec,
        item_seq: torch.Tensor,
        target_seq: torch.Tensor,
        positive_sets: list[set[int]],
        loss_type: str,
        bce_loss: BCELossWithLogits,
        bpr_loss: BPRLoss,
        ce_loss: CrossEntropyLoss,
        all_items: list[int],
        item_popularity: dict[int, int],
        num_negatives: int,
        rng: random.Random,
    ) -> torch.Tensor:
        valid_mask = target_seq.ne(0)
        if loss_type in {"ce", "cross_entropy"}:
            logits = model(item_seq)
            return ce_loss(logits, target_seq)

        negative_items = sample_negative_sequence_items(
            positive_sets=positive_sets,
            target_seq=target_seq.cpu(),
            all_items=all_items,
            num_negatives=num_negatives,
            strategy=self.training_config.get("negative_sampling_strategy", "random"),
            item_popularity=item_popularity,
            rng=rng,
            fast_negative_sampling=bool(self.training_config.get("fast_negative_sampling", False)),
        ).to(self.device)
        positive_scores = model.score_sequence_items(item_seq, target_seq.unsqueeze(-1)).squeeze(-1)
        negative_scores = model.score_sequence_items(item_seq, negative_items)

        if loss_type == "bce":
            return bce_loss(positive_scores, negative_scores, mask=valid_mask)
        if loss_type == "bpr":
            return bpr_loss(positive_scores, negative_scores, mask=valid_mask)

        raise ValueError("training.loss_type must be one of: bce, bpr, ce.")

    def _mask_bert4rec_batch(
        self,
        item_seq: torch.Tensor,
        mask_token_id: int,
        rng: random.Random,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask_ratio = float(self.config["model"].get("mask_ratio", self.config["model"].get("mask_prob", 0.2)))
        masked_seq = item_seq.clone()
        labels = torch.zeros_like(item_seq)

        for row_index in range(item_seq.size(0)):
            valid_positions = item_seq[row_index].ne(0).nonzero(as_tuple=False).view(-1).tolist()
            if not valid_positions:
                continue
            num_to_mask = max(1, int(round(len(valid_positions) * mask_ratio)))
            num_to_mask = min(num_to_mask, len(valid_positions))
            selected_positions = rng.sample(valid_positions, num_to_mask)
            for position in selected_positions:
                labels[row_index, position] = item_seq[row_index, position]
                masked_seq[row_index, position] = mask_token_id

        return masked_seq, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train neural sequence recommendation models.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    trainer = NeuralTrainer(config)
    try:
        trainer.run()
    except RuntimeError as exc:
        message = str(exc).lower()
        if "cuda" in message and "out of memory" in message:
            trainer.logger.error("CUDA out of memory during training.")
            trainer.logger.error("Try lowering training.batch_size.")
            trainer.logger.error("For BERT4Rec, first try batch_size 64 or 32.")
            trainer.logger.error("Try lowering data.max_seq_len.")
            trainer.logger.error("If mixed precision is added/enabled later, use it to reduce memory usage.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        raise


if __name__ == "__main__":
    main()
