import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import yaml

from src.evaluation.evaluator import Evaluator
from src.models.itemcf import ItemCFRecommender
from src.models.popularity import PopularityRecommender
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


def build_model(config: dict[str, Any]) -> PopularityRecommender | ItemCFRecommender:
    model_config = config["model"]
    model_name = model_config["name"]

    if model_name == "popularity":
        return PopularityRecommender()
    if model_name == "itemcf":
        return ItemCFRecommender(
            similarity=model_config.get("similarity", "cosine"),
            topk_neighbors=int(model_config.get("topk_neighbors", 100)),
            top_n_recent=model_config.get("top_n_recent"),
        )

    raise ValueError(f"Unsupported baseline model: {model_name}")


def run(config: dict[str, Any]) -> dict[str, dict[str, float]]:
    experiment_config = config["experiment"]
    data_config = config["data"]
    evaluation_config = config["evaluation"]
    output_dir = Path(experiment_config["output_dir"])
    logger = get_logger("baseline", str(output_dir / "baseline.log"))

    set_seed(int(experiment_config.get("seed", 42)))
    processed_dir = Path(data_config["processed_dir"])
    train_data = load_pickle(processed_dir / "train.pkl")
    valid_data = load_pickle(processed_dir / "valid.pkl")
    test_data = load_pickle(processed_dir / "test.pkl")
    item_popularity = load_item_popularity(processed_dir, logger)
    item_category = {int(k): str(v) for k, v in load_optional_json(processed_dir / "item_category.json").items()}
    stats = load_json(processed_dir / "dataset_stats.json")

    model = build_model(config)
    train_sequences = [record["item_seq"] for record in train_data]
    logger.info("Fitting %s with %d user sequences", config["model"]["name"], len(train_sequences))
    model.fit(train_sequences)

    evaluator = Evaluator(
        topk=evaluation_config.get("topk", [5, 10, 20]),
        num_items=int(stats["num_items"]),
        item_popularity=item_popularity,
        item_category=item_category,
        num_negative_samples=int(evaluation_config.get("num_negative_samples", 99)),
        allow_sampling_with_replacement=bool(evaluation_config.get("allow_sampling_with_replacement", False)),
        full_ranking=bool(evaluation_config.get("full_ranking", False)),
        popularity_penalty_alpha=float(evaluation_config.get("rerank", {}).get("popularity_penalty_alpha", 0.0)),
        category_diversity=bool(evaluation_config.get("rerank", {}).get("category_diversity", False)),
        category_diversity_weight=float(evaluation_config.get("rerank", {}).get("category_diversity_weight", 0.05)),
        max_eval_users=evaluation_config.get("max_eval_users"),
        log_interval=evaluation_config.get("log_interval"),
        batch_size=int(evaluation_config.get("batch_size", 1)),
        seed=int(experiment_config.get("seed", 42)),
        logger=logger,
    )
    metrics = evaluator.evaluate_valid_test(valid_data, test_data, model.score)
    save_json(metrics, output_dir / "metrics.json")
    logger.info("Validation metrics: %s", metrics["valid"])
    logger.info("Test metrics: %s", metrics["test"])
    logger.info("Saved metrics to %s", output_dir / "metrics.json")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run traditional recommendation baselines.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
