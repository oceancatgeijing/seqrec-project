import argparse
import gzip
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.utils.logger import get_logger


REQUIRED_COLUMNS = {"user_id", "item_id", "timestamp"}
OPTIONAL_COLUMNS = ["rating", "category", "brand", "title"]
COLUMN_ALIASES = {
    "reviewerID": "user_id",
    "asin": "item_id",
    "unixReviewTime": "timestamp",
    "overall": "rating",
}


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def save_json(data: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def save_pickle(data: Any, path: Path) -> None:
    with path.open("wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)


def read_interactions(path: Path) -> pd.DataFrame:
    """Read CSV or JSON Lines interactions and normalize field names."""
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")

    suffix = path.suffix.lower()
    suffixes = [item.lower() for item in path.suffixes]
    is_gzip = suffixes[-1:] == [".gz"]
    data_suffix = suffixes[-2] if is_gzip and len(suffixes) >= 2 else suffix
    opener = gzip.open if is_gzip else open

    if data_suffix == ".csv":
        data = pd.read_csv(path, compression="gzip" if is_gzip else None)
    elif data_suffix in {".jsonl", ".json"}:
        records = []
        with opener(path, "rt", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    records.append(json.loads(line))
        data = pd.DataFrame(records)
    else:
        raise ValueError(f"Unsupported raw data format: {path.name}. Use .csv, .jsonl, .json, or gzip variants.")

    data = data.rename(columns={old: new for old, new in COLUMN_ALIASES.items() if old in data.columns})
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    columns = ["user_id", "item_id", "timestamp"] + [col for col in OPTIONAL_COLUMNS if col in data.columns]
    data = data[columns].copy()
    data = data.dropna(subset=["user_id", "item_id", "timestamp"])
    data["timestamp"] = pd.to_numeric(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"])
    data["timestamp"] = data["timestamp"].astype("int64")
    data["user_id"] = data["user_id"].astype(str)
    data["item_id"] = data["item_id"].astype(str)
    return data


def apply_k_core(data: pd.DataFrame, min_user_interactions: int, min_item_interactions: int) -> pd.DataFrame:
    """Iteratively filter users and items until both satisfy k-core constraints."""
    filtered = data.copy()

    while True:
        before = len(filtered)

        user_counts = filtered["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_user_interactions].index
        filtered = filtered[filtered["user_id"].isin(valid_users)]

        item_counts = filtered["item_id"].value_counts()
        valid_items = item_counts[item_counts >= min_item_interactions].index
        filtered = filtered[filtered["item_id"].isin(valid_items)]

        if len(filtered) == before:
            break

    return filtered.reset_index(drop=True)


def build_id_mappings(data: pd.DataFrame) -> tuple[dict[str, int], dict[str, int], dict[int, str]]:
    users = sorted(data["user_id"].unique())
    items = sorted(data["item_id"].unique())

    user2id = {user_id: index for index, user_id in enumerate(users)}
    item2id = {item_id: index + 1 for index, item_id in enumerate(items)}
    id2item = {mapped_id: item_id for item_id, mapped_id in item2id.items()}
    return user2id, item2id, id2item


def build_user_sequences(data: pd.DataFrame) -> dict[int, list[int]]:
    sequences: dict[int, list[int]] = {}
    sorted_data = data.sort_values(["user_id", "timestamp", "item_id"])

    for user_id, group in sorted_data.groupby("user_id", sort=True):
        sequences[int(user_id)] = group["item_id"].astype(int).tolist()

    return sequences


def leave_one_out_split(
    user_sequences: dict[int, list[int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_data: list[dict[str, Any]] = []
    valid_data: list[dict[str, Any]] = []
    test_data: list[dict[str, Any]] = []

    for user_id, item_seq in user_sequences.items():
        if len(item_seq) < 3:
            continue

        train_seq = item_seq[:-2]
        valid_target = item_seq[-2]
        test_target = item_seq[-1]

        train_data.append({"user_id": user_id, "item_seq": train_seq})
        valid_data.append({"user_id": user_id, "item_seq": train_seq, "target_item": valid_target})
        test_data.append({"user_id": user_id, "item_seq": item_seq[:-1], "target_item": test_target})

    return train_data, valid_data, test_data


def compute_train_item_popularity(train_data: list[dict[str, Any]]) -> Counter[int]:
    """Count item frequency from train sequences only to avoid validation/test leakage."""
    item_popularity: Counter[int] = Counter()
    for record in train_data:
        item_popularity.update(int(item_id) for item_id in record["item_seq"])
    return item_popularity


def compute_stats(user_sequences: dict[int, list[int]], num_items: int) -> dict[str, float | int]:
    sequence_lengths = [len(seq) for seq in user_sequences.values()]
    num_users = len(user_sequences)
    num_interactions = sum(sequence_lengths)
    possible_interactions = num_users * num_items
    sparsity = 1.0 - (num_interactions / possible_interactions) if possible_interactions else 0.0

    return {
        "num_users": num_users,
        "num_items": num_items,
        "num_interactions": num_interactions,
        "avg_sequence_length": float(sum(sequence_lengths) / num_users) if num_users else 0.0,
        "max_sequence_length": max(sequence_lengths) if sequence_lengths else 0,
        "min_sequence_length": min(sequence_lengths) if sequence_lengths else 0,
        "sparsity": float(sparsity),
    }


def preprocess(config: dict[str, Any]) -> None:
    logger = get_logger("preprocess")
    data_config = config["data"]
    raw_path = Path(data_config["raw_path"])
    processed_dir = Path(data_config["processed_dir"])
    min_user_interactions = int(data_config.get("min_user_interactions", 5))
    min_item_interactions = int(data_config.get("min_item_interactions", 5))
    processed_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Reading raw interactions from %s", raw_path)
    interactions = read_interactions(raw_path)
    logger.info("Loaded %d interactions before filtering", len(interactions))

    interactions = apply_k_core(interactions, min_user_interactions, min_item_interactions)
    if interactions.empty:
        raise ValueError("No interactions remain after k-core filtering. Try lower min_user/item_interactions.")
    logger.info("Kept %d interactions after k-core filtering", len(interactions))

    user2id, item2id, id2item = build_id_mappings(interactions)
    item_category: dict[str, str] = {}
    item_metadata: dict[int, dict[str, str]] = {}
    if "category" in interactions.columns:
        category_data = interactions.dropna(subset=["category"]).drop_duplicates("item_id")
        item_category = {
            item2id[str(row["item_id"])]: str(row["category"])
            for _, row in category_data.iterrows()
            if str(row["item_id"]) in item2id
        }
    metadata_columns = [column for column in ["title", "category", "brand"] if column in interactions.columns]
    if metadata_columns:
        metadata_data = interactions.drop_duplicates("item_id")
        for _, row in metadata_data.iterrows():
            raw_item_id = str(row["item_id"])
            if raw_item_id not in item2id:
                continue
            item_metadata[item2id[raw_item_id]] = {
                column: str(row[column])
                for column in metadata_columns
                if pd.notna(row[column])
            }
    interactions["user_id"] = interactions["user_id"].map(user2id).astype(int)
    interactions["item_id"] = interactions["item_id"].map(item2id).astype(int)
    interactions = interactions.sort_values(["user_id", "timestamp", "item_id"]).reset_index(drop=True)

    user_sequences = build_user_sequences(interactions)
    train_data, valid_data, test_data = leave_one_out_split(user_sequences)
    item_popularity_train = compute_train_item_popularity(train_data)
    item_popularity_all = Counter(interactions["item_id"].astype(int).tolist())
    stats = compute_stats(user_sequences, num_items=len(item2id))

    save_pickle(train_data, processed_dir / "train.pkl")
    save_pickle(valid_data, processed_dir / "valid.pkl")
    save_pickle(test_data, processed_dir / "test.pkl")
    save_json(user2id, processed_dir / "user2id.json")
    save_json(item2id, processed_dir / "item2id.json")
    save_json({str(key): value for key, value in id2item.items()}, processed_dir / "id2item.json")
    save_json({str(item_id): count for item_id, count in item_popularity_train.items()}, processed_dir / "item_popularity_train.json")
    save_json({str(item_id): count for item_id, count in item_popularity_all.items()}, processed_dir / "item_popularity_all.json")
    save_json({str(item_id): count for item_id, count in item_popularity_train.items()}, processed_dir / "item_popularity.json")
    if item_category:
        save_json({str(item_id): category for item_id, category in item_category.items()}, processed_dir / "item_category.json")
    if item_metadata:
        save_json({str(item_id): metadata for item_id, metadata in item_metadata.items()}, processed_dir / "item_metadata.json")
    save_json(stats, processed_dir / "dataset_stats.json")

    logger.info("Saved train/valid/test splits to %s", processed_dir)
    logger.info("Dataset stats: %s", stats)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess Amazon Reviews data.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    preprocess(config)


if __name__ == "__main__":
    main()
