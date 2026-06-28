import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


NEURAL_MODELS = {"gru4rec", "sasrec", "bert4rec"}


def parse_assignment(value: str) -> tuple[str, Any]:
    key, raw_value = value.split("=", 1)
    return key, yaml.safe_load(raw_value)


def set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    current = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def save_yaml(config: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)


def load_metrics(output_dir: Path) -> dict[str, Any]:
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)
    test_metrics = metrics.get("test", metrics)
    row = {key: value for key, value in test_metrics.items() if isinstance(value, (int, float))}
    if "best_epoch" in metrics:
        row["best_epoch"] = metrics["best_epoch"]
    return row


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    fieldnames = list(row.keys())

    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
            existing_header = reader.fieldnames or []
        fieldnames = list(existing_header)
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    rows.append(row)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one experiment and append test metrics to a CSV.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--tag", action="append", default=[])
    args = parser.parse_args()

    config = load_yaml(Path(args.base_config))
    set_nested(config, "experiment.name", args.name)
    set_nested(config, "experiment.output_dir", args.output_dir)

    for assignment in args.set:
        key, value = parse_assignment(assignment)
        set_nested(config, key, value)

    generated_config = Path("results/generated_configs") / f"{args.name}.yaml"
    save_yaml(config, generated_config)

    module = "src.trainers.train" if args.model in NEURAL_MODELS else "src.trainers.run_baseline"
    subprocess.run([sys.executable, "-m", module, "--config", str(generated_config)], check=True)

    row: dict[str, Any] = {
        "experiment": args.name,
        "model": args.model,
    }
    for tag in args.tag:
        key, value = parse_assignment(tag)
        row[key] = value
    row.update(load_metrics(Path(args.output_dir)))
    row["output_dir"] = args.output_dir
    append_csv(Path(args.csv), row)


if __name__ == "__main__":
    main()
