import csv
import json
from pathlib import Path


MODELS = [
    ("Popularity", Path("results/toys_main_popularity/metrics.json")),
    ("ItemCF", Path("results/toys_main_itemcf/metrics.json")),
    ("GRU4Rec", Path("results/toys_main_gru4rec/metrics.json")),
    ("SASRec-e80", Path("results/toys_main_sasrec_e80/metrics.json")),
    ("BERT4Rec-e100", Path("results/toys_main_bert4rec_e100/metrics.json")),
    ("Mamba4Rec", Path("results/toys_main_mamba4rec/metrics.json")),
]

METRIC_COLUMNS = [
    "HR@5",
    "NDCG@5",
    "HR@10",
    "NDCG@10",
    "HR@20",
    "NDCG@20",
    "MRR@10",
    "Coverage@10",
    "AvgPop@10",
    "num_evaluated_users",
    "requested_num_negatives",
    "avg_num_negatives",
    "insufficient_negative_ratio",
    "avg_candidate_size",
    "init_from_checkpoint",
    "eval_every_epochs",
]


def load_test_metrics(path: Path) -> dict[str, object] | None:
    if not path.exists():
        print(f"Warning: missing metrics file, skipping: {path}")
        return None
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    return payload.get("test", payload)


def format_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def to_markdown(rows: list[dict[str, object]], columns: list[str]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = [
        "| " + " | ".join(format_value(row.get(column)) for column in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def main() -> None:
    rows: list[dict[str, object]] = []
    for model_name, metrics_path in MODELS:
        metrics = load_test_metrics(metrics_path)
        if metrics is None:
            continue
        row: dict[str, object] = {"model": model_name}
        for metric_name in METRIC_COLUMNS:
            if metric_name in metrics:
                row[metric_name] = metrics[metric_name]
        rows.append(row)

    output_csv = Path("results/toys_final_summary.csv")
    output_md = Path("results/toys_final_summary.md")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = ["model", *METRIC_COLUMNS]

    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})

    markdown = to_markdown(rows, columns)
    output_md.write_text(markdown + ("\n" if markdown else ""), encoding="utf-8")
    print(f"Saved CSV summary to {output_csv}")
    print(f"Saved Markdown summary to {output_md}")


if __name__ == "__main__":
    main()
