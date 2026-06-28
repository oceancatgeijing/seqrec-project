import argparse
import csv
import sys
from pathlib import Path


DEFAULT_COLUMNS = [
    "experiment",
    "model",
    "HR@10",
    "NDCG@10",
    "MRR@10",
    "Coverage@10",
    "AvgPop@10",
    "best_epoch",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def markdown_table(rows: list[dict[str, str]], columns: list[str]) -> str:
    if not rows:
        return ""

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join([header, separator, *body])


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment CSV files into Markdown tables.")
    parser.add_argument("csv_files", nargs="+", help="CSV result files to aggregate.")
    parser.add_argument("--output", default="results/summary.md", help="Markdown output path.")
    parser.add_argument("--columns", nargs="*", default=DEFAULT_COLUMNS, help="Columns to include.")
    args = parser.parse_args()

    sections = []
    for csv_file in args.csv_files:
        path = Path(csv_file)
        if not path.exists():
            print(f"Warning: skipping missing CSV file: {path}", file=sys.stderr)
            continue
        rows = read_csv(path)
        table = markdown_table(rows, args.columns)
        if table:
            sections.append(f"## {path.stem}\n\n{table}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"Saved Markdown summary to {output_path}")


if __name__ == "__main__":
    main()
