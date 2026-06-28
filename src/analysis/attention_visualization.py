import argparse
import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "fontconfig-cache"))

import matplotlib.pyplot as plt
import torch

from src.models.bert4rec import BERT4Rec
from src.models.sasrec import SASRec
from src.trainers.train import build_model, load_config


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


def parse_history(value: str | None) -> list[int] | None:
    if value is None:
        return None
    return [int(item_id.strip()) for item_id in value.split(",") if item_id.strip()]


def load_history(args: argparse.Namespace) -> tuple[int, list[int]]:
    explicit_history = parse_history(args.history)
    if explicit_history is not None:
        return args.user_id, explicit_history

    split_path = Path(args.metadata_dir) / f"{args.split}.pkl"
    examples = load_pickle(split_path)
    if args.user_id is not None:
        for example in examples:
            if int(example["user_id"]) == args.user_id:
                return args.user_id, [int(item_id) for item_id in example["item_seq"]]
        raise ValueError(f"user_id={args.user_id} not found in {split_path}.")

    example = examples[int(args.index)]
    return int(example["user_id"]), [int(item_id) for item_id in example["item_seq"]]


def load_metadata(metadata_dir: Path) -> dict[int, dict[str, str]]:
    id2item = {int(k): str(v) for k, v in load_json(metadata_dir / "id2item.json").items()}
    item_category = {int(k): str(v) for k, v in load_json(metadata_dir / "item_category.json").items()}
    item_metadata = {int(k): v for k, v in load_json(metadata_dir / "item_metadata.json").items()}

    metadata: dict[int, dict[str, str]] = {}
    for item_id, raw_item_id in id2item.items():
        item_info = item_metadata.get(item_id, {})
        metadata[item_id] = {
            "item_id": raw_item_id,
            "title": str(item_info.get("title") or raw_item_id),
            "category": str(item_info.get("category") or item_category.get(item_id, "")),
        }
    return metadata


def label_item(item_id: int, metadata: dict[int, dict[str, str]]) -> str:
    if item_id <= 0:
        return "[PAD]"
    item_info = metadata.get(item_id, {})
    title = item_info.get("title") or str(item_id)
    category = item_info.get("category")
    if category:
        return f"{title}\n({category})"
    return title


def build_input_sequence(model: SASRec | BERT4Rec, history: list[int], max_seq_len: int) -> list[int]:
    if isinstance(model, BERT4Rec):
        seq = history[-(max_seq_len - 1) :] + [model.mask_token_id]
    else:
        seq = history[-max_seq_len:]
    return [0] * (max_seq_len - len(seq)) + seq


def predict_topk(
    model: SASRec | BERT4Rec,
    item_seq: torch.Tensor,
    history: list[int],
    num_items: int,
    top_k: int,
    device: torch.device,
) -> list[tuple[int, float]]:
    seen_items = set(history)
    candidates = [item_id for item_id in range(1, num_items + 1) if item_id not in seen_items]
    candidate_tensor = torch.tensor([candidates], dtype=torch.long, device=device)
    with torch.no_grad():
        scores = model.score_items(item_seq, candidate_tensor).squeeze(0).detach().cpu().tolist()
    ranked = sorted(zip(candidates, scores, strict=True), key=lambda pair: (-pair[1], pair[0]))
    return [(int(item_id), float(score)) for item_id, score in ranked[:top_k]]


def plot_attention_heatmap(
    attention_matrix,
    labels: list[str],
    model_name: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_width = max(8, min(18, len(labels) * 0.8))
    fig_height = max(6, min(16, len(labels) * 0.7))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(attention_matrix, cmap="viridis", aspect="auto")
    ax.set_title(f"{model_name} attention heatmap")
    ax.set_xlabel("Attended history item")
    ax.set_ylabel("Query position")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    config = load_config(args.config) if args.config else checkpoint["config"]
    metadata_dir = Path(args.metadata_dir)
    metadata = load_metadata(metadata_dir)
    stats = load_json(metadata_dir / "dataset_stats.json")
    num_items = int(stats["num_items"])
    max_seq_len = int(config["data"].get("max_seq_len", args.max_seq_len))
    device = torch.device(args.device)

    model = build_model(config, num_items=num_items, max_seq_len=max_seq_len).to(device)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if missing or unexpected:
        print(f"Warning: checkpoint loaded with missing={len(missing)} unexpected={len(unexpected)} keys.")
    if not isinstance(model, (SASRec, BERT4Rec)):
        raise ValueError("Attention visualization only supports SASRec and BERT4Rec.")
    model.eval()

    user_id, history = load_history(args)
    padded_seq = build_input_sequence(model, history, max_seq_len)
    item_seq = torch.tensor([padded_seq], dtype=torch.long, device=device)

    with torch.no_grad():
        attention = model.get_attention_weights(item_seq)
    if attention is None:
        raise RuntimeError("Model did not return attention weights.")

    attention_matrix = attention.squeeze(0).mean(dim=0).detach().cpu()
    valid_positions = [index for index, item_id in enumerate(padded_seq) if item_id != 0]
    compact_attention = attention_matrix[valid_positions][:, valid_positions].numpy()
    compact_items = [padded_seq[index] for index in valid_positions]
    labels = [
        "[MASK]" if isinstance(model, BERT4Rec) and item_id == model.mask_token_id else label_item(item_id, metadata)
        for item_id in compact_items
    ]

    query_index = len(compact_items) - 1
    history_attention = compact_attention[query_index, :query_index]
    if len(history_attention) > 0:
        max_history_index = int(history_attention.argmax())
        max_attention_item = compact_items[max_history_index]
        max_attention_score = float(history_attention[max_history_index])
    else:
        max_attention_item = None
        max_attention_score = 0.0

    topk = predict_topk(model, item_seq, history, num_items, args.top_k, device)
    output_path = Path(args.output_dir) / f"attention_user_{user_id}.png"
    plot_attention_heatmap(compact_attention, labels, config["model"]["name"], output_path)

    summary = {
        "user_id": user_id,
        "model": config["model"]["name"],
        "attention_type": "causal" if isinstance(model, SASRec) else "bidirectional",
        "figure": str(output_path),
        "top_k": [
            {
                "item_id": item_id,
                "score": score,
                "label": label_item(item_id, metadata),
            }
            for item_id, score in topk
        ],
        "max_attention_history_item": None
        if max_attention_item is None
        else {
            "item_id": max_attention_item,
            "attention": max_attention_score,
            "label": label_item(max_attention_item, metadata),
        },
    }
    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved attention heatmap to {output_path}")
    print(f"Saved attention summary to {summary_path}")
    print("Top-K predictions:")
    for entry in summary["top_k"]:
        print(f"  {entry['item_id']}: {entry['score']:.4f} | {entry['label']}")
    print("Max-attention history item:")
    print(summary["max_attention_history_item"])
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize SASRec/BERT4Rec attention for one user.")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt.")
    parser.add_argument("--config", default=None, help="Optional config path. Defaults to config saved in checkpoint.")
    parser.add_argument("--metadata-dir", default="data/processed", help="Directory with id2item/item metadata files.")
    parser.add_argument("--history", default=None, help="Comma-separated mapped item ids. Overrides split lookup.")
    parser.add_argument("--user-id", type=int, default=None, help="Mapped user id to visualize.")
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"], help="Split used when history is omitted.")
    parser.add_argument("--index", type=int, default=0, help="Example index used when history and user_id are omitted.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-seq-len", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="results/figures")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
