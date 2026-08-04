#!/usr/bin/env python3
"""Turn Amazon candidate rows into pairwise product-preference prompts."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd


def compact_text(row: pd.Series) -> str:
    title = "" if pd.isna(row.get("title")) else str(row.get("title")).strip()
    categories = "" if pd.isna(row.get("categories")) else str(row.get("categories")).strip()
    return (title[:240] + (f" [Category: {categories[:160]}]" if categories else "")) or "Unknown product"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    candidates = pd.read_csv(args.candidate_csv)
    raw = pd.read_csv(args.data_dir / "raw-data.csv").sort_values("item")
    item_text = [compact_text(row) for _, row in raw.iterrows()]
    with (args.data_dir / "train_user_preference_list.pkl").open("rb") as handle:
        preferences = pickle.load(handle)
    instruction = (
        "Given a user's training-visible liked products and a target product, "
        "predict whether the user will like the target product. "
        "Answer with exactly 1 for likely like or 0 otherwise."
    )
    rows = []
    for record in candidates.to_dict("records"):
        user, item = int(record["user"]), int(record["item"])
        rows.append(
            {
                "instruction": instruction,
                "input": f"User history: {preferences[user]}\nTarget product: {item_text[item]}",
                "output": "",
                "user_id": user,
                "item_id": item,
                "entity_type": str(record.get("entity_type", "")),
            }
        )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(args.output_json.resolve())}, indent=2))


if __name__ == "__main__":
    main()
