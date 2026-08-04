#!/usr/bin/env python3
"""Build item-cold candidate users from the dated TF-IDF/SVD item vectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_pairs(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["user", "item"])
    return pd.read_csv(path, usecols=["user", "item"]).astype({"user": int, "item": int})


def targets(data_dir: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    for split in ("val", "test"):
        for item in read_pairs(data_dir / f"cold_item_{split}.csv")["item"].unique():
            result[int(item)] = "strict_cold"
    for split in ("val", "test"):
        for item in read_pairs(data_dir / f"warmup_{split}.csv")["item"].unique():
            result[int(item)] = "warmup"
    return dict(sorted(result.items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--mode", choices=["profile", "itemknn"], required=True)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--diagnostics-json", type=Path, required=True)
    args = parser.parse_args()

    train = read_pairs(args.data_dir / "warm_emb.csv")
    visible_users = np.sort(train["user"].unique())
    content = np.load(args.data_dir / f"{args.dataset}_item_content.npy").astype(np.float32)
    content /= np.maximum(np.linalg.norm(content, axis=1, keepdims=True), 1e-12)
    histories = {
        int(user): group["item"].astype(int).tolist()
        for user, group in train.groupby("user")
    }
    target_map = targets(args.data_dir)
    rows: list[dict] = []
    for item, entity_type in target_map.items():
        target_vec = content[item]
        scores = np.empty(len(visible_users), dtype=np.float32)
        for index, user in enumerate(visible_users):
            history = histories[int(user)]
            history_vec = content[np.asarray(history, dtype=np.int64)]
            if args.mode == "profile":
                profile = history_vec.mean(axis=0)
                profile /= max(float(np.linalg.norm(profile)), 1e-12)
                scores[index] = float(target_vec @ profile)
            else:
                scores[index] = float((history_vec @ target_vec).max())
        observed_users = set(train.loc[train["item"] == item, "user"].astype(int))
        if observed_users:
            scores[np.isin(visible_users, list(observed_users))] = -np.inf
        order = np.lexsort((visible_users, -scores))
        chosen = order[np.isfinite(scores[order])][: args.topk]
        for index in chosen:
            rows.append(
                {
                    "user": int(visible_users[index]),
                    "item": int(item),
                    "entity_type": entity_type,
                    "candidate_score": float(scores[index]),
                }
            )
    frame = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_csv, index=False)
    diagnostic = {
        "method": f"tfidf_svd_{args.mode}_topk_users_per_item",
        "topk": args.topk,
        "candidate_user_pool": "training-visible users only",
        "candidate_users": int(len(visible_users)),
        "targets": int(len(target_map)),
        "rows": int(len(frame)),
        "entity_type_counts": frame["entity_type"].value_counts().to_dict(),
        "output_csv": str(args.output_csv.resolve()),
    }
    args.diagnostics_json.write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(diagnostic, indent=2))


if __name__ == "__main__":
    main()
