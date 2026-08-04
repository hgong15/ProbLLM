#!/usr/bin/env python3
"""Build Amazon-2023 product SFT and user-history inputs from the training graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compact_text(row: pd.Series) -> str:
    title = "" if pd.isna(row.get("title")) else str(row.get("title")).strip()
    categories = "" if pd.isna(row.get("categories")) else str(row.get("categories")).strip()
    text = title[:240]
    if categories:
        text += f" [Category: {categories[:160]}]"
    return text or "Unknown product"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--llama-data-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=1200)
    parser.add_argument("--history-items", type=int, default=20)
    parser.add_argument(
        "--leave-one-out-sft",
        action="store_true",
        help="Remove each positive target from its SFT history and pair it with a negative under the same history.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    raw = pd.read_csv(args.data_dir / "raw-data.csv").sort_values("item")
    if raw["item"].astype(int).tolist() != list(range(len(raw))):
        raise ValueError("raw-data.csv item ids must be contiguous and ordered")
    item_text = [compact_text(row) for _, row in raw.iterrows()]
    train = pd.read_csv(args.data_dir / "warm_emb.csv", usecols=["user", "item"])
    train = train.astype({"user": int, "item": int})
    with (args.data_dir / "n_user_item.pkl").open("rb") as handle:
        sizes = pickle.load(handle)
    user_count = int(sizes["user"])

    histories: dict[int, list[int]] = defaultdict(list)
    observed: dict[int, set[int]] = defaultdict(set)
    for user, item in train.itertuples(index=False):
        if item not in observed[user]:
            histories[user].append(item)
            observed[user].add(item)
    visible_items = sorted(set(train["item"].tolist()))

    preferences: list[str] = []
    for user in range(user_count):
        selected = histories.get(user, [])[-args.history_items :]
        profile = " | ".join(item_text[item] for item in selected)
        preferences.append(profile[:3000] or "No training-visible product history")
    with (args.data_dir / "train_user_preference_list.pkl").open("wb") as handle:
        pickle.dump(preferences, handle, protocol=4)

    instruction = (
        "Given a user's training-visible liked products and a target product, "
        "predict whether the user will like the target product. "
        "Answer with exactly 1 for likely like or 0 otherwise."
    )
    positives = list(dict.fromkeys(map(tuple, train[["user", "item"]].to_numpy().tolist())))
    if args.leave_one_out_sft:
        positives = [pair for pair in positives if len(histories[pair[0]]) >= 2]
    rng.shuffle(positives)
    pair_budget = args.max_samples // 2
    samples: list[dict] = []
    for user, item in positives:
        negative_pool = [candidate for candidate in visible_items if candidate not in observed[user]]
        if not negative_pool:
            continue
        negative = rng.choice(negative_pool)
        if args.leave_one_out_sft:
            sample_history_items = [
                candidate for candidate in histories[user] if candidate != item
            ][-args.history_items :]
            sample_history = (
                " | ".join(item_text[candidate] for candidate in sample_history_items)[:3000]
                or "No training-visible product history"
            )
        else:
            sample_history = preferences[user]
        for target, label in ((item, "1"), (negative, "0")):
            samples.append(
                {
                    "instruction": instruction,
                    "input": f"User history: {sample_history}\nTarget product: {item_text[target]}",
                    "output": label,
                    "user_id": int(user),
                    "item_id": int(target),
                }
            )
        if len(samples) >= 2 * pair_budget:
            break
    rng.shuffle(samples)
    samples = samples[: args.max_samples]
    if len(samples) < min(args.max_samples, 2 * len(positives)):
        raise RuntimeError(f"Too few balanced samples: {len(samples)}")

    sample_path = args.data_dir / "train_sample.json"
    sample_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.llama_data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sample_path, args.llama_data_dir / "train_sample.json")
    dataset_info = {
        "train_sample": {
            "file_name": "train_sample.json",
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        }
    }
    (args.llama_data_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "dataset_dir": str(args.data_dir.resolve()),
        "seed": args.seed,
        "training_edges": int(len(train)),
        "training_visible_users": int(train["user"].nunique()),
        "training_visible_items": int(len(visible_items)),
        "history_limit": args.history_items,
        "negative_sampling_universe": "training-visible items only",
        "leave_one_out_sft": bool(args.leave_one_out_sft),
        "eligible_positive_pairs": len(positives),
        "samples": len(samples),
        "positives": sum(row["output"] == "1" for row in samples),
        "negatives": sum(row["output"] == "0" for row in samples),
        "warm_emb_sha256": sha256(args.data_dir / "warm_emb.csv"),
        "train_sample_sha256": sha256(sample_path),
    }
    (args.data_dir / "probllm_sft_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
