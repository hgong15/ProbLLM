#!/usr/bin/env python3
"""Prepare training-graph Amazon-2023 inputs for all four LLM baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pairs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["user", "item"]).astype(int)


def item_texts(data_dir: Path) -> list[str]:
    raw = pd.read_csv(data_dir / "raw-data.csv").sort_values("item")
    if raw["item"].astype(int).tolist() != list(range(len(raw))):
        raise ValueError("raw-data.csv must contain contiguous item ids")
    output = []
    for row in raw.itertuples(index=False):
        title = str(getattr(row, "title", "") or "").strip()
        categories = str(getattr(row, "categories", "") or "").strip()
        suffix = f" [Category: {categories[:160]}]" if categories and categories != "nan" else ""
        output.append((title[:240] + suffix).strip() or f"Product {int(row.item)}")
    return output


def histories(train: pd.DataFrame) -> dict[int, list[int]]:
    result: dict[int, list[int]] = defaultdict(list)
    seen: dict[int, set[int]] = defaultdict(set)
    for user, item in train.itertuples(index=False):
        user, item = int(user), int(item)
        if item not in seen[user]:
            result[user].append(item)
            seen[user].add(item)
    return dict(result)


def tallrec_example(
    user: int,
    target: int,
    user_history: list[int],
    texts: list[str],
    positive: bool | None,
) -> dict[str, object]:
    history = [item for item in user_history if item != target][-10:]
    preference = ", ".join(f'"{texts[item]}"' for item in history)
    return {
        "instruction": (
            "Given the user's preference and unpreference, identify whether the user "
            'will like the target product by answering "Yes." or "No."'
        ),
        "input": (
            f"User Preference: {preference or 'None available'}\n"
            "User Unpreference: None available in this implicit-feedback dataset.\n"
            f'Whether the user will like the target product "{texts[target]}"?'
        ),
        "output": "" if positive is None else ("Yes." if positive else "No."),
        "user": int(user),
        "item": int(target),
    }


def build_tallrec(
    data_dir: Path,
    output_dir: Path,
    seed: int,
    texts: list[str],
    train: pd.DataFrame,
) -> dict[str, object]:
    rng = random.Random(seed)
    history = histories(train)
    visible_items = sorted(train["item"].unique().astype(int).tolist())
    eligible_users = [u for u, items in history.items() if len(items) >= 2]

    def samples(size: int) -> list[dict[str, object]]:
        rows = []
        for index in range(size):
            positive = index % 2 == 0
            user = rng.choice(eligible_users)
            if positive:
                target = rng.choice(history[user])
            else:
                unseen = [item for item in visible_items if item not in set(history[user])]
                target = rng.choice(unseen)
            rows.append(tallrec_example(user, target, history[user], texts, positive))
        rng.shuffle(rows)
        return rows

    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = samples(64)
    val_rows = samples(256)
    (output_dir / "train.json").write_text(
        json.dumps(train_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "val.json").write_text(
        json.dumps(val_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "train_examples": len(train_rows),
        "validation_examples": len(val_rows),
        "balanced_labels": True,
        "positive_target_removed_from_history": True,
    }


def build_wang(
    data_dir: Path,
    output_dir: Path,
    seed: int,
    texts: list[str],
    train: pd.DataFrame,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    history = histories(train)
    users = np.asarray(sorted(history), dtype=np.int64)
    cold = read_pairs(data_dir / "cold_item.csv")
    cold_items = np.asarray(sorted(cold["item"].unique()), dtype=np.int64)
    sample_size = max(1, int(round(0.20 * len(users))))
    sampled_users = np.sort(rng.choice(users, size=sample_size, replace=False))
    rows = []
    for raw_user in sampled_users:
        user = int(raw_user)
        item_a, item_b = map(int, rng.choice(cold_items, size=2, replace=False))
        liked = "; ".join(texts[item] for item in history[user][-20:])
        rows.append(
            {
                "user": user,
                "item_a": item_a,
                "item_b": item_b,
                "prompt": (
                    f"A user has interacted with the following products: {liked}.\n"
                    "Which of the following two new products would this user prefer?\n"
                    f"A. {texts[item_a]}\nB. {texts[item_b]}\nAnswer only A or B."
                ),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pairwise_prompts.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "eligible_training_users": len(users),
        "sample_fraction": 0.20,
        "sampled_users": len(rows),
        "strict_candidate_items": len(cold_items),
    }


def build_llmrec(
    candidates_path: Path,
    scores_path: Path,
    output_dir: Path,
) -> dict[str, object]:
    candidates = pd.read_csv(candidates_path)
    scores = []
    with scores_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                scores.append(float(json.loads(line)["predict"]))
    if len(candidates) != len(scores):
        raise ValueError(f"LLMRec candidate/score mismatch: {len(candidates)} != {len(scores)}")
    frame = candidates[["user", "item", "entity_type"]].copy()
    frame["probability"] = scores
    # The reported LLMRec adaptation uses the shared Top-20 candidate pairs.
    # Candidate files are ordered by descending retrieval score within each
    # target item, so this operation preserves that shared retrieval order.
    frame = (
        frame.groupby(["item", "entity_type"], sort=False)
        .head(20)
        .reset_index(drop=True)
    )
    edges = (
        frame.sort_values(
            ["item", "entity_type", "probability", "user"],
            ascending=[True, True, False, True],
        )
        .groupby(["item", "entity_type"], sort=False)
        .head(2)
        .reset_index(drop=True)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    edges.to_csv(output_dir / "positive_edges.csv", index=False)
    triplets = []
    for user, group in frame.groupby("user", sort=True):
        ordered = group.sort_values(["probability", "item"], ascending=[False, True])
        if len(ordered) < 2:
            continue
        pos, neg = ordered.iloc[0], ordered.iloc[-1]
        if int(pos["item"]) != int(neg["item"]) and float(pos["probability"]) > float(neg["probability"]):
            triplets.append(
                {
                    "user": int(user),
                    "pos_item": int(pos["item"]),
                    "neg_item": int(neg["item"]),
                }
            )
    with (output_dir / "triplets.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["user", "pos_item", "neg_item"])
        writer.writeheader()
        writer.writerows(triplets)
    return {
        "candidate_pairs": len(frame),
        "shared_candidates_per_target": 20,
        "selected_positive_edges": len(edges),
        "positive_negative_triplets": len(triplets),
        "topk_per_target": 2,
    }


def prepare_dmrec(data_dir: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "warm_train.csv": "warm_train.csv",
        "overall_val.csv": "overall_val.csv",
        "overall_test.csv": "overall_test.csv",
        "cold_item_test.csv": "strict_cold_item_test.csv",
        "warmup_test.csv": "warmup_test.csv",
        "n_user_item.pkl": "n_user_item.pkl",
    }
    for source_name, target_name in mapping.items():
        shutil.copy2(data_dir / source_name, output_dir / target_name)
    with (data_dir / "convert_dict.pkl").open("rb") as handle:
        protocol = pickle.load(handle)
    all_items = set(range(int(protocol["item_num"])))
    strict_items = set(map(int, protocol["strict_cold_item"]))
    warmup_items = set(map(int, protocol["warmup_item"]))
    warm_items = set(map(int, protocol["warm_item"]))
    non_target_items = all_items - strict_items - warmup_items - warm_items
    strict_candidates = np.asarray(sorted(strict_items | non_target_items), dtype=np.int64)
    warmup_candidates = np.asarray(sorted(warmup_items | non_target_items), dtype=np.int64)
    np.save(output_dir / "strict_candidate_items.npy", strict_candidates)
    np.save(output_dir / "warmup_candidate_items.npy", warmup_candidates)
    return {
        "strict_candidate_items": len(protocol["strict_cold_item"]),
        "warmup_candidate_items": len(protocol["warmup_item"]),
        "non_target_candidate_items": len(non_target_items),
        "strict_ranking_candidates": len(strict_candidates),
        "warmup_ranking_candidates": len(warmup_candidates),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--candidate-file", type=Path, required=True)
    parser.add_argument("--score-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    train = read_pairs(args.data_dir / "warm_train.csv")
    texts = item_texts(args.data_dir)
    details = {
        "TALLRec": build_tallrec(args.data_dir, args.output_dir / "tallrec", args.seed, texts, train),
        "Wang-Aug": build_wang(args.data_dir, args.output_dir / "wang", args.seed, texts, train),
        "LLMRec": build_llmrec(args.candidate_file, args.score_file, args.output_dir / "llmrec"),
        "DMRec-M": prepare_dmrec(args.data_dir, args.output_dir / "dmrec_data"),
    }
    manifest = {
        "dataset": args.data_dir.name,
        "seed": args.seed,
        "training_history": str(args.data_dir / "warm_train.csv"),
        "validation_used_for_model_selection_only": True,
        "test_used_for_final_evaluation_only": True,
        "input_sha256": {
            str(path): sha256(path)
            for path in (
                args.data_dir / "warm_train.csv",
                args.data_dir / "raw-data.csv",
                args.data_dir / "convert_dict.pkl",
                args.candidate_file,
                args.score_file,
            )
        },
        "methods": details,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
