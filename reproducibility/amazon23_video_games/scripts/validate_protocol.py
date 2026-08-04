#!/usr/bin/env python3
"""Validate one prepared Amazon Video Games audit split."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd


EXPECTED = {
    "users": 740,
    "items": 653,
    "strict_cold": 263,
    "warmup": 120,
    "warm": 48,
    "non_target": 222,
    "overall_candidates": 653,
    "strict_candidates": 485,
    "warmup_candidates": 342,
}


def read_pairs(path: Path) -> set[tuple[int, int]]:
    frame = pd.read_csv(path, usecols=["user", "item"])
    return set(map(tuple, frame[["user", "item"]].astype(int).to_numpy()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    data_dir = args.data_dir

    with (data_dir / "convert_dict.pkl").open("rb") as handle:
        protocol = pickle.load(handle)
    strict = set(map(int, protocol["strict_cold_item"]))
    warmup = set(map(int, protocol["warmup_item"]))
    warm = set(map(int, protocol["warm_item"]))
    all_items = set(range(int(protocol["item_num"])))
    non_target = all_items - strict - warmup - warm

    observed = {
        "users": int(protocol["user_num"]),
        "items": int(protocol["item_num"]),
        "strict_cold": len(strict),
        "warmup": len(warmup),
        "warm": len(warm),
        "non_target": len(non_target),
        "overall_candidates": len(all_items),
        "strict_candidates": len(strict | non_target),
        "warmup_candidates": len(warmup | non_target),
    }
    if observed != EXPECTED:
        raise ValueError(f"Protocol count mismatch: expected={EXPECTED}, observed={observed}")
    if strict & warmup or strict & warm or warmup & warm:
        raise ValueError("Target item groups overlap")

    train = read_pairs(data_dir / "warm_train.csv")
    train_items = {item for _, item in train}
    if strict & train_items:
        raise ValueError("Strict-cold products occur in the training graph")
    for split_file in (
        "overall_val.csv",
        "overall_test.csv",
        "cold_item_val.csv",
        "cold_item_test.csv",
        "warmup_val.csv",
        "warmup_test.csv",
    ):
        overlap = train & read_pairs(data_dir / split_file)
        if overlap:
            raise ValueError(f"Training/evaluation overlap in {split_file}: {len(overlap)}")

    manifest_path = data_dir / "newlisting_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provenance = manifest["metadata_provenance"]
    if not provenance["review_must_not_predate_availability"]:
        raise ValueError("Product-specific availability-date filtering is disabled")
    if provenance["retained_items_with_dated_metadata"] != EXPECTED["items"]:
        raise ValueError("Not every retained product has dated metadata")

    result = {
        "data_dir": str(data_dir.resolve()),
        "counts": observed,
        "availability_min": provenance["retained_availability_min"],
        "availability_max": provenance["retained_availability_max"],
        "training_edges": len(train),
        "status": "ok",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
