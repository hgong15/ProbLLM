#!/usr/bin/env python3
"""Load LLMRec pairwise supervision and run validation-selected training."""

import csv
import os

import numpy as np

import main_best
from register import dataset


def main() -> None:
    path = os.environ.get("COLDAUG_TRIPLET_FILE", "").strip()
    if not path:
        raise ValueError("COLDAUG_TRIPLET_FILE is required")
    triplets = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"user", "pos_item", "neg_item"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain {sorted(required)}")
        for row in reader:
            triplets.append((int(row["user"]), int(row["pos_item"]), int(row["neg_item"])))
    dataset.coldaug_triplets = np.asarray(triplets, dtype=np.int64)
    dataset.coldaug_aux_weight = float(os.environ.get("COLDAUG_AUX_WEIGHT", "0.1"))
    print(
        f"[LLMRec] triplets={len(triplets)} aux_weight={dataset.coldaug_aux_weight}",
        flush=True,
    )
    main_best.main()


if __name__ == "__main__":
    main()
