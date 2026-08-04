#!/usr/bin/env python3
"""Aggregate the Amazon audit seed-level CSV into mean and sample SD."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


SEEDS = (42, 2020, 2021, 2022, 2023)
SPLITS = ("overall", "strict_cold", "warmup")
METRICS = ("recall@20", "ndcg@20")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    values: dict[str, dict[str, dict[str, list[tuple[int, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    groups: dict[str, str] = {}
    with args.input.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            method = row["method"]
            groups[method] = row["group"]
            seed = int(row["seed"])
            split = row["split"]
            values[method][split]["recall@20"].append(
                (seed, float(row["recall@20"]))
            )
            values[method][split]["ndcg@20"].append(
                (seed, float(row["ndcg@20"]))
            )

    metrics: dict[str, object] = {}
    for method in sorted(values):
        method_result: dict[str, object] = {"group": groups[method]}
        for split in SPLITS:
            split_result: dict[str, object] = {}
            for metric in METRICS:
                ordered = sorted(values[method][split][metric])
                if tuple(seed for seed, _ in ordered) != SEEDS:
                    raise ValueError(
                        f"{method}/{split}/{metric} does not contain the five fixed seeds"
                    )
                observed = [value for _, value in ordered]
                split_result[metric] = {
                    "values": observed,
                    "mean": statistics.fmean(observed),
                    "sample_sd": statistics.stdev(observed),
                }
            method_result[split] = split_result
        metrics[method] = method_result

    payload = {
        "dataset": "Amazon Reviews 2023 Video Games dated-new-listing audit",
        "seeds": list(SEEDS),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"methods": len(metrics), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
