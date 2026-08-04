#!/usr/bin/env python3
"""Select the configuration with the highest mean Overall validation NDCG."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


SEEDS = (42, 2020, 2021, 2022, 2023)
SLICES = ("overall", "strict_cold", "warmup")
METRICS = ("recall@20", "ndcg@20")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs = list(csv.DictReader((args.grid_dir / "jobs.csv").open(encoding="utf-8")))
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    config: dict[str, dict[str, str]] = {}
    for job in jobs:
        method, seed = job["method"], int(job["seed"])
        path = args.grid_dir / "results" / method / f"seed_{seed}.json"
        validation = json.loads(path.read_text(encoding="utf-8"))["val"]
        row: dict[str, object] = {"seed": seed, "path": str(path.resolve())}
        for split in SLICES:
            for metric in METRICS:
                row[f"{split}_{metric}"] = float(validation[split][metric])
        grouped[method].append(row)
        config[method] = {
            "method": method,
            "beta": job["beta"],
            "gamma": job["gamma"],
            "best_metric": job["best_metric"],
            "epochs": job["epochs"],
        }
    keys = [f"{split}_{metric}" for split in SLICES for metric in METRICS]
    ranking = []
    for method, rows in grouped.items():
        if {int(row["seed"]) for row in rows} != set(SEEDS):
            raise RuntimeError(f"Incomplete seeds for {method}")
        ranking.append(
            {
                **config[method],
                "validation_mean": {
                    key: statistics.fmean(float(row[key]) for row in rows) for key in keys
                },
                "validation_sd": {
                    key: statistics.stdev(float(row[key]) for row in rows) for key in keys
                },
            }
        )
    ranking.sort(
        key=lambda row: (
            row["validation_mean"]["overall_ndcg@20"],
            row["validation_mean"]["overall_recall@20"],
        ),
        reverse=True,
    )
    result = {
        "selection_policy": (
            "validation only: maximize five-seed mean Overall validation NDCG@20; "
            "tie-break by five-seed mean Overall validation Recall@20"
        ),
        "test_metrics_accessed_by_selector": False,
        "seeds": list(SEEDS),
        "best": ranking[0],
        "ranking": ranking,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["best"], indent=2))


if __name__ == "__main__":
    main()
