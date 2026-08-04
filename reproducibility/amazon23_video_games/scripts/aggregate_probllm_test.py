#!/usr/bin/env python3
"""Aggregate test metrics for the already validation-selected configuration."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


SLICES = ("overall", "strict_cold", "warmup")
METRICS = ("recall@20", "ndcg@20")
SEEDS = (42, 2020, 2021, 2022, 2023)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selector_flag = selection.get(
        "test_metrics_accessed", selection.get("test_metrics_accessed_by_selector")
    )
    if selector_flag is not False:
        raise RuntimeError("Selection manifest does not certify validation-only selection")
    method = selection["best"]["method"]
    rows = []
    for seed in SEEDS:
        path = args.grid_dir / "results" / method / f"seed_{seed}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        test = payload["test"]
        row = {"seed": seed, "path": str(path.resolve())}
        for split in SLICES:
            for metric in METRICS:
                row[f"{split}_{metric}"] = float(test[split][metric])
        rows.append(row)

    keys = [f"{split}_{metric}" for split in SLICES for metric in METRICS]
    summary = {
        key: {
            "mean": statistics.fmean(row[key] for row in rows),
            "sample_sd": statistics.stdev(row[key] for row in rows),
            "values": [row[key] for row in rows],
        }
        for key in keys
    }
    result = {
        "selection": selection["best"],
        "selection_policy": selection["selection_policy"],
        "test_read_after_selection": True,
        "seeds": list(SEEDS),
        "rows": rows,
        "test_summary": summary,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
