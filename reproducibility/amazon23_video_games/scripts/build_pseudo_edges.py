#!/usr/bin/env python3
"""Build strict Top-K + raw-score-threshold pseudo-edge files.

The scored JSONL is assumed to correspond exactly to the retained candidate
CSV.  Selection is performed independently for each target/entity-type group:

    E_e = {(e, v): v in Top_K(e), score(e, v) > tau}.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_predictions(path: Path) -> pd.DataFrame:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, object]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    "user": int(row["user_id"]),
                    "item": int(row["item_id"]),
                    "entity_type": str(row["entity_type"]),
                    "probability": float(row["predict"]),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.duplicated(["user", "item", "entity_type"]).any():
        raise ValueError("Predictions contain duplicate typed pairs")
    if not frame["probability"].between(0.0, 1.0).all():
        raise ValueError("Prediction scores must lie in [0,1]")
    return frame


parser = argparse.ArgumentParser()
parser.add_argument("--side", choices=("user", "item"), required=True)
parser.add_argument("--candidate-csv", type=Path, required=True)
parser.add_argument("--predictions", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--k", type=int, required=True)
parser.add_argument("--taus", required=True)
parser.add_argument("--prefix", required=True)
args = parser.parse_args()

candidates = pd.read_csv(args.candidate_csv)
required = {"user", "item", "entity_type"}
if not required.issubset(candidates.columns):
    raise ValueError(f"Candidate columns missing: {required - set(candidates.columns)}")
predictions = read_predictions(args.predictions)
target = "user" if args.side == "user" else "item"
counterpart = "item" if args.side == "user" else "user"
candidate_sort = [target, "entity_type"]
candidate_ascending = [True, True]
if "candidate_score" in candidates.columns:
    candidate_sort.extend(["candidate_score", counterpart])
    candidate_ascending.extend([False, True])
else:
    candidate_sort.append(counterpart)
    candidate_ascending.append(True)
candidates = candidates.sort_values(
    candidate_sort, ascending=candidate_ascending, kind="stable"
)
candidates = candidates.groupby([target, "entity_type"], sort=False).head(args.k).copy()
merged = candidates.merge(
    predictions,
    on=["user", "item", "entity_type"],
    how="left",
    validate="one_to_one",
)
if merged["probability"].isna().any() or len(merged) != len(candidates):
    raise ValueError("Candidate/prediction alignment failed")

sort_columns = [target, "entity_type", "probability", counterpart]
merged = merged.sort_values(
    sort_columns, ascending=[True, True, False, True], kind="stable"
)
topk = merged.copy()
args.output_dir.mkdir(parents=True, exist_ok=False)

variants = []
for tau in (float(piece) for piece in args.taus.split(",")):
    selected = topk[topk["probability"] > tau].copy()
    tag = f"{tau:.6f}".rstrip("0").rstrip(".").replace(".", "p")
    output = args.output_dir / f"{args.prefix}_top{args.k}_tau_{tag}.csv"
    selected[["user", "item", "entity_type", "probability"]].to_csv(
        output, index=False, float_format="%.8f"
    )
    counts = selected.groupby([target, "entity_type"]).size()
    all_groups = topk[[target, "entity_type"]].drop_duplicates()
    per_type = {}
    for entity_type, groups in all_groups.groupby("entity_type"):
        ids = groups[target].astype(int)
        available_types = (
            set(counts.index.get_level_values("entity_type"))
            if len(counts)
            else set()
        )
        if entity_type in available_types:
            type_counts = counts.xs(
                entity_type, level="entity_type", drop_level=True
            )
            values = ids.map(type_counts).fillna(0)
        else:
            values = pd.Series(0, index=ids.index, dtype="int64")
        per_type[str(entity_type)] = {
            "targets": int(len(values)),
            "coverage": float((values > 0).mean()),
            "mean_edges_per_target": float(values.mean()),
            "min_edges": int(values.min()),
            "max_edges": int(values.max()),
        }
    summary = {
        "tau": tau,
        "strict_inequality": True,
        "side": args.side,
        "k": args.k,
        "rows": int(len(selected)),
        "per_entity_type": per_type,
        "csv": str(output.resolve()),
        "csv_sha256": sha256(output),
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    variants.append(summary)

manifest = {
    "selection_rule": "per-target Top_K followed by raw prediction score > tau",
    "candidate_csv": str(args.candidate_csv.resolve()),
    "candidate_sha256": sha256(args.candidate_csv),
    "prediction_jsonl": str(args.predictions.resolve()),
    "prediction_sha256": sha256(args.predictions),
    "candidate_rows": int(len(candidates)),
    "prediction_rows": int(len(predictions)),
    "aligned_rows": int(len(merged)),
    "variants": variants,
}
(args.output_dir / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(manifest, indent=2))
