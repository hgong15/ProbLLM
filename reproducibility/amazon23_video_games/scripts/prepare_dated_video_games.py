#!/usr/bin/env python3
"""Build an Amazon Reviews 2023 item-cold subset with dated new listings.

This is a thin, provenance-preserving wrapper around the project's existing
``prepare_amazon23_postcutoff.py`` pipeline.  The original pipeline filters
only review timestamps.  Here we additionally require the Amazon metadata
field ``Date First Available`` to fall inside the requested availability
window and reject reviews predating that field.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-script",
        type=Path,
        default=Path(__file__).with_name("prepare_base_dataset.py"),
    )
    parser.add_argument("--category", default="Video_Games")
    parser.add_argument(
        "--dataset", default="amazon23_video_games_dated_newlisting"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--coldrec-root", type=Path, required=True)
    parser.add_argument("--availability-start", default="2023-01-01")
    parser.add_argument("--availability-end", default="2023-09-30")
    parser.add_argument("--review-end", default="2023-09-30")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress-every", type=int, default=100000)
    return parser.parse_args()


def load_base(path: Path):
    spec = importlib.util.spec_from_file_location("amazon23_base_prepare", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import base preparation script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_availability(details) -> datetime | None:
    if isinstance(details, str):
        try:
            details = json.loads(details)
        except Exception:
            return None
    if not isinstance(details, dict):
        return None
    raw = None
    for key, value in details.items():
        normalized = str(key).strip().lower().replace("_", " ")
        if normalized == "date first available":
            raw = value
            break
    if raw in (None, ""):
        return None
    parsed = pd.to_datetime(str(raw), errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed.to_pydatetime()


def main() -> None:
    cli = parse_cli()
    base = load_base(cli.base_script)
    availability_start = datetime.strptime(cli.availability_start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    availability_end = datetime.strptime(cli.availability_end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    review_end = datetime.strptime(cli.review_end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    cache: dict[str, object] = {}

    def scan_eligible_metadata(category: str):
        if "metadata" in cache:
            return cache["metadata"], cache["availability"]
        fs = HfFileSystem()
        path = base.jsonl_remote_path("meta", category)
        rows = []
        availability = {}
        scanned = 0
        for obj in base.iter_jsonl(fs, path):
            scanned += 1
            if scanned % cli.progress_every == 0:
                print(f"[new-listing meta] scanned={scanned:,} eligible={len(rows):,}", flush=True)
            dt = parse_availability(obj.get("details"))
            if dt is None or dt < availability_start or dt > availability_end:
                continue
            raw_item = str(obj.get("parent_asin") or obj.get("asin") or "").strip()
            if not raw_item or raw_item in availability:
                continue
            title = base.stringify(obj.get("title"))
            categories = base.stringify(obj.get("categories"))
            features = base.stringify(obj.get("features"))
            description = base.stringify(obj.get("description"))
            details = base.stringify(obj.get("details"))
            text = " ".join(x for x in [title, categories, features, description, details] if x)
            if not text:
                continue
            availability[raw_item] = dt
            rows.append(
                {
                    "raw_item": raw_item,
                    "title": title,
                    "categories": categories,
                    "features": features,
                    "description": description,
                    "details": details,
                    "average_rating": obj.get("average_rating", ""),
                    "rating_number": obj.get("rating_number", ""),
                    "metadata_text": text[:8000],
                }
            )
        metadata = pd.DataFrame(rows).drop_duplicates(["raw_item"], keep="first")
        cache["metadata"] = metadata
        cache["availability"] = availability
        cache["metadata_scanned"] = scanned
        print(f"[new-listing meta] category={category} scanned={scanned:,} eligible={len(metadata):,}", flush=True)
        return metadata, availability

    def collect_reviews(args):
        metadata, availability = scan_eligible_metadata(args.category)
        eligible = set(metadata["raw_item"].tolist())
        fs = HfFileSystem()
        path = base.jsonl_remote_path("review", args.category)
        rows = []
        scanned = 0
        rejected_before_listing = 0
        for obj in base.iter_jsonl(fs, path):
            scanned += 1
            if scanned % cli.progress_every == 0:
                print(
                    f"[new-listing reviews] scanned={scanned:,} kept={len(rows):,} "
                    f"before_listing={rejected_before_listing:,}",
                    flush=True,
                )
            raw_item = str(obj.get("parent_asin") or obj.get("asin") or "").strip()
            if raw_item not in eligible:
                continue
            try:
                rating = float(obj.get("rating", 0.0))
                dt = base.timestamp_to_dt(obj["timestamp"])
            except Exception:
                continue
            if rating < args.min_rating or dt > review_end:
                continue
            if dt < availability[raw_item]:
                rejected_before_listing += 1
                continue
            if args.verified_only and not base.is_verified(obj.get("verified_purchase")):
                continue
            raw_user = str(obj.get("user_id", "")).strip()
            if not raw_user:
                continue
            rows.append(
                {
                    "raw_user": raw_user,
                    "raw_item": raw_item,
                    "rating": rating,
                    "timestamp": int(obj["timestamp"]),
                    "datetime": dt.isoformat(),
                    "review_title": str(obj.get("title", ""))[:300],
                }
            )
        if not rows:
            raise RuntimeError("No reviews survived the dated new-listing filter")
        reviews = pd.DataFrame(rows).sort_values(["timestamp", "raw_user", "raw_item"])
        reviews = reviews.drop_duplicates(["raw_user", "raw_item"], keep="first").reset_index(drop=True)
        cache["reviews_scanned"] = scanned
        cache["rejected_before_listing"] = rejected_before_listing
        print(f"[new-listing reviews] category={args.category} scanned={scanned:,} dedup={len(reviews):,}", flush=True)
        return reviews

    def collect_metadata(args, needed_items):
        metadata, _ = scan_eligible_metadata(args.category)
        out = metadata[metadata["raw_item"].isin(needed_items)].copy()
        if out.empty:
            raise RuntimeError("No dated metadata matched retained reviews")
        return out

    base.collect_reviews = collect_reviews
    base.collect_metadata = collect_metadata

    # Feed the established preparation pipeline a review window containing only
    # interactions already checked against Date First Available above.
    sys.argv = [
        str(cli.base_script),
        "--category", cli.category,
        "--dataset", cli.dataset,
        "--root", str(cli.root),
        "--coldrec_root", str(cli.coldrec_root),
        "--start_date", cli.availability_start,
        "--end_date", cli.review_end,
        "--split_strategy", "relative",
        "--relative_train_frac", "0.5",
        "--relative_val_frac", "0.2",
        "--ensure_visible_opposite",
        "--min_rating", "4.0",
        "--min_user_count", "2",
        "--min_item_count", "1",
        "--warmup_k", "5",
        "--content_dim", "64",
        "--max_eval_entities", "3000",
        "--seed", str(cli.seed),
        "--progress_every", str(cli.progress_every),
    ]
    base.main()

    out_dir = cli.root / "data" / cli.dataset
    meta_path = out_dir / "split_meta.json"
    manifest = json.loads(meta_path.read_text(encoding="utf-8"))
    retained_mapping = json.loads((out_dir / "id_mapping.json").read_text(encoding="utf-8"))["item_map"]
    retained_dates = [cache["availability"][raw] for raw in retained_mapping]
    manifest["metadata_provenance"] = {
        "required_field": "details['Date First Available']",
        "availability_start": cli.availability_start,
        "availability_end": cli.availability_end,
        "review_must_not_predate_availability": True,
        "retained_items_with_dated_metadata": len(retained_dates),
        "retained_availability_min": min(retained_dates).date().isoformat(),
        "retained_availability_max": max(retained_dates).date().isoformat(),
        "metadata_rows_scanned": int(cache["metadata_scanned"]),
        "review_rows_scanned": int(cache["reviews_scanned"]),
        "reviews_rejected_before_listing": int(cache["rejected_before_listing"]),
    }
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "newlisting_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["metadata_provenance"], indent=2), flush=True)


if __name__ == "__main__":
    main()
