#!/usr/bin/env python3
"""Build canonical main-table pseudo-edges from scored filtered candidates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from main_table_scoring_protocol import canonical_score_spec, validate_prediction_manifest


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Apply the paper's setting-specific strict threshold while preserving "
            "the bounded LLM score used by RWFT and CAGA."
        )
    )
    parser.add_argument("--setting", required=True)
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument(
        "--candidate-meta-json",
        type=Path,
        default=None,
        help=(
            "Candidate-construction metadata. By default, use the candidate CSV "
            "path with the suffix .meta.json when that sidecar exists."
        ),
    )
    parser.add_argument("--prediction-jsonl", type=Path, required=True)
    parser.add_argument(
        "--prediction-meta-json",
        type=Path,
        default=None,
        help=(
            "Scorer metadata. By default, use <prediction-jsonl>.meta.json; "
            "canonical main-table construction requires this sidecar."
        ),
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "main_table_protocol.json",
    )
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args()


def load_predictions(path):
    predictions = []
    invalid = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = {}
            try:
                record = json.loads(line)
                if record.get("valid_prediction") is False:
                    raise ValueError("invalid generated value")
                value = record.get("predict")
                score = float(value)
            except (json.JSONDecodeError, TypeError, ValueError):
                score = None
            if score is None or not math.isfinite(score) or not 0.0 <= score <= 1.0:
                score = None
                invalid += 1
            try:
                user = int(record["user_id"])
                item = int(record["item_id"])
            except (KeyError, TypeError, ValueError):
                user = item = None
            predictions.append({"score": score, "user": user, "item": item})
    return predictions, invalid


def load_pairs(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"user", "item"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Candidate CSV is missing columns: {sorted(missing)}")
        return list(reader)


def load_candidate_metadata(candidate_csv, explicit_path=None):
    metadata_path = explicit_path or candidate_csv.with_suffix(".meta.json")
    if not metadata_path.exists():
        if explicit_path is not None:
            raise FileNotFoundError(metadata_path)
        return None, None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Candidate metadata must be a JSON object: {metadata_path}")
    return metadata, metadata_path


def load_prediction_metadata(prediction_jsonl, explicit_path=None):
    metadata_path = explicit_path or Path(f"{prediction_jsonl}.meta.json")
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Canonical main-table pseudo-edge construction requires scorer metadata: "
            f"{metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Prediction metadata must be a JSON object: {metadata_path}")
    for key in ("eval_json_sha256", "prediction_jsonl_sha256"):
        if not isinstance(metadata.get(key), str) or not metadata[key]:
            raise ValueError(f"Prediction metadata must record non-empty {key}")
    return metadata, metadata_path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_candidate_provenance(metadata, setting, candidate_csv):
    if metadata is None:
        raise FileNotFoundError(
            "Canonical main-table pseudo-edge construction requires candidate metadata "
            "beside the candidate CSV or via --candidate-meta-json"
        )
    expected_source = setting.get("filter_source", "llm")
    if metadata.get("filter_source") != expected_source:
        raise ValueError(
            f"Candidate metadata filter_source={metadata.get('filter_source')!r} does not "
            f"match the canonical setting's {expected_source!r}"
        )
    if metadata.get("cold_object") != setting["cold_object"]:
        raise ValueError(
            f"Candidate metadata cold_object={metadata.get('cold_object')!r} does not "
            f"match the canonical setting's {setting['cold_object']!r}"
        )
    try:
        topk = int(metadata["topk"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Candidate metadata must record integer topk") from exc
    if topk != int(setting["candidate_budget"]):
        raise ValueError(
            f"Candidate metadata topk={topk} does not match canonical K="
            f"{setting['candidate_budget']}"
        )
    output_csv = metadata.get("output_csv")
    if not isinstance(output_csv, str) or not output_csv:
        raise ValueError("Candidate metadata must record output_csv")
    if Path(output_csv).resolve() != Path(candidate_csv).resolve():
        raise ValueError("Candidate metadata output_csv does not match the candidate CSV")


def validate_prediction_alignment(candidates, predictions):
    if len(candidates) != len(predictions):
        raise ValueError(
            f"Length mismatch: candidates={len(candidates)} predictions={len(predictions)}"
        )
    for line_number, (candidate, prediction) in enumerate(zip(candidates, predictions), start=2):
        expected = (int(candidate["user"]), int(candidate["item"]))
        actual = (prediction["user"], prediction["item"])
        if None in actual:
            raise ValueError(
                f"Prediction at line {line_number} lacks user_id/item_id; cannot verify alignment"
            )
        if actual != expected:
            raise ValueError(
                f"Prediction/candidate mismatch at line {line_number}: "
                f"prediction={actual}, candidate={expected}"
            )


def summarize_candidate_provenance(metadata):
    if metadata is None:
        return None
    keys = (
        "method",
        "filter_source",
        "filter_source_requested",
        "normalize",
        "normalize_external",
        "embedding_provenance",
        "output_csv",
    )
    return {key: metadata[key] for key in keys if key in metadata}


def validate_candidates(rows, setting, para, observed_pairs):
    cold_object = setting["cold_object"]
    candidate_budget = int(setting["candidate_budget"])
    if cold_object == "item":
        strict = para.get("strict_cold_item", para.get("cold_item", []))
        warmup = para.get("warmup_item", [])
        valid_targets = set(map(int, strict)) | set(map(int, warmup))
        valid_counterparts = None
    elif cold_object == "user":
        strict = para.get("strict_cold_user", para.get("cold_user", []))
        warmup = para.get("warmup_user", [])
        valid_targets = set(map(int, strict)) | set(map(int, warmup))
        # User-side simulation and evaluation share the train-visible warm-item
        # universe.  Do not admit an item that appears only in validation/test.
        warm_items = para.get(
            "mixed_warm_item", para.get("train_item", para.get("warm_item", []))
        )
        valid_counterparts = set(map(int, warm_items))
    else:
        raise ValueError(f"Unsupported cold object: {cold_object!r}")

    counts = Counter()
    seen = set()
    normalized = []
    for line_number, row in enumerate(rows, start=2):
        user = int(row["user"])
        item = int(row["item"])
        pair = (user, item)
        if pair in seen:
            raise ValueError(f"Duplicate candidate pair at line {line_number}: {pair}")
        if pair in observed_pairs:
            raise ValueError(
                f"Candidate pair at line {line_number} is already observed in the training graph: {pair}"
            )
        seen.add(pair)
        target = item if cold_object == "item" else user
        counterpart = user if cold_object == "item" else item
        if target not in valid_targets:
            raise ValueError(f"Non-cold target at line {line_number}: {target}")
        if valid_counterparts is not None and counterpart not in valid_counterparts:
            raise ValueError(
                f"User-side candidate item is not in the warm-item universe at line {line_number}: {item}"
            )
        counts[target] += 1
        if counts[target] > candidate_budget:
            raise ValueError(
                f"Target {target} exceeds candidate budget K={candidate_budget}"
            )
        normalized.append(
            {
                "user": user,
                "item": item,
                "entity_type": row.get("entity_type", ""),
            }
        )
    return normalized, counts


def read_observed_pairs(data_dir):
    path = data_dir / "warm_emb.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            (int(row["user"]), int(row["item"]))
            for row in csv.DictReader(handle)
        }


def main():
    args = parse_args()
    protocol = json.loads(args.config.read_text(encoding="utf-8"))
    try:
        setting = protocol["settings"][args.setting]
    except KeyError as exc:
        choices = ", ".join(sorted(protocol.get("settings", {})))
        raise ValueError(f"Unknown setting {args.setting!r}; choose one of: {choices}") from exc
    canonical_spec = canonical_score_spec(args.config, args.setting)

    with (args.data_dir / "convert_dict.pkl").open("rb") as handle:
        para = pickle.load(handle)
    if para.get("cold_object") != setting["cold_object"]:
        raise ValueError(
            f"Split cold_object={para.get('cold_object')!r} does not match setting "
            f"cold_object={setting['cold_object']!r}"
        )

    candidates = load_pairs(args.candidate_csv)
    candidate_metadata, candidate_metadata_path = load_candidate_metadata(
        args.candidate_csv, args.candidate_meta_json
    )
    validate_candidate_provenance(candidate_metadata, setting, args.candidate_csv)
    prediction_metadata, prediction_metadata_path = load_prediction_metadata(
        args.prediction_jsonl, args.prediction_meta_json
    )
    validate_prediction_manifest(prediction_metadata, canonical_spec)
    if prediction_metadata.get("prediction_jsonl_sha256") != file_sha256(args.prediction_jsonl):
        raise ValueError("Prediction JSONL does not match the scorer metadata checksum")
    predictions, invalid = load_predictions(args.prediction_jsonl)
    validate_prediction_alignment(candidates, predictions)
    candidates, counts = validate_candidates(
        candidates, setting, para, read_observed_pairs(args.data_dir)
    )

    threshold = float(setting["threshold"])
    selected = []
    for row, prediction in zip(candidates, predictions):
        score = prediction["score"]
        if score is None or not score > threshold:
            continue
        selected.append({**row, "probability": score})
    selected.sort(key=lambda row: (row["item"], row["user"]))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["user", "item", "entity_type", "probability"]
        )
        writer.writeheader()
        for row in selected:
            writer.writerow({**row, "probability": f"{row['probability']:.8f}"})

    candidate_provenance = summarize_candidate_provenance(candidate_metadata)
    protocol_filter_source = setting.get("filter_source", "llm")
    candidate_filter_source = (
        candidate_provenance.get("filter_source") if candidate_provenance else None
    )
    summary = {
        "setting": args.setting,
        "cold_object": setting["cold_object"],
        "protocol_filter_source": protocol_filter_source,
        "candidate_filter_source": candidate_filter_source,
        "filter_source_matches_protocol": (
            candidate_filter_source == protocol_filter_source
            if candidate_filter_source is not None
            else None
        ),
        "candidate_metadata_file": (
            str(candidate_metadata_path.resolve())
            if candidate_metadata_path is not None
            else None
        ),
        "candidate_provenance": candidate_provenance,
        "prediction_metadata_file": str(prediction_metadata_path.resolve()),
        "prediction_provenance": {
            key: prediction_metadata[key]
            for key in (
                "setting",
                "score_method",
                "max_length",
                "max_new_tokens",
                "prompt_template",
                "eval_json_sha256",
                "prediction_jsonl_sha256",
            )
        },
        "candidate_budget": setting["candidate_budget"],
        "threshold": threshold,
        "selection_rule": "score > threshold",
        "reliability_encoding": "direct bounded pairwise confidence score",
        "candidate_rows": len(candidates),
        "candidate_targets": len(counts),
        "invalid_predictions": invalid,
        "selected_rows": len(selected),
        "output_csv": str(args.output_csv.resolve()),
    }
    summary_path = args.summary_json or args.output_csv.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
