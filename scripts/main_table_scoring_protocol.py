"""Canonical pairwise-scoring settings for the reported main tables."""

from __future__ import annotations

import json
from pathlib import Path


def canonical_score_spec(config_path: Path, setting_name: str) -> dict:
    """Return the non-optional scoring settings for one main-table setting."""

    config_path = Path(config_path)
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        setting = protocol["settings"][setting_name]
    except KeyError as exc:
        choices = ", ".join(sorted(protocol.get("settings", {})))
        raise ValueError(
            f"Unknown main-table setting {setting_name!r}; choose one of: {choices}"
        ) from exc

    readout = str(setting.get("score_readout", "")).lower()
    if "next-token logits" in readout:
        score_method = "next_token"
    elif "first valid generated value" in readout:
        score_method = "generate"
    else:
        raise ValueError(
            f"Setting {setting_name!r} has unsupported score readout: "
            f"{setting.get('score_readout')!r}"
        )

    try:
        max_length = int(protocol["shared"]["lora"]["cutoff_length"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Protocol must define shared.lora.cutoff_length") from exc

    return {
        "setting": setting_name,
        "score_method": score_method,
        "max_length": max_length,
        "max_new_tokens": 8,
        "prompt_template": "legacy",
        "score_readout": setting["score_readout"],
        "config_path": str(config_path.resolve()),
    }


def validate_canonical_override(
    spec: dict,
    *,
    score_method: str | None,
    max_length: int | None,
    max_new_tokens: int | None,
    prompt_template: str | None,
) -> None:
    """Reject any command-line override that changes a reported readout."""

    supplied = {
        "score_method": score_method,
        "max_length": max_length,
        "max_new_tokens": max_new_tokens,
        "prompt_template": prompt_template,
    }
    conflicts = {
        key: (value, spec[key])
        for key, value in supplied.items()
        if value is not None and value != spec[key]
    }
    if conflicts:
        detail = ", ".join(
            f"{key}={actual!r} (canonical {expected!r})"
            for key, (actual, expected) in sorted(conflicts.items())
        )
        raise ValueError(
            "Canonical main-table scoring options cannot be overridden: " + detail
        )


def validate_prediction_manifest(metadata: dict, spec: dict) -> None:
    """Verify that a completed prediction file used the canonical scorer setup."""

    if not isinstance(metadata, dict):
        raise ValueError("Prediction metadata must be a JSON object")
    expected = {
        "setting": spec["setting"],
        "score_method": spec["score_method"],
        "max_length": spec["max_length"],
        "max_new_tokens": spec["max_new_tokens"],
        "prompt_template": spec["prompt_template"],
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        detail = ", ".join(
            f"{key}={actual!r} (canonical {expected!r})"
            for key, (actual, expected) in sorted(mismatches.items())
        )
        raise ValueError("Prediction metadata does not match the canonical setting: " + detail)
