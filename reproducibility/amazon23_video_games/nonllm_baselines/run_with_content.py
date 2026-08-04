#!/usr/bin/env python3
"""Invoke existing baseline trainers while registering an explicit content array."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--trainer", choices=("coldrec", "graph"), required=True)
    args, remainder = parser.parse_known_args()
    scripts = args.source_root / "scripts"
    if not scripts.is_dir():
        raise FileNotFoundError(scripts)
    sys.path.insert(0, str(scripts))
    evaluator = importlib.import_module("evaluate_graph_baselines")
    original = evaluator.content_candidates

    def content_candidates(root: Path, dataset: str):
        explicit = os.environ.get("PROBLLM_ITEM_CONTENT_PATH", "").strip()
        if explicit:
            return [Path(explicit)]
        direct = root / "data" / dataset / f"{dataset}_item_content.npy"
        return [direct] if direct.exists() else original(root, dataset)

    evaluator.content_candidates = content_candidates
    module_name = "train_aldi_gar" if args.trainer == "coldrec" else "train_gnp_migcn"
    trainer = importlib.import_module(module_name)
    sys.argv = [module_name, *remainder]
    trainer.main()


if __name__ == "__main__":
    main()
