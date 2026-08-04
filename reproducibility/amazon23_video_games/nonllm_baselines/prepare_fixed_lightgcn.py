#!/usr/bin/env python3
"""Prepare isolated fixed-LightGCN inputs for Amazon-23 Table-2 baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


DATA_FILES = (
    "warm_emb.csv", "warm_train.csv", "warm_val.csv", "warm_test.csv",
    "warmup_support.csv", "warmup_val.csv", "warmup_test.csv",
    "overall_val.csv", "overall_test.csv", "cold_item.csv",
    "cold_item_val.csv", "cold_item_test.csv", "convert_dict.pkl",
    "split_meta.json", "newlisting_manifest.json", "warm_user_eval_audit.json",
    "n_user_item.pkl", "raw-data.csv", "id_mapping.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def symlink_or_copy(source: Path, destination: Path) -> None:
    try:
        destination.symlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def propagate_lightgcn(
    user0: np.ndarray, item0: np.ndarray, pairs: np.ndarray, layers: int
) -> tuple[np.ndarray, np.ndarray]:
    n_users, n_items = user0.shape[0], item0.shape[0]
    interaction = sp.csr_matrix(
        (np.ones(len(pairs), dtype=np.float32), (pairs[:, 0], pairs[:, 1])),
        shape=(n_users, n_items), dtype=np.float32,
    )
    adjacency = sp.bmat(
        [[None, interaction], [interaction.T, None]], format="csr", dtype=np.float32
    )
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv = np.zeros_like(degree, dtype=np.float32)
    inv[degree > 0] = np.power(degree[degree > 0], -0.5)
    normalized = sp.diags(inv).dot(adjacency).dot(sp.diags(inv)).tocsr()
    current = np.vstack([user0, item0]).astype(np.float32)
    outputs = [current]
    for _ in range(layers):
        current = normalized.dot(current)
        outputs.append(current)
    final = np.mean(outputs, axis=0).astype(np.float32)
    return final[:n_users], final[n_users:]


def create_isolated_runtime(original: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    for source in original.iterdir():
        if source.name == "emb":
            continue
        try:
            (destination / source.name).symlink_to(source, target_is_directory=source.is_dir())
        except OSError:
            if source.is_dir():
                shutil.copytree(source, destination / source.name)
            else:
                shutil.copy2(source, destination / source.name)
    (destination / "emb").mkdir()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--item-content", type=Path, required=True)
    parser.add_argument("--coldrec-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args()

    source_data = args.source_data.resolve()
    for path in (source_data, args.source_checkpoint, args.item_content, args.coldrec_root):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output_root.exists():
        raise FileExistsError(args.output_root)

    data_dir = args.output_root / "data" / args.dataset
    data_dir.mkdir(parents=True)
    for name in DATA_FILES:
        source = source_data / name
        if source.is_file() and name != "convert_dict.pkl":
            symlink_or_copy(source.resolve(), data_dir / name)
    symlink_or_copy(args.item_content.resolve(), data_dir / f"{args.dataset}_item_content.npy")

    with (source_data / "convert_dict.pkl").open("rb") as handle:
        protocol = pickle.load(handle)
    for split in ("val", "test"):
        for suffix in ("user", "user_nb", "item"):
            protocol.setdefault(f"hybrid_{split}_{suffix}", protocol[f"overall_{split}_{suffix}"])
    with (data_dir / "convert_dict.pkl").open("wb") as handle:
        pickle.dump(protocol, handle, protocol=pickle.HIGHEST_PROTOCOL)

    checkpoint = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    required = {"embedding_user.weight", "embedding_item.weight"}
    if set(checkpoint) != required:
        raise ValueError(f"Unexpected checkpoint keys: {sorted(checkpoint)}")
    users = checkpoint["embedding_user.weight"].detach().cpu().float().numpy()
    items = checkpoint["embedding_item.weight"].detach().cpu().float().numpy()
    expected = (int(protocol["user_num"]), int(protocol["item_num"]))
    if (users.shape[0], items.shape[0]) != expected or users.shape[1] != items.shape[1]:
        raise ValueError(f"Checkpoint shape mismatch: users={users.shape}, items={items.shape}, expected={expected}")
    pairs = pd.read_csv(source_data / "warm_emb.csv", dtype=np.int64)[["user", "item"]].to_numpy()
    user_final, item_final = propagate_lightgcn(users, items, pairs, args.layers)
    torch.save(
        {"user_embedding.weight": torch.from_numpy(user_final),
         "item_embedding.weight": torch.from_numpy(item_final)},
        data_dir / "LightGCN_backbone.pt",
    )
    create_isolated_runtime(args.coldrec_root.resolve(), args.output_root / "coldrec_runtime")

    manifest = {
        "dataset": args.dataset,
        "source_data": str(source_data),
        "source_checkpoint": str(args.source_checkpoint.resolve()),
        "source_checkpoint_sha256": sha256(args.source_checkpoint),
        "item_content": str(args.item_content.resolve()),
        "item_content_sha256": sha256(args.item_content),
        "lightgcn_layers": args.layers,
        "evaluation_user_policy": "train-visible users only",
        "candidate_policy": "full strict-cold item group",
    }
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
