#!/usr/bin/env python3
"""Matched-split DMRec-M/Mult-VAE baseline for item cold-start evaluation.

This runner preserves the public DMRec MDDM objective and native full-ranking
output space while adapting data loading and evaluation to ProbLLM's fixed
item-side split files.  Language-space user profiles are constructed only from
training-visible item text embeddings.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--item-emb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--strict-candidate-items",
        type=Path,
        default=None,
        help="Optional .npy array defining the complete strict-cold candidate group.",
    )
    parser.add_argument(
        "--warmup-candidate-items",
        type=Path,
        default=None,
        help="Optional .npy array defining the complete warm-up candidate group.",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_pairs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    users: list[int] = []
    items: list[int] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            users.append(int(row["user"]))
            items.append(int(row["item"]))
    return np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64)


def load_shape(data_dir: Path) -> tuple[int, int]:
    with (data_dir / "n_user_item.pkl").open("rb") as handle:
        shape = pickle.load(handle)
    return int(shape["user"]), int(shape["item"])


def make_matrix(path: Path, shape: tuple[int, int]) -> sp.csr_matrix:
    users, items = read_pairs(path)
    values = np.ones(len(users), dtype=np.float32)
    return sp.csr_matrix((values, (users, items)), shape=shape, dtype=np.float32)


def make_ground_truth(path: Path, user_num: int) -> tuple[list[np.ndarray], np.ndarray]:
    users, items = read_pairs(path)
    buckets: list[list[int]] = [[] for _ in range(user_num)]
    for user, item in zip(users.tolist(), items.tolist()):
        buckets[user].append(item)
    arrays = [np.asarray(sorted(set(values)), dtype=np.int64) for values in buckets]
    active = np.asarray([index for index, values in enumerate(arrays) if len(values)], dtype=np.int64)
    return arrays, active


def load_item_embeddings(path: Path, item_num: int) -> torch.Tensor:
    values = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(values, dict):
        for key in ("item_embeddings", "embeddings", "item_emb"):
            if key in values:
                values = values[key]
                break
    values = torch.as_tensor(values, dtype=torch.float32)
    if values.ndim != 2 or values.shape[0] != item_num:
        raise ValueError(f"Unexpected item embedding shape {tuple(values.shape)}; expected ({item_num}, d)")
    if not torch.isfinite(values).all():
        raise ValueError(f"Non-finite item embeddings in {path}")
    return F.normalize(values, p=2, dim=1)


def training_user_profiles(train: sp.csr_matrix, item_embeddings: torch.Tensor) -> torch.Tensor:
    item_np = item_embeddings.numpy()
    profiles = train @ item_np
    counts = np.asarray(train.sum(axis=1)).reshape(-1, 1)
    profiles = profiles / np.maximum(counts, 1.0)
    profiles = torch.from_numpy(np.asarray(profiles, dtype=np.float32))
    return F.normalize(profiles, p=2, dim=1)


class DMRecMDDM(nn.Module):
    """Public DMRec Mult-VAE MDDM equations (official commit recorded by launcher)."""

    def __init__(
        self,
        item_embeddings: torch.Tensor,
        user_profiles: torch.Tensor,
        beta: float,
        dropout: float,
    ) -> None:
        super().__init__()
        item_num, language_dim = item_embeddings.shape
        self.item_num = item_num
        self.beta = beta
        self.item_profiles = nn.Buffer(item_embeddings)
        self.user_profiles = nn.Buffer(user_profiles)
        self.dropout = nn.Dropout(dropout)
        self.language_mlp = nn.Sequential(
            nn.Linear(language_dim, 600),
            nn.Tanh(),
            nn.Linear(600, 400),
        )
        self.q1 = nn.Linear(item_num, 600)
        self.q2 = nn.Linear(600, 400)
        self.p1 = nn.Linear(200, 600)
        self.p2 = nn.Linear(600, item_num)

    def encode(self, interactions: torch.Tensor, users: torch.Tensor):
        language_hidden = interactions @ self.item_profiles + self.user_profiles[users]
        language_stats = self.language_mlp(language_hidden)
        mu_language, logvar_language = language_stats[:, :200], language_stats[:, 200:]
        collaborative_hidden = torch.tanh(self.q1(self.dropout(interactions)))
        collaborative_stats = self.q2(collaborative_hidden)
        mu_collab, logvar_collab = collaborative_stats[:, :200], collaborative_stats[:, 200:]
        return mu_collab, mu_language, logvar_collab, logvar_language

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.p2(torch.tanh(self.p1(latent)))

    def loss(self, interactions: torch.Tensor, users: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        mu_src, mu_llm, logvar_src, logvar_llm = self.encode(interactions, users)
        mu = mu_src + mu_llm
        logvar = logvar_src + logvar_llm
        std = torch.exp(0.5 * logvar)
        latent = mu + torch.randn_like(std) * std
        logits = self.decode(latent)

        reconstruction = -torch.mean(torch.sum(F.log_softmax(logits, dim=1) * interactions, dim=1))
        prior_kl = -0.5 * torch.mean(
            torch.sum(1.0 + logvar - mu.square() - logvar.exp(), dim=1)
        )
        llm_var = logvar_llm.exp().clamp_min(1e-8)
        model_var = logvar.exp().clamp_min(1e-8)
        language_kl = -0.5 * torch.mean(
            torch.sum(
                1.0
                + torch.log(model_var / llm_var + 1e-8)
                - (mu - mu_llm).square() / llm_var
                - model_var / llm_var,
                dim=1,
            )
        )
        regularization = self.beta * prior_kl + (1.0 - self.beta) * language_kl
        total = reconstruction + regularization
        return total, {
            "reconstruction": float(reconstruction.detach().cpu()),
            "regularization": float(regularization.detach().cpu()),
        }

    @torch.no_grad()
    def scores(self, interactions: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        mu_src, mu_llm, _, _ = self.encode(interactions, users)
        return self.decode(mu_src + mu_llm)


def dense_rows(matrix: sp.csr_matrix, users: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(matrix[users].toarray().astype(np.float32, copy=False)).to(device)


def evaluate(
    model: DMRecMDDM,
    train: sp.csr_matrix,
    ground_truth: list[np.ndarray],
    active_users: np.ndarray,
    candidate_items: np.ndarray | None,
    batch_size: int,
    device: torch.device,
    k: int = 20,
) -> dict[str, float]:
    model.eval()
    recalls: list[float] = []
    ndcgs: list[float] = []
    candidate_mask = None
    if candidate_items is not None:
        candidate_mask = torch.zeros(model.item_num, dtype=torch.bool, device=device)
        candidate_mask[torch.from_numpy(candidate_items).to(device)] = True

    for start in range(0, len(active_users), batch_size):
        batch_users_np = active_users[start : start + batch_size]
        batch_users = torch.from_numpy(batch_users_np).long().to(device)
        interactions = dense_rows(train, batch_users_np, device)
        scores = model.scores(interactions, batch_users)
        scores[interactions.bool()] = -torch.inf
        if candidate_mask is not None:
            scores[:, ~candidate_mask] = -torch.inf
        top_items = torch.topk(scores, k=min(k, scores.shape[1]), dim=1).indices.cpu().numpy()

        for row, user in enumerate(batch_users_np.tolist()):
            truth = ground_truth[user]
            hits = np.isin(top_items[row], truth, assume_unique=False)
            recalls.append(float(hits.sum() / len(truth)))
            discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
            dcg = float((hits * discounts).sum())
            ideal_len = min(len(truth), len(hits))
            idcg = float(discounts[:ideal_len].sum())
            ndcgs.append(dcg / idcg if idcg else 0.0)
    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "users": int(len(active_users)),
        "candidate_items": int(model.item_num if candidate_items is None else len(candidate_items)),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    seed_everything(args.seed)
    device = torch.device(args.device)
    user_num, item_num = load_shape(args.data_dir)
    shape = (user_num, item_num)
    train = make_matrix(args.data_dir / "warm_train.csv", shape)
    item_embeddings = load_item_embeddings(args.item_emb, item_num)
    user_profiles = training_user_profiles(train, item_embeddings)

    split_files = {
        "overall_val": "overall_val.csv",
        "overall_test": "overall_test.csv",
        "strict_cold_test": "strict_cold_item_test.csv",
        "warmup_test": "warmup_test.csv",
    }
    ground_truth = {}
    active_users = {}
    candidate_items: dict[str, np.ndarray | None] = {"overall_val": None, "overall_test": None}
    for name, filename in split_files.items():
        truth, users = make_ground_truth(args.data_dir / filename, user_num)
        ground_truth[name], active_users[name] = truth, users
        if name in ("strict_cold_test", "warmup_test"):
            _, items = read_pairs(args.data_dir / filename)
            candidate_items[name] = np.unique(items)
    if args.strict_candidate_items is not None:
        candidate_items["strict_cold_test"] = np.unique(
            np.asarray(np.load(args.strict_candidate_items), dtype=np.int64)
        )
    if args.warmup_candidate_items is not None:
        candidate_items["warmup_test"] = np.unique(
            np.asarray(np.load(args.warmup_candidate_items), dtype=np.int64)
        )

    model = DMRecMDDM(item_embeddings, user_profiles, args.beta, args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    train_users = np.arange(user_num, dtype=np.int64)
    best_recall = -math.inf
    best_epoch = -1
    best_state = None
    stale = 0
    history = []
    started = time.time()

    for epoch in range(args.max_epochs):
        model.train()
        np.random.shuffle(train_users)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, user_num, args.batch_size):
            batch_users_np = train_users[start : start + args.batch_size]
            batch_users = torch.from_numpy(batch_users_np).long().to(device)
            interactions = dense_rows(train, batch_users_np, device)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.loss(interactions, batch_users)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1

        if epoch % args.eval_every == 0:
            val = evaluate(
                model,
                train,
                ground_truth["overall_val"],
                active_users["overall_val"],
                None,
                args.eval_batch_size,
                device,
            )
            record = {"epoch": epoch, "loss": epoch_loss / max(batches, 1), **val}
            history.append(record)
            print(json.dumps(record), flush=True)
            if val["recall@20"] > best_recall:
                best_recall = val["recall@20"]
                best_epoch = epoch
                best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    break

    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    results = {}
    for name in ("overall_test", "strict_cold_test", "warmup_test"):
        results[name] = evaluate(
            model,
            train,
            ground_truth[name],
            active_users[name],
            candidate_items.get(name),
            args.eval_batch_size,
            device,
        )

    payload = {
        "method": "DMRec-M (Mult-VAE + MDDM), matched-split adaptation",
        "official_commit": "58ff3029601c935f1fdfa1f0df85a6c38300f4f1",
        "seed": args.seed,
        "beta": args.beta,
        "dropout": args.dropout,
        "learning_rate": args.lr,
        "train_file": str(args.data_dir / "warm_train.csv"),
        "item_embedding_file": str(args.item_emb),
        "strict_candidate_items": str(args.strict_candidate_items) if args.strict_candidate_items else None,
        "warmup_candidate_items": str(args.warmup_candidate_items) if args.warmup_candidate_items else None,
        "best_epoch": best_epoch,
        "best_validation_recall@20": best_recall,
        "elapsed_seconds": time.time() - started,
        "results": results,
        "history": history,
    }
    with (args.output_dir / "result.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    torch.save(best_state, args.output_dir / "best_state.pt")
    (args.output_dir / "COMPLETE").write_text("complete\n", encoding="utf-8")
    print(json.dumps(payload["results"], indent=2), flush=True)


if __name__ == "__main__":
    main()
