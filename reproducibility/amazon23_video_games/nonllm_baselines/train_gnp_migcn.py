#!/usr/bin/env python
import argparse
import json
import math
import os
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate_graph_baselines import (
    SPLITS,
    combine_masks,
    evaluate_split,
    load_base_embeddings,
    load_item_content,
    propagate_lightgcn,
    read_pairs,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_dir_candidates(root: Path, dataset_key: str, model: str, seed: int):
    base = root / "experiments" / "revision_main" / dataset_key / model
    names = []
    configured = os.environ.get("UNIFIED_REC_WARM_METHOD", "").strip()
    if configured:
        names.append(configured)
    if dataset_key == "CiteULike_item" and model == "mf":
        names.append("warm_only_mf_fix")
    names.append("warm_only")
    return [base / name / f"seed_{seed}" for name in dict.fromkeys(names)]


def find_seed_dir(root: Path, dataset_key: str, model: str, seed: int):
    for path in seed_dir_candidates(root, dataset_key, model, seed):
        if path.exists():
            return path
    raise FileNotFoundError(f"No warm-only seed dir found for {dataset_key} {model} seed={seed}")


def load_split(seed_dir: Path):
    with (seed_dir / "convert_dict.pkl").open("rb") as f:
        return pickle.load(f)


def build_user_positive_sets(train_df: pd.DataFrame):
    pos = defaultdict(set)
    for user, item in train_df[["user", "item"]].itertuples(index=False):
        pos[int(user)].add(int(item))
    return pos


def sample_negative_items(users, candidate_items, user_pos, rng):
    neg = np.empty(len(users), dtype=np.int64)
    for idx, user in enumerate(users.tolist()):
        blocked = user_pos.get(int(user), set())
        for _ in range(100):
            item = int(candidate_items[int(rng.integers(0, len(candidate_items)))])
            if item not in blocked:
                neg[idx] = item
                break
        else:
            neg[idx] = int(candidate_items[int(rng.integers(0, len(candidate_items)))])
    return neg


def build_exact_walk_layers(user_emb, item_emb, train_df: pd.DataFrame, n_layers: int):
    n_user, dim = user_emb.shape
    n_item = item_emb.shape[0]
    rows = train_df["user"].to_numpy(dtype=np.int64)
    cols = train_df["item"].to_numpy(dtype=np.int64)
    user_deg = np.bincount(rows, minlength=n_user).astype(np.float32)
    item_deg = np.bincount(cols, minlength=n_item).astype(np.float32)

    user_neighbors = [[] for _ in range(n_user)]
    item_neighbors = [[] for _ in range(n_item)]
    for user, item in zip(rows.tolist(), cols.tolist()):
        user_neighbors[user].append(item)
        item_neighbors[item].append(user)

    user_layers = [user_emb.astype(np.float32)]
    item_layers = [item_emb.astype(np.float32)]
    cur_user = user_layers[0]
    cur_item = item_layers[0]
    for _ in range(n_layers):
        next_user = np.zeros((n_user, dim), dtype=np.float32)
        next_item = np.zeros((n_item, dim), dtype=np.float32)
        for user, items in enumerate(user_neighbors):
            if items:
                next_user[user] = cur_item[np.asarray(items, dtype=np.int64)].mean(axis=0)
        for item, users in enumerate(item_neighbors):
            if users:
                next_item[item] = cur_user[np.asarray(users, dtype=np.int64)].mean(axis=0)
        user_layers.append(next_user)
        item_layers.append(next_item)
        cur_user, cur_item = next_user, next_item

    meta = {
        "walk_pooling": "exact_expectation_of_uniform_random_walk_mean_pooling",
        "num_layers": int(n_layers),
        "warm_user_degree_mean": float(user_deg[user_deg > 0].mean()) if np.any(user_deg > 0) else 0.0,
        "warm_item_degree_mean": float(item_deg[item_deg > 0].mean()) if np.any(item_deg > 0) else 0.0,
    }
    return np.stack(user_layers, axis=0), np.stack(item_layers, axis=0), meta


def weighted_layers(layers, logits):
    weights = torch.softmax(logits, dim=0).view(-1, 1, 1)
    return (layers * weights).sum(dim=0)


class ItemPatchingMLP(nn.Module):
    def __init__(self, emb_dim, content_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim + content_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, item_repr, item_content):
        return self.net(torch.cat([item_repr, item_content], dim=-1))


class GNPItemColdStart(nn.Module):
    def __init__(self, user_layers, item_layers, item_content, hidden_dim):
        super().__init__()
        self.register_buffer("user_layers", torch.as_tensor(user_layers, dtype=torch.float32))
        self.register_buffer("item_layers", torch.as_tensor(item_layers, dtype=torch.float32))
        self.register_buffer("item_content", torch.as_tensor(item_content, dtype=torch.float32))
        emb_dim = item_layers.shape[-1]
        content_dim = item_content.shape[-1]
        self.user_logits = nn.Parameter(torch.zeros(user_layers.shape[0], dtype=torch.float32))
        self.item_logits = nn.Parameter(torch.zeros(item_layers.shape[0], dtype=torch.float32))
        self.item_patch = ItemPatchingMLP(emb_dim, content_dim, hidden_dim)

    def gwarmer_user_all(self):
        return weighted_layers(self.user_layers, self.user_logits)

    def gwarmer_item_all(self):
        return weighted_layers(self.item_layers, self.item_logits)

    def forward(self, users, items, labels, tau):
        user_all = self.gwarmer_user_all()
        item_all = self.gwarmer_item_all()
        user_repr = user_all[users]
        item_repr = item_all[items]
        warm_score = (user_repr * item_repr).sum(dim=-1)
        drop = (torch.rand((len(items), 1), device=items.device) < tau).float()
        item_patch = self.item_patch(item_repr * (1.0 - drop), self.item_content[items])
        patch_score = (user_repr * item_patch).sum(dim=-1)
        loss_w = F.mse_loss(torch.sigmoid(warm_score), labels)
        loss_p = F.mse_loss(torch.sigmoid(patch_score), labels)
        return loss_w + loss_p, loss_w.detach(), loss_p.detach()

    @torch.no_grad()
    def export_item_embeddings(self, target_items, batch_size):
        user_emb = self.gwarmer_user_all()
        item_emb = self.gwarmer_item_all().clone()
        zero = torch.zeros((batch_size, item_emb.shape[1]), device=item_emb.device)
        targets = torch.as_tensor(target_items, dtype=torch.long, device=item_emb.device)
        for start in range(0, len(targets), batch_size):
            batch = targets[start : start + batch_size]
            zeros = zero[: len(batch)]
            item_emb[batch] = self.item_patch(zeros, self.item_content[batch])
        return user_emb.cpu().numpy().astype(np.float32), item_emb.cpu().numpy().astype(np.float32)


def users_by_item(train_df: pd.DataFrame):
    grouped = defaultdict(list)
    for user, item in train_df[["user", "item"]].itertuples(index=False):
        grouped[int(item)].append(int(user))
    return grouped


def pmi_related_user_views(train_df: pd.DataFrame, user_emb, item_num: int):
    n_user = user_emb.shape[0]
    rows = train_df["user"].to_numpy(dtype=np.int64)
    cols = train_df["item"].to_numpy(dtype=np.int64)
    user_deg = np.bincount(rows, minlength=n_user).astype(np.float32)
    item_deg = np.bincount(cols, minlength=item_num).astype(np.float32)
    total = float(len(train_df))
    grouped = users_by_item(train_df)
    global_user = user_emb[user_deg > 0].mean(axis=0) if np.any(user_deg > 0) else user_emb.mean(axis=0)
    out = np.tile(global_user.astype(np.float32), (item_num, 1))
    for item, users in grouped.items():
        arr = np.asarray(users, dtype=np.int64)
        denom = np.maximum(user_deg[arr] * item_deg[item], 1.0)
        weights = np.maximum(np.log(total / denom), 0.0).astype(np.float32)
        if float(weights.sum()) <= 1e-12:
            weights = np.ones_like(weights, dtype=np.float32)
        weights = weights / np.maximum(float(weights.sum()), 1e-12)
        out[item] = weights @ user_emb[arr]
    meta = {
        "pmi_formula": "positive_log(total_interactions/(user_degree*item_degree)) for observed user-item pairs",
        "items_with_observed_related_users": int(len(grouped)),
    }
    return out.astype(np.float32), grouped, user_deg, item_deg, meta


def target_pmi_views_from_content(item_content, warm_items, warm_content, warm_related_views, target_items, neighbor_k):
    out = {}
    take = min(neighbor_k, len(warm_items))
    batch_size = 128
    for start in range(0, len(target_items), batch_size):
        batch = target_items[start : start + batch_size]
        sim = item_content[batch] @ warm_content.T
        pos = np.argpartition(-sim, np.arange(take), axis=1)[:, :take]
        for row_idx, item in enumerate(batch.tolist()):
            local = pos[row_idx]
            local = local[np.argsort(-sim[row_idx, local])]
            sims = np.maximum(sim[row_idx, local], 0.0).astype(np.float32)
            if float(sims.sum()) <= 1e-12:
                sims = np.ones_like(sims, dtype=np.float32)
            sims = sims / np.maximum(float(sims.sum()), 1e-12)
            out[int(item)] = sims @ warm_related_views[warm_items[local]]
    return out


def target_pmi_views_from_support(support_df: pd.DataFrame, user_emb, target_items, fallback_views):
    out = dict(fallback_views)
    grouped = users_by_item(support_df)
    for item, users in grouped.items():
        if int(item) not in target_items:
            continue
        arr = np.asarray(users, dtype=np.int64)
        out[int(item)] = user_emb[arr].mean(axis=0)
    return out


def override_strict_related_views(target_views, strict_items, warm_related, train_items, policy):
    if policy == "content_neighbor":
        return target_views
    out = dict(target_views)
    if policy == "global":
        replacement = warm_related[train_items].mean(axis=0).astype(np.float32)
    elif policy == "zero":
        replacement = np.zeros(warm_related.shape[1], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported strict related-user policy: {policy}")
    for item in strict_items.tolist():
        out[int(item)] = replacement
    return out


class MIGCNItemColdStart(nn.Module):
    def __init__(self, user_emb, item_emb, item_content, related_view, hidden_dim):
        super().__init__()
        self.register_buffer("user_emb", torch.as_tensor(user_emb, dtype=torch.float32))
        self.register_buffer("base_item_emb", torch.as_tensor(item_emb, dtype=torch.float32))
        self.register_buffer("item_content", torch.as_tensor(item_content, dtype=torch.float32))
        self.register_buffer("related_view", torch.as_tensor(related_view, dtype=torch.float32))
        emb_dim = item_emb.shape[-1]
        content_dim = item_content.shape[-1]
        self.content_net = nn.Sequential(
            nn.Linear(content_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.related_net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.mix_logit = nn.Parameter(torch.tensor(0.0))

    def item_views(self, items):
        content_view = self.content_net(self.item_content[items])
        related_view = self.related_net(self.related_view[items])
        mix = torch.sigmoid(self.mix_logit)
        final = mix * content_view + (1.0 - mix) * related_view
        return final, content_view, related_view

    def forward(self, users, items, labels, lambda_similarity, lambda_distill):
        item_final, content_view, related_view = self.item_views(items)
        scores = (self.user_emb[users] * item_final).sum(dim=-1)
        relation_loss = F.binary_cross_entropy_with_logits(scores, labels)
        similarity_loss = F.mse_loss(content_view, related_view)
        distill_loss = F.mse_loss(item_final, self.base_item_emb[items])
        loss = relation_loss + lambda_similarity * similarity_loss + lambda_distill * distill_loss
        return loss, relation_loss.detach(), similarity_loss.detach(), distill_loss.detach()

    @torch.no_grad()
    def export_item_embeddings(self, target_related_views, target_items, batch_size):
        item_emb = self.base_item_emb.clone()
        target_related = torch.as_tensor(target_related_views, dtype=torch.float32, device=item_emb.device)
        targets = torch.as_tensor(target_items, dtype=torch.long, device=item_emb.device)
        old_related = self.related_view
        self.related_view = target_related
        for start in range(0, len(targets), batch_size):
            batch_pos = torch.arange(start, min(start + batch_size, len(targets)), device=item_emb.device)
            item_ids = targets[batch_pos]
            item_final, _, _ = self.item_views(item_ids)
            item_emb[item_ids] = item_final
        self.related_view = old_related
        return self.user_emb.cpu().numpy().astype(np.float32), item_emb.cpu().numpy().astype(np.float32)


def train_loop(model, train_df, candidate_items, user_pos, args, train_kind):
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    users_np = train_df["user"].to_numpy(dtype=np.int64)
    items_np = train_df["item"].to_numpy(dtype=np.int64)
    n_pos = len(users_np)
    history = []
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(n_pos)
        totals = defaultdict(float)
        steps = 0
        for start in range(0, n_pos, args.batch_size):
            pos_idx = order[start : start + args.batch_size]
            pos_users = users_np[pos_idx]
            pos_items = items_np[pos_idx]
            neg_users = np.repeat(pos_users, args.neg_ratio)
            neg_items = sample_negative_items(neg_users, candidate_items, user_pos, rng)
            batch_users = np.concatenate([pos_users, neg_users])
            batch_items = np.concatenate([pos_items, neg_items])
            labels = np.concatenate(
                [np.ones(len(pos_users), dtype=np.float32), np.zeros(len(neg_users), dtype=np.float32)]
            )
            users = torch.as_tensor(batch_users, dtype=torch.long, device=device)
            items = torch.as_tensor(batch_items, dtype=torch.long, device=device)
            y = torch.as_tensor(labels, dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            if train_kind == "gnp":
                loss, aux1, aux2 = model(users, items, y, args.tau)
                values = {"loss": loss, "warm_mse": aux1, "patch_mse": aux2}
            else:
                loss, aux1, aux2, aux3 = model(
                    users,
                    items,
                    y,
                    lambda_similarity=args.lambda_similarity,
                    lambda_distill=args.lambda_distill,
                )
                values = {"loss": loss, "relation": aux1, "similarity": aux2, "distill": aux3}
            loss.backward()
            optimizer.step()
            for key, value in values.items():
                totals[key] += float(value.detach().cpu())
            steps += 1
        row = {"epoch": epoch, **{key: value / max(steps, 1) for key, value in totals.items()}}
        history.append(row)
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            msg = " ".join(f"{key}={value:.5f}" for key, value in row.items() if key != "epoch")
            print(f"epoch={epoch} {msg}", flush=True)
    return history


def evaluate_and_save(user_emb, item_emb, para, args, out_dir: Path, meta):
    warm_item = para.get("warm_item", np.array([], dtype=np.int32))
    strict_cold_item = para.get("strict_cold_item", para.get("cold_item", np.array([], dtype=np.int32)))
    warmup_item = para.get("warmup_item", np.array([], dtype=np.int32))
    mode = os.environ.get("PROBLLM_EVAL_CANDIDATE_MODE", "full").strip().lower()
    if mode in {"coldrec", "coldrec_item", "official", "official_cold"}:
        split_masks = {
            "strict_cold": combine_masks(warm_item),
            "warmup": combine_masks(warm_item),
            "warm": combine_masks(strict_cold_item, warmup_item),
            "overall": None,
        }
    elif mode in {"group", "grouped", "split", "target"}:
        split_masks = {
            "strict_cold": combine_masks(warm_item, warmup_item),
            "warmup": combine_masks(warm_item, strict_cold_item),
            "warm": combine_masks(strict_cold_item, warmup_item),
            "overall": None,
        }
    else:
        split_masks = {"strict_cold": None, "warmup": None, "warm": None, "overall": None}
    meta = dict(meta)
    meta["eval_candidate_mode"] = mode
    metrics = {
        "seed": args.seed,
        "test": {},
        "source": "train_gnp_migcn.py",
        "method": args.method,
        "model": args.model,
        "dataset_key": args.dataset_key,
        "build_meta": meta,
    }
    for split_name, user_key, nb_key in SPLITS:
        metrics["test"][split_name] = evaluate_split(
            user_emb,
            item_emb,
            para,
            user_key,
            nb_key,
            args.topk,
            args.eval_batch_size,
            masked_items=split_masks[split_name],
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.DataFrame(
        [
            {"split": split, "metric": metric, "value": value}
            for split, values in metrics["test"].items()
            for metric, value in values.items()
        ]
    ).to_csv(out_dir / "metrics_long.csv", index=False)
    print(json.dumps(metrics["test"], indent=2), flush=True)
    print(f"Saved paper-faithful result to {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train paper-reimplementation GNP/MI-GCN baselines on revision splits.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_key", required=True)
    parser.add_argument("--model", required=True, choices=["mf", "lgn"])
    parser.add_argument("--method", required=True, choices=["gnp_paper_reimpl", "mi_gcn_paper_reimpl"])
    parser.add_argument("--out_method_name", default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--neg_ratio", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--hidden_dim", type=int, default=200)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--lambda_similarity", type=float, default=1.0)
    parser.add_argument("--lambda_distill", type=float, default=0.2)
    parser.add_argument("--pmi_neighbor_k", type=int, default=80)
    parser.add_argument(
        "--strict_related_policy",
        choices=["content_neighbor", "global", "zero"],
        default="content_neighbor",
        help="How to provide the PMI related-user view for strict-cold items with no observed support.",
    )
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--lgn_layers", type=int, default=2)
    parser.add_argument(
        "--save_embeddings",
        action="store_true",
        help="Save final_user_emb.npy and final_item_emb.npy beside final_metrics.json.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.root_path = Path(args.root)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.", flush=True)
        args.device = "cpu"

    set_seed(args.seed)
    seed_dir = find_seed_dir(args.root_path, args.dataset_key, args.model, args.seed)
    train_df = read_pairs(seed_dir / "warm_emb.csv")
    support_df = read_pairs(seed_dir / "warmup_support.csv")
    para = load_split(seed_dir)
    user0, item0, ckpt = load_base_embeddings(args.root_path, args.dataset_key, args.model, args.seed)
    if args.model == "lgn":
        user_emb, item_emb = propagate_lightgcn(user0, item0, train_df, args.lgn_layers)
    else:
        user_emb, item_emb = user0, item0
    item_content, content_path = load_item_content(args.root_path, args.dataset, item_emb.shape[0])

    train_items = np.asarray(sorted(train_df["item"].unique().tolist()), dtype=np.int64)
    user_pos = build_user_positive_sets(train_df)
    strict_items = np.asarray(para.get("strict_cold_item", para.get("cold_item", [])), dtype=np.int64)
    warmup_items = np.asarray(para.get("warmup_item", []), dtype=np.int64)
    target_items = np.asarray(sorted(set(strict_items.tolist()) | set(warmup_items.tolist())), dtype=np.int64)
    method = args.method
    out_method_name = args.out_method_name or method
    out_dir = (
        args.root_path
        / "experiments"
        / "revision_main"
        / args.dataset_key
        / args.model
        / out_method_name
        / f"seed_{args.seed}"
    )

    base_meta = {
        "paper_reimplementation": True,
        "official_code_available": False,
        "seed_dir": str(seed_dir),
        "checkpoint": str(ckpt),
        "content_path": str(content_path),
        "input_policy": "original_user_item_interactions_only",
        "output_method_name": out_method_name,
        "strict_target_items": int(len(strict_items)),
        "warmup_target_items": int(len(warmup_items)),
        "train_interactions": int(len(train_df)),
        "warmup_support_interactions": int(len(support_df)),
    }

    if method == "gnp_paper_reimpl":
        user_layers, item_layers, walk_meta = build_exact_walk_layers(user_emb, item_emb, train_df, args.layers)
        model = GNPItemColdStart(user_layers, item_layers, item_content, args.hidden_dim)
        history = train_loop(model, train_df, train_items, user_pos, args, train_kind="gnp")
        model.eval()
        with torch.no_grad():
            final_user, final_item = model.export_item_embeddings(target_items, args.eval_batch_size)
        meta = {
            **base_meta,
            "paper": "Graph Neural Patching for Cold-Start Recommendations",
            "implementation_notes": [
                "GWarmer uses exact expected uniform random-walk layer pooling instead of Monte-Carlo walk sampling.",
                "Item-side Patching Network is trained with cold-start dropout tau and MSE losses for W and P.",
                "Cold/warm-up target item embeddings are generated from zero placeholder plus item content.",
            ],
            "walk_meta": walk_meta,
            "epochs": args.epochs,
            "tau": args.tau,
            "hidden_dim": args.hidden_dim,
            "train_history_tail": history[-5:],
        }
    else:
        warm_related, grouped, user_deg, item_deg, pmi_meta = pmi_related_user_views(train_df, user_emb, item_emb.shape[0])
        warm_content = item_content[train_items]
        target_fallback = target_pmi_views_from_content(
            item_content=item_content,
            warm_items=train_items,
            warm_content=warm_content,
            warm_related_views=warm_related,
            target_items=target_items,
            neighbor_k=args.pmi_neighbor_k,
        )
        target_views = target_pmi_views_from_support(
            support_df=support_df,
            user_emb=user_emb,
            target_items=set(warmup_items.tolist()),
            fallback_views=target_fallback,
        )
        target_views = override_strict_related_views(
            target_views=target_views,
            strict_items=strict_items,
            warm_related=warm_related,
            train_items=train_items,
            policy=args.strict_related_policy,
        )
        target_related_arr = warm_related.copy()
        for item in target_items.tolist():
            target_related_arr[item] = target_views[int(item)]
        model = MIGCNItemColdStart(user_emb, item_emb, item_content, warm_related, args.hidden_dim)
        history = train_loop(model, train_df, train_items, user_pos, args, train_kind="mi_gcn")
        model.eval()
        with torch.no_grad():
            final_user, final_item = model.export_item_embeddings(target_related_arr, target_items, args.eval_batch_size)
        meta = {
            **base_meta,
            "paper": "Mutual Information Assisted Graph Convolution Network for Cold-Start Recommendation",
            "implementation_notes": [
                "PMI related-user view uses positive PMI over original warm user-item interactions.",
                "Strict-cold related-user view is inferred from content-nearest warm items and their PMI user views.",
                "Warm-up related-user view uses observed warm-up support interactions when present.",
                "Training uses relation BCE loss plus similarity-error MSE between content and PMI views.",
            ],
            "pmi_meta": pmi_meta,
            "pmi_neighbor_k": args.pmi_neighbor_k,
            "strict_related_policy": args.strict_related_policy,
            "lambda_similarity": args.lambda_similarity,
            "lambda_distill": args.lambda_distill,
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "train_history_tail": history[-5:],
        }

    evaluate_and_save(final_user, final_item, para, args, out_dir, meta)
    if args.save_embeddings:
        user_path = out_dir / "final_user_emb.npy"
        item_path = out_dir / "final_item_emb.npy"
        np.save(user_path, final_user.astype(np.float32, copy=False))
        np.save(item_path, final_item.astype(np.float32, copy=False))
        export_meta = {
            **meta,
            "final_user_emb": str(user_path.resolve()),
            "final_item_emb": str(item_path.resolve()),
            "user_emb_shape": list(final_user.shape),
            "item_emb_shape": list(final_item.shape),
        }
        (out_dir / "embedding_export_meta.json").write_text(
            json.dumps(export_meta, indent=2), encoding="utf-8"
        )
        print(f"Saved exported embeddings to {user_path} and {item_path}", flush=True)


if __name__ == "__main__":
    main()
