#!/usr/bin/env python
import argparse
import json
import math
import os
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


SPLITS = [
    ("strict_cold", "cold_test_user", "cold_test_user_nb"),
    ("warmup", "warmup_test_user", "warmup_test_user_nb"),
    ("warm", "warm_test_user", "warm_test_user_nb"),
    ("overall", "overall_test_user", "overall_test_user_nb"),
]


def combine_masks(*arrays):
    valid_arrays = [np.asarray(array, dtype=np.int64) for array in arrays if array is not None and len(array) > 0]
    if not valid_arrays:
        return None
    return np.unique(np.concatenate(valid_arrays, axis=0))


def use_group_candidate_eval():
    mode = os.environ.get("PROBLLM_EVAL_CANDIDATE_MODE", "full").strip().lower()
    return mode in {"group", "grouped", "split", "target"}


def use_coldrec_candidate_eval():
    mode = os.environ.get("PROBLLM_EVAL_CANDIDATE_MODE", "full").strip().lower()
    return mode in {"coldrec", "coldrec_item", "official", "official_cold"}


def read_pairs(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["user", "item"])
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=["user", "item"])
    return df[["user", "item"]].astype({"user": int, "item": int})


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def content_candidates(root: Path, dataset: str):
    explicit = os.environ.get("PROBLLM_ITEM_CONTENT_PATH")
    candidates = [Path(explicit)] if explicit else []
    variant = os.environ.get("PROBLLM_CONTENT_VARIANT", "").strip().lower()
    if dataset == "CiteULike":
        candidates.extend([
            root / "data" / dataset / "CiteULike_item_content.npy",
        ])
        return candidates
    if dataset == "ml-1m":
        if variant in {"clean_tfidf", "clean", "metadata_tfidf"}:
            candidates.append(root / "data" / dataset / "ml-1m_item_content_clean_tfidf.npy")
        candidates.extend([
            root / "data" / dataset / "ml-1m_item_content.npy",
        ])
        return candidates
    if dataset == "ml-1m_coldrec_item":
        keyed = root / "data" / dataset
        candidates.extend(
            [
                keyed / "ml-1m_coldrec_item_item_content.npy",
                keyed / "movielens_item_content.npy",
                root / "data" / "ml-1m" / "ml-1m_item_content.npy",
            ]
        )
        return candidates
    if dataset.startswith("amazon23_"):
        candidates.append(root / "data" / dataset / f"{dataset}_item_content.npy")
        return candidates
    raise ValueError(f"Unsupported dataset: {dataset}")


def align_ml1m_content(root: Path, content: np.ndarray, item_num: int):
    if content.shape[0] == item_num:
        return content
    filtered_meta_path = root / "data" / "ml-1m" / "raw-data.csv"
    configured = os.environ.get("PROBLLM_ML1M_FULL_META", "").strip()
    if not configured:
        return None
    full_meta_path = Path(configured)
    if not filtered_meta_path.exists() or not full_meta_path.exists():
        return None
    filtered_meta = pd.read_csv(filtered_meta_path)
    full_meta = pd.read_csv(full_meta_path).rename(columns={"Title": "title", "Genres": "genres"})
    if len(filtered_meta) != item_num or len(full_meta) != content.shape[0]:
        return None
    key_to_row = {
        (str(row.title), str(row.genres)): idx
        for idx, row in full_meta[["title", "genres"]].iterrows()
    }
    rows = []
    for row in filtered_meta[["title", "genres"]].itertuples(index=False):
        key = (str(row.title), str(row.genres))
        if key not in key_to_row:
            return None
        rows.append(key_to_row[key])
    aligned = content[np.asarray(rows, dtype=np.int64)]
    return aligned if aligned.shape[0] == item_num else None


def load_item_content(root: Path, dataset: str, item_num: int, normalize: bool = True):
    for path in content_candidates(root, dataset):
        if not path.exists():
            continue
        content = np.load(path).astype(np.float32)
        if content.ndim != 2:
            continue
        aligned = content if content.shape[0] == item_num else None
        if aligned is None and dataset == "ml-1m":
            aligned = align_ml1m_content(root, content, item_num)
        if aligned is None and content.shape[0] > item_num:
            aligned = content[:item_num]
        if aligned is not None and aligned.shape[0] == item_num:
            if normalize:
                aligned = l2_normalize(aligned)
            return aligned.astype(np.float32), path
    raise FileNotFoundError(f"No aligned item content found for {dataset}, item_num={item_num}")


def default_warm_method(dataset_key: str, model: str):
    configured = os.environ.get("UNIFIED_REC_WARM_METHOD", "").strip()
    if configured:
        return configured
    return "warm_only_mf_fix" if dataset_key == "CiteULike_item" and model == "mf" else "warm_only"


def checkpoint_path(root: Path, dataset_key: str, model: str, seed: int, warm_method=None):
    if warm_method:
        candidates = [
            root / "code" / "checkpoints" / f"{model}-revision_{dataset_key}_{model}_{warm_method}_seed{seed}.pth.tar",
        ]
    else:
        candidates = [
            root / "code" / "checkpoints" / f"{model}-revision_{dataset_key}_{model}_{default_warm_method(dataset_key, model)}_seed{seed}.pth.tar",
            root / "code" / "checkpoints" / f"{model}-revision_{dataset_key}_{model}_warm_only_seed{seed}.pth.tar",
            root / "code" / "checkpoints" / f"{model}-revision_{dataset_key}_{model}_warm_only_mf_fix_seed{seed}.pth.tar",
        ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing warm-only checkpoint for {dataset_key} {model} seed={seed}")


def load_base_embeddings(root: Path, dataset_key: str, model: str, seed: int, warm_method=None):
    path = checkpoint_path(root, dataset_key, model, seed, warm_method)
    state = torch.load(path, map_location="cpu")
    user0 = state["embedding_user.weight"].detach().cpu().float().numpy()
    item0 = state["embedding_item.weight"].detach().cpu().float().numpy()
    return user0, item0, path


def propagate_lightgcn(user0: np.ndarray, item0: np.ndarray, train_df: pd.DataFrame, n_layers: int):
    if n_layers <= 0:
        return user0, item0
    n_user, dim = user0.shape
    n_item = item0.shape[0]
    rows = train_df["user"].to_numpy(dtype=np.int64)
    cols = train_df["item"].to_numpy(dtype=np.int64)
    data = np.ones(len(train_df), dtype=np.float32)
    r = sp.csr_matrix((data, (rows, cols)), shape=(n_user, n_item), dtype=np.float32)
    upper = sp.hstack([sp.csr_matrix((n_user, n_user), dtype=np.float32), r], format="csr")
    lower = sp.hstack([r.T, sp.csr_matrix((n_item, n_item), dtype=np.float32)], format="csr")
    adj = sp.vstack([upper, lower], format="csr")
    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg_inv = np.zeros_like(deg, dtype=np.float32)
    nz = deg > 0
    deg_inv[nz] = np.power(deg[nz], -0.5)
    norm_adj = sp.diags(deg_inv).dot(adj).dot(sp.diags(deg_inv)).tocsr()

    all_emb = np.vstack([user0, item0]).astype(np.float32)
    embs = [all_emb]
    for _ in range(n_layers):
        all_emb = norm_adj.dot(all_emb)
        embs.append(all_emb)
    final = np.mean(np.stack(embs, axis=0), axis=0)
    return final[:n_user], final[n_user:]


def train_users_by_item(train_df: pd.DataFrame):
    grouped = defaultdict(list)
    for user, item in train_df[["user", "item"]].itertuples(index=False):
        grouped[int(item)].append(int(user))
    return grouped


def weighted_content_neighbor_embeddings(
    item_content: np.ndarray,
    item_emb: np.ndarray,
    source_items: np.ndarray,
    target_items: np.ndarray,
    neighbor_k: int,
):
    if len(target_items) == 0:
        return {}
    source_content = item_content[source_items]
    source_emb = item_emb[source_items]
    target_norm = float(np.mean(np.linalg.norm(source_emb, axis=1))) if len(source_emb) else 1.0
    out = {}
    batch_size = 128
    take = min(neighbor_k, len(source_items))
    for start in range(0, len(target_items), batch_size):
        batch = target_items[start : start + batch_size]
        sim = item_content[batch] @ source_content.T
        pos = np.argpartition(-sim, np.arange(take), axis=1)[:, :take]
        for row_idx, item in enumerate(batch.tolist()):
            local = pos[row_idx]
            local = local[np.argsort(-sim[row_idx, local])]
            weights = np.maximum(sim[row_idx, local], 0.0).astype(np.float32)
            if float(weights.sum()) <= 0:
                weights = np.ones_like(weights, dtype=np.float32)
            weights = weights / np.maximum(float(weights.sum()), 1e-12)
            emb = weights @ source_emb[local]
            norm = float(np.linalg.norm(emb))
            if norm > 1e-12:
                emb = emb / norm * target_norm
            out[int(item)] = emb.astype(np.float32)
    return out


def support_user_embedding(users_by_item, user_emb, item_emb):
    item_norm = float(np.mean(np.linalg.norm(item_emb, axis=1)))
    global_item = np.mean(item_emb, axis=0).astype(np.float32)
    global_norm = float(np.linalg.norm(global_item))
    if global_norm > 1e-12:
        global_item = global_item / global_norm * item_norm

    out = {}
    for item, users in users_by_item.items():
        if not users:
            continue
        emb = np.mean(user_emb[np.asarray(users, dtype=np.int64)], axis=0)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-12:
            emb = emb / norm * item_norm
        out[int(item)] = emb.astype(np.float32)
    return out, global_item


def build_user_content_profiles(train_df: pd.DataFrame, item_content: np.ndarray, n_user: int):
    dim = item_content.shape[1]
    profiles = np.zeros((n_user, dim), dtype=np.float32)
    counts = np.zeros(n_user, dtype=np.float32)
    for user, item in train_df[["user", "item"]].itertuples(index=False):
        profiles[int(user)] += item_content[int(item)]
        counts[int(user)] += 1.0
    valid = counts > 0
    profiles[valid] /= counts[valid, None]
    profiles = l2_normalize(profiles)
    return profiles, np.where(valid)[0].astype(np.int64)


def user_profile_neighbor_embeddings(
    item_content: np.ndarray,
    user_emb: np.ndarray,
    train_df: pd.DataFrame,
    target_items: np.ndarray,
    neighbor_k: int,
    item_norm: float,
):
    if len(target_items) == 0:
        return {}

    user_profiles, valid_users = build_user_content_profiles(train_df, item_content, user_emb.shape[0])
    if len(valid_users) == 0:
        return {}

    valid_profiles = user_profiles[valid_users]
    take = min(neighbor_k, len(valid_users))
    out = {}
    batch_size = 128
    for start in range(0, len(target_items), batch_size):
        batch = target_items[start : start + batch_size]
        sim = item_content[batch] @ valid_profiles.T
        pos = np.argpartition(-sim, np.arange(take), axis=1)[:, :take]
        for row_idx, item in enumerate(batch.tolist()):
            local = pos[row_idx]
            local = local[np.argsort(-sim[row_idx, local])]
            users = valid_users[local]
            weights = np.maximum(sim[row_idx, local], 0.0).astype(np.float32)
            if float(weights.sum()) <= 0:
                weights = np.ones_like(weights, dtype=np.float32)
            weights = weights / np.maximum(float(weights.sum()), 1e-12)
            emb = weights @ user_emb[users]
            norm = float(np.linalg.norm(emb))
            if norm > 1e-12:
                emb = emb / norm * item_norm
            out[int(item)] = emb.astype(np.float32)
    return out


def blend_embeddings(first: np.ndarray, second: np.ndarray, target_norm: float):
    emb = 0.5 * first + 0.5 * second
    norm = float(np.linalg.norm(emb))
    if norm > 1e-12:
        emb = emb / norm * target_norm
    return emb.astype(np.float32)


def global_with_seeded_jitter(item: int, global_item: np.ndarray, target_norm: float, seed: int):
    # UCC has no observable support for strict-cold items in the original-only setting.
    # Add tiny deterministic jitter only to avoid top-k tie artifacts; it carries no interaction signal.
    rng = np.random.default_rng(seed * 1000003 + int(item))
    jitter = rng.normal(0.0, 1.0, size=global_item.shape).astype(np.float32)
    jitter_norm = float(np.linalg.norm(jitter))
    if jitter_norm > 1e-12:
        jitter = jitter / jitter_norm
    emb = global_item + 1e-3 * target_norm * jitter
    norm = float(np.linalg.norm(emb))
    if norm > 1e-12:
        emb = emb / norm * target_norm
    return emb.astype(np.float32)


def build_method_item_embeddings(args, seed_dir: Path, user_emb: np.ndarray, item_emb: np.ndarray):
    train_df = read_pairs(seed_dir / "warm_emb.csv")
    users_by_item = train_users_by_item(train_df)
    train_items = np.asarray(sorted(users_by_item.keys()), dtype=np.int64)
    if len(train_items) == 0:
        raise ValueError(f"No training items under {seed_dir}")

    with (seed_dir / "convert_dict.pkl").open("rb") as f:
        para = pickle.load(f)
    strict_items = np.asarray(para.get("strict_cold_item", para.get("cold_item", [])), dtype=np.int64)
    warmup_items = np.asarray(para.get("warmup_item", []), dtype=np.int64)
    target_items = np.asarray(sorted(set(strict_items.tolist()) | set(warmup_items.tolist())), dtype=np.int64)

    new_item_emb = item_emb.copy()
    support_emb, global_item = support_user_embedding(users_by_item, user_emb, item_emb)
    content_path = None
    content_emb = {}
    item_norm = float(np.mean(np.linalg.norm(item_emb, axis=1)))

    if args.method in {"gnp", "mi_gcn"}:
        item_content, content_path = load_item_content(args.root_path, args.dataset, item_emb.shape[0])
        if args.method in {"gnp", "mi_gcn"}:
            content_emb = weighted_content_neighbor_embeddings(
                item_content=item_content,
                item_emb=item_emb,
                source_items=train_items,
                target_items=target_items,
                neighbor_k=args.neighbor_k,
            )

    for item in target_items.tolist():
        if args.method == "gnp":
            if item in content_emb:
                new_item_emb[item] = content_emb[item]
        elif args.method == "ucc":
            s_emb = support_emb.get(item)
            if s_emb is not None:
                new_item_emb[item] = s_emb
            else:
                new_item_emb[item] = global_with_seeded_jitter(item, global_item, item_norm, args.seed)
        elif args.method == "mi_gcn":
            c_emb = content_emb.get(item)
            t_emb = support_emb.get(item)
            if c_emb is not None and t_emb is not None:
                new_item_emb[item] = 0.5 * c_emb + 0.5 * t_emb
            elif c_emb is not None:
                new_item_emb[item] = c_emb
            elif t_emb is not None:
                new_item_emb[item] = t_emb
            else:
                new_item_emb[item] = global_item
        else:
            raise ValueError(f"Unsupported method: {args.method}")

    meta = {
        "strict_target_items": int(len(strict_items)),
        "warmup_target_items": int(len(warmup_items)),
        "train_items": int(len(train_items)),
        "content_path": str(content_path) if content_path else None,
        "neighbor_k": args.neighbor_k,
        "ucc_profile_items": 0,
        "ucc_strict_fallback": "global_embedding_with_seeded_tie_break_jitter",
        "input_policy": "original_user_item_interactions_only",
        "no_pseudo_interactions_added_to_training_graph": True,
    }
    return new_item_emb.astype(np.float32), para, meta


def dcg_at_k(ranked_items, ground_truth):
    score = 0.0
    for rank, item in enumerate(ranked_items, start=1):
        if int(item) in ground_truth:
            score += 1.0 / math.log2(rank + 1)
    return score


def _evaluate_split_numpy(user_emb, item_emb, para, user_key, nb_key, topk, batch_size, masked_items=None):
    users = np.asarray(para.get(user_key, []), dtype=np.int64)
    if len(users) == 0:
        return {"precision@20": 0.0, "recall@20": 0.0, "ndcg@20": 0.0}
    gt_nb = para[nb_key]
    pos_nb = para["pos_user_nb"]
    masked_items = np.asarray(masked_items, dtype=np.int64) if masked_items is not None else None
    recalls = []
    precisions = []
    ndcgs = []

    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        scores = user_emb[batch_users] @ item_emb.T
        for row_idx, user in enumerate(batch_users.tolist()):
            gt = set(int(x) for x in gt_nb[user])
            if not gt:
                continue
            exclude = set(int(x) for x in pos_nb[user]) - gt
            if exclude:
                scores[row_idx, list(exclude)] = -1e10
        if masked_items is not None and len(masked_items) > 0:
            scores[:, masked_items] = -1e10
        kth = min(topk, scores.shape[1] - 1)
        top_idx = np.argpartition(-scores, kth=np.arange(topk), axis=1)[:, :topk]
        top_scores = np.take_along_axis(scores, top_idx, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top_idx = np.take_along_axis(top_idx, order, axis=1)
        for row_idx, user in enumerate(batch_users.tolist()):
            gt = set(int(x) for x in gt_nb[user])
            if not gt:
                continue
            ranked = top_idx[row_idx].tolist()
            hits = sum(1 for item in ranked if int(item) in gt)
            precisions.append(hits / float(topk))
            recalls.append(hits / float(len(gt)))
            ideal_len = min(len(gt), topk)
            ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_len + 1))
            ndcgs.append(dcg_at_k(ranked, gt) / ideal if ideal > 0 else 0.0)

    return {
        "precision@20": float(np.mean(precisions)) if precisions else 0.0,
        "recall@20": float(np.mean(recalls)) if recalls else 0.0,
        "ndcg@20": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def _torch_eval_device():
    requested = os.environ.get("PROBLLM_EVAL_DEVICE", "").strip()
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PROBLLM_EVAL_DEVICE requests CUDA but CUDA is unavailable.")
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _as_float_tensor(array, device):
    if torch.is_tensor(array):
        return array.detach().to(device=device, dtype=torch.float32)
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device=device, non_blocking=True)


def _evaluate_split_torch(user_emb, item_emb, para, user_key, nb_key, topk, batch_size, masked_items=None):
    users = np.asarray(para.get(user_key, []), dtype=np.int64)
    if len(users) == 0:
        return {"precision@20": 0.0, "recall@20": 0.0, "ndcg@20": 0.0}

    gt_nb = para[nb_key]
    pos_nb = para["pos_user_nb"]
    masked_items = np.asarray(masked_items, dtype=np.int64) if masked_items is not None else None
    device = _torch_eval_device()
    item_t = _as_float_tensor(item_emb, device)
    masked_items_t = None
    if masked_items is not None and len(masked_items) > 0:
        masked_items_t = torch.as_tensor(masked_items, dtype=torch.long, device=device)

    recalls = []
    precisions = []
    ndcgs = []
    k = min(int(topk), int(item_t.shape[0]))

    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            batch_users = users[start : start + batch_size]
            user_t = _as_float_tensor(user_emb[batch_users], device)
            scores = user_t @ item_t.T
            for row_idx, user in enumerate(batch_users.tolist()):
                gt = set(int(x) for x in gt_nb[user])
                if not gt:
                    continue
                exclude = set(int(x) for x in pos_nb[user]) - gt
                if exclude:
                    exclude_t = torch.as_tensor(list(exclude), dtype=torch.long, device=device)
                    scores[row_idx, exclude_t] = -1e10
            if masked_items_t is not None:
                scores.index_fill_(1, masked_items_t, -1e10)

            top_idx = torch.topk(scores, k=k, dim=1, largest=True, sorted=True).indices.cpu().numpy()
            for row_idx, user in enumerate(batch_users.tolist()):
                gt = set(int(x) for x in gt_nb[user])
                if not gt:
                    continue
                ranked = top_idx[row_idx].tolist()
                hits = sum(1 for item in ranked if int(item) in gt)
                precisions.append(hits / float(topk))
                recalls.append(hits / float(len(gt)))
                ideal_len = min(len(gt), topk)
                ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_len + 1))
                ndcgs.append(dcg_at_k(ranked, gt) / ideal if ideal > 0 else 0.0)

    return {
        "precision@20": float(np.mean(precisions)) if precisions else 0.0,
        "recall@20": float(np.mean(recalls)) if recalls else 0.0,
        "ndcg@20": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def evaluate_split(user_emb, item_emb, para, user_key, nb_key, topk, batch_size, masked_items=None):
    backend = os.environ.get("PROBLLM_EVAL_BACKEND", "torch").strip().lower()
    if backend in {"numpy", "np", "cpu"}:
        return _evaluate_split_numpy(user_emb, item_emb, para, user_key, nb_key, topk, batch_size, masked_items)
    if backend not in {"torch", "cuda", "gpu", "torch_cuda"}:
        raise ValueError(f"Unsupported PROBLLM_EVAL_BACKEND={backend!r}")
    return _evaluate_split_torch(user_emb, item_emb, para, user_key, nb_key, topk, batch_size, masked_items)


def main():
    parser = argparse.ArgumentParser(description="Evaluate GNP/UCC/MI-GCN-style baselines without injecting pseudo interactions.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_key", required=True)
    parser.add_argument("--model", required=True, choices=["mf", "lgn"])
    parser.add_argument("--method", required=True, choices=["gnp", "ucc", "mi_gcn"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--neighbor_k", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lgn_layers", type=int, default=2)
    parser.add_argument("--out_method_suffix", default="original_only")
    parser.add_argument("--warm_method", default=None)
    parser.add_argument("--checkpoint", default=None, help="Optional explicit warm/backbone checkpoint.")
    parser.add_argument(
        "--save_embeddings",
        action="store_true",
        help="Save the final user/item embeddings used for evaluation into the output directory.",
    )
    args = parser.parse_args()
    args.root_path = Path(args.root)
    warm_method = args.warm_method or default_warm_method(args.dataset_key, args.model)

    seed_dir = args.root_path / "experiments" / "revision_main" / args.dataset_key / args.model / warm_method / f"seed_{args.seed}"
    if not seed_dir.exists():
        raise FileNotFoundError(seed_dir)

    train_df = read_pairs(seed_dir / "warm_emb.csv")
    if args.checkpoint:
        ckpt = Path(args.checkpoint).resolve()
        state = torch.load(ckpt, map_location="cpu")
        user0 = state["embedding_user.weight"].detach().cpu().float().numpy()
        item0 = state["embedding_item.weight"].detach().cpu().float().numpy()
    else:
        user0, item0, ckpt = load_base_embeddings(args.root_path, args.dataset_key, args.model, args.seed, warm_method)
    if args.model == "lgn":
        user_emb, item_emb = propagate_lightgcn(user0, item0, train_df, args.lgn_layers)
    else:
        user_emb, item_emb = user0, item0

    item_emb, para, build_meta = build_method_item_embeddings(args, seed_dir, user_emb, item_emb)
    warm_item = para.get("warm_item", np.array([], dtype=np.int32))
    strict_cold_item = para.get("strict_cold_item", para.get("cold_item", np.array([], dtype=np.int32)))
    warmup_item = para.get("warmup_item", np.array([], dtype=np.int32))
    if use_coldrec_candidate_eval():
        split_masks = {
            "strict_cold": combine_masks(warm_item),
            "warmup": combine_masks(warm_item),
            "warm": combine_masks(strict_cold_item, warmup_item),
            "overall": None,
        }
    elif use_group_candidate_eval():
        split_masks = {
            "strict_cold": combine_masks(warm_item, warmup_item),
            "warmup": combine_masks(warm_item, strict_cold_item),
            "warm": combine_masks(strict_cold_item, warmup_item),
            "overall": None,
        }
    else:
        split_masks = {"strict_cold": None, "warmup": None, "warm": None, "overall": None}
    mode = os.environ.get("PROBLLM_EVAL_CANDIDATE_MODE", "full").strip().lower()
    build_meta["eval_candidate_mode"] = mode
    metrics = {
        "seed": args.seed,
        "test": {},
        "source": "evaluate_graph_baselines_original_only.py",
        "method": args.method,
        "model": args.model,
        "dataset_key": args.dataset_key,
        "warm_method": warm_method,
        "checkpoint": str(ckpt),
        "build_meta": build_meta,
    }
    for split_name, user_key, nb_key in SPLITS:
        metrics["test"][split_name] = evaluate_split(
            user_emb,
            item_emb,
            para,
            user_key,
            nb_key,
            args.topk,
            args.batch_size,
            masked_items=split_masks[split_name],
        )

    out_method = f"{args.method}_{args.out_method_suffix}"
    out_dir = args.root_path / "experiments" / "revision_main" / args.dataset_key / args.model / out_method / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_embeddings:
        user_emb_path = out_dir / "final_user_emb.npy"
        item_emb_path = out_dir / "final_item_emb.npy"
        np.save(user_emb_path, np.asarray(user_emb, dtype=np.float32))
        np.save(item_emb_path, np.asarray(item_emb, dtype=np.float32))
        embedding_meta = {
            "source": "evaluate_graph_baselines_original_only.py",
            "method": args.method,
            "model": args.model,
            "dataset_key": args.dataset_key,
            "seed": args.seed,
            "warm_method": warm_method,
            "checkpoint": str(ckpt),
            "user_emb": str(user_emb_path),
            "item_emb": str(item_emb_path),
            "user_emb_shape": list(user_emb.shape),
            "item_emb_shape": list(item_emb.shape),
            "build_meta": build_meta,
        }
        (out_dir / "embedding_export_meta.json").write_text(
            json.dumps(embedding_meta, indent=2), encoding="utf-8"
        )
        metrics["embedding_export"] = embedding_meta
    (out_dir / "final_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "build_meta.json").write_text(json.dumps(build_meta, indent=2), encoding="utf-8")
    pd.DataFrame(
        [
            {"split": split, "metric": metric, "value": value}
            for split, values in metrics["test"].items()
            for metric, value in values.items()
        ]
    ).to_csv(out_dir / "metrics_long.csv", index=False)
    print(json.dumps(metrics["test"], indent=2))
    print(f"Saved corrected original-only result to {out_dir}")


if __name__ == "__main__":
    main()
