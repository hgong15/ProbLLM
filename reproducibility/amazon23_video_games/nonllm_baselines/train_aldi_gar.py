#!/usr/bin/env python
import argparse
import json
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


def bpr_loss(user_emb, pos_item_emb, neg_item_emb):
    pos_score = torch.mul(user_emb, pos_item_emb).sum(dim=1)
    neg_score = torch.mul(user_emb, neg_item_emb).sum(dim=1)
    loss = -torch.log(1e-5 + torch.sigmoid(pos_score - neg_score))
    return torch.mean(loss)


def mse_loss(real_item_emb, item_content_emb):
    return F.mse_loss(real_item_emb, item_content_emb)


def l2_reg_loss(reg, *args):
    emb_loss = 0.0
    for emb in args:
        emb_loss = emb_loss + torch.norm(emb, p=2) / emb.shape[0]
    return emb_loss * reg


def seed_dir_candidates(root: Path, dataset_key: str, model: str, seed: int):
    base = root / "experiments" / "revision_main" / dataset_key / model
    names = []
    configured = os.environ.get("UNIFIED_REC_WARM_METHOD", "").strip()
    if configured:
        names.append(configured)
    if dataset_key.startswith("amazon23_"):
        names.append("warm_only_amazon23_temporal_e60_bs128")
    if dataset_key == "CiteULike_item" and model == "mf":
        names.append("warm_only_mf_fix")
    names.append("warm_only")
    return [base / name / f"seed_{seed}" for name in dict.fromkeys(names)]


def find_seed_dir(root: Path, dataset_key: str, model: str, seed: int):
    for path in seed_dir_candidates(root, dataset_key, model, seed):
        if path.exists():
            return path
    raise FileNotFoundError(f"No warm-only seed dir found for {dataset_key} {model} seed={seed}")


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


class DenseBatchFCTanh(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.model(x)


class ALDIColdRec(nn.Module):
    def __init__(self, user_emb, item_emb, item_content):
        super().__init__()
        self.register_buffer("user_emb", torch.as_tensor(user_emb, dtype=torch.float32))
        self.register_buffer("item_emb", torch.as_tensor(item_emb, dtype=torch.float32))
        self.register_buffer("item_content", torch.as_tensor(item_content, dtype=torch.float32))
        latent_size = item_emb.shape[1]
        self.user_emb_mapper = DenseBatchFCTanh(latent_size, 2 * latent_size, latent_size)
        self.item_emb_mapper = DenseBatchFCTanh(item_content.shape[1], 2 * latent_size, latent_size)

    def generated_items(self, item_ids):
        return self.item_emb_mapper(self.item_content[item_ids])

    def forward(self, users, pos_items, neg_items, args):
        user_emb = self.user_emb[users]
        pos_item_emb = self.item_emb[pos_items]
        neg_item_emb = self.item_emb[neg_items]
        gen_pos_item_emb = self.generated_items(pos_items)
        gen_neg_item_emb = self.generated_items(neg_items)

        basic_loss = bpr_loss(user_emb, gen_pos_item_emb, gen_neg_item_emb)
        teacher_pos_score = torch.mul(user_emb, pos_item_emb).sum(dim=1)
        teacher_neg_score = torch.mul(user_emb, neg_item_emb).sum(dim=1)
        teacher_rank_distance = teacher_pos_score - teacher_neg_score
        student_pos_score = torch.mul(user_emb, gen_pos_item_emb).sum(dim=1)
        student_neg_score = torch.mul(user_emb, gen_neg_item_emb).sum(dim=1)
        student_rank_distance = student_pos_score - student_neg_score

        rating_dist_loss = args.gamma * torch.mean(
            torch.sqrt((teacher_pos_score - student_pos_score) ** 2 + (teacher_neg_score - student_neg_score) ** 2)
        )
        ranking_dist_loss = args.alpha * torch.mean(
            F.binary_cross_entropy_with_logits(student_rank_distance, torch.sigmoid(teacher_rank_distance))
        )

        student_ii_logit = (gen_pos_item_emb * gen_pos_item_emb).sum(dim=1)
        student_ij_logit = (gen_pos_item_emb.matmul(gen_neg_item_emb.t())).mean(dim=1)
        student_iden_distance = student_ii_logit - student_ij_logit
        teacher_ii_logit = (pos_item_emb * pos_item_emb).sum(dim=1)
        teacher_ij_logit = (pos_item_emb.matmul(neg_item_emb.t())).mean(dim=1)
        teacher_iden_distance = teacher_ii_logit - teacher_ij_logit
        iden_dist_loss = args.beta * torch.mean(
            F.binary_cross_entropy_with_logits(student_iden_distance, torch.sigmoid(teacher_iden_distance))
        )

        sig1 = torch.sigmoid(teacher_pos_score)
        sig2 = torch.sigmoid(student_pos_score)
        sig3 = torch.sigmoid(teacher_neg_score)
        sig4 = torch.sigmoid(student_neg_score)
        uncert_loss = args.lambda_uncert * torch.mean(
            torch.abs(sig1 * (1 - sig1) - sig2 * (1 - sig2))
            + torch.abs(sig3 * (1 - sig3) - sig4 * (1 - sig4))
        )
        reg_loss = l2_reg_loss(args.reg, gen_pos_item_emb, gen_neg_item_emb)
        loss = basic_loss + rating_dist_loss + ranking_dist_loss + iden_dist_loss + uncert_loss + reg_loss
        return loss, {
            "basic": basic_loss.detach(),
            "rating": rating_dist_loss.detach(),
            "ranking": ranking_dist_loss.detach(),
            "identity": iden_dist_loss.detach(),
            "uncertainty": uncert_loss.detach(),
            "reg": reg_loss.detach(),
        }

    @torch.no_grad()
    def export_embeddings(self, target_items, batch_size):
        user = self.user_emb
        item = self.item_emb.clone()
        targets = torch.as_tensor(target_items, dtype=torch.long, device=item.device)
        for start in range(0, len(targets), batch_size):
            batch = targets[start : start + batch_size]
            item[batch] = self.generated_items(batch)
        return user.cpu().numpy().astype(np.float32), item.cpu().numpy().astype(np.float32)


class GARColdRec(nn.Module):
    def __init__(self, user_emb, item_emb, item_content):
        super().__init__()
        self.user_emb = nn.Parameter(torch.as_tensor(user_emb, dtype=torch.float32))
        self.item_emb = nn.Parameter(torch.as_tensor(item_emb, dtype=torch.float32))
        self.register_buffer("item_content", torch.as_tensor(item_content, dtype=torch.float32))
        latent_size = item_emb.shape[1]
        self.generator = nn.Sequential(
            nn.Linear(item_content.shape[1], 2 * latent_size),
            nn.Tanh(),
            nn.Linear(2 * latent_size, latent_size),
            nn.Tanh(),
        )

    def generate_item_emb(self, item_ids):
        return self.generator(self.item_content[item_ids])

    def forward(self, users, pos_items, neg_items, args):
        user_rec_emb = self.user_emb[users]
        pos_rec_emb = self.item_emb[pos_items]
        neg_rec_emb = self.item_emb[neg_items]
        gen_rec_emb = self.generate_item_emb(pos_items)
        gen_loss = (1 - args.alpha) * bpr_loss(user_rec_emb, gen_rec_emb, pos_rec_emb) + args.alpha * mse_loss(
            pos_rec_emb, gen_rec_emb
        )
        rec_loss = (1 - args.beta) * bpr_loss(user_rec_emb, pos_rec_emb, gen_rec_emb) + args.beta * bpr_loss(
            user_rec_emb, pos_rec_emb, neg_rec_emb
        )
        reg_loss = l2_reg_loss(args.reg, user_rec_emb, pos_rec_emb, neg_rec_emb, gen_rec_emb)
        loss = gen_loss + rec_loss + reg_loss
        return loss, {"gen": gen_loss.detach(), "rec": rec_loss.detach(), "reg": reg_loss.detach()}

    @torch.no_grad()
    def export_embeddings(self, target_items, batch_size):
        user = self.user_emb
        item = self.item_emb.clone()
        targets = torch.as_tensor(target_items, dtype=torch.long, device=item.device)
        for start in range(0, len(targets), batch_size):
            batch = targets[start : start + batch_size]
            item[batch] = self.generate_item_emb(batch)
        return user.cpu().numpy().astype(np.float32), item.cpu().numpy().astype(np.float32)


def train_loop(model, train_df, candidate_items, user_pos, args):
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    users_np = train_df["user"].to_numpy(dtype=np.int64)
    items_np = train_df["item"].to_numpy(dtype=np.int64)
    n_pos = len(users_np)
    history = []
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(n_pos)
        totals = defaultdict(float)
        steps = 0
        model.train()
        for start in range(0, n_pos, args.batch_size):
            pos_idx = order[start : start + args.batch_size]
            pos_users = users_np[pos_idx]
            pos_items = items_np[pos_idx]
            neg_items = sample_negative_items(pos_users, candidate_items, user_pos, rng)
            users = torch.as_tensor(pos_users, dtype=torch.long, device=device)
            pos = torch.as_tensor(pos_items, dtype=torch.long, device=device)
            neg = torch.as_tensor(neg_items, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss, aux = model(users, pos, neg, args)
            loss.backward()
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            for key, value in aux.items():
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
        "source": "train_aldi_gar.py",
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
    print(f"Saved ColdRec reimplementation result to {out_dir}", flush=True)


def save_exported_embeddings(user_emb, item_emb, out_dir: Path, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    user_path = out_dir / "final_user_emb.npy"
    item_path = out_dir / "final_item_emb.npy"
    np.save(user_path, user_emb.astype(np.float32, copy=False))
    np.save(item_path, item_emb.astype(np.float32, copy=False))
    export_meta = dict(meta)
    export_meta.update(
        {
            "final_user_emb": str(user_path.resolve()),
            "final_item_emb": str(item_path.resolve()),
            "user_emb_shape": list(user_emb.shape),
            "item_emb_shape": list(item_emb.shape),
        }
    )
    (out_dir / "embedding_export_meta.json").write_text(
        json.dumps(export_meta, indent=2), encoding="utf-8"
    )
    print(f"Saved exported embeddings to {user_path} and {item_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run ColdRec ALDI/GAR method logic in ProbLLM original-id space.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_key", required=True)
    parser.add_argument("--model", required=True, choices=["mf", "lgn"])
    parser.add_argument("--method", required=True, choices=["aldi_coldrec_reimpl", "gar_coldrec_reimpl"])
    parser.add_argument("--out_method_name", default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--reg", type=float, default=0.0001)
    parser.add_argument("--emb_size", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=0.2)
    parser.add_argument("--lambda_uncert", type=float, default=0.0)
    parser.add_argument("--freq_coef_M", type=float, default=4.0)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--lgn_layers", type=int, default=2)
    parser.add_argument("--negative_candidates", choices=["train_items", "all_items"], default="train_items")
    parser.add_argument(
        "--save_embeddings",
        action="store_true",
        help="Save final_user_emb.npy and final_item_emb.npy beside final_metrics.json.",
    )
    parser.add_argument(
        "--target_item_policy",
        choices=["strict_and_warmup", "strict_only", "warmup_only"],
        default="strict_and_warmup",
        help="Which item groups receive generated cold-start embeddings at export/evaluation time.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.", flush=True)
        args.device = "cpu"
    if args.method == "aldi_coldrec_reimpl":
        args.alpha = 2.0 if args.alpha is None else args.alpha
        args.beta = 0.5 if args.beta is None else args.beta
    else:
        args.alpha = 0.05 if args.alpha is None else args.alpha
        args.beta = 0.1 if args.beta is None else args.beta

    set_seed(args.seed)
    root = Path(args.root)
    seed_dir = find_seed_dir(root, args.dataset_key, args.model, args.seed)
    train_df = read_pairs(seed_dir / "warm_emb.csv")
    with (seed_dir / "convert_dict.pkl").open("rb") as f:
        para = pickle.load(f)
    user0, item0, ckpt = load_base_embeddings(root, args.dataset_key, args.model, args.seed)
    if args.model == "lgn":
        user_emb, item_emb = propagate_lightgcn(user0, item0, train_df, args.lgn_layers)
    else:
        user_emb, item_emb = user0, item0
    item_content, content_path = load_item_content(root, args.dataset, item_emb.shape[0], normalize=False)
    strict_items = np.asarray(para.get("strict_cold_item", para.get("cold_item", [])), dtype=np.int64)
    warmup_items = np.asarray(para.get("warmup_item", []), dtype=np.int64)
    if args.target_item_policy == "strict_only":
        target_items = strict_items
    elif args.target_item_policy == "warmup_only":
        target_items = warmup_items
    else:
        target_items = np.asarray(sorted(set(strict_items.tolist()) | set(warmup_items.tolist())), dtype=np.int64)
    train_items = np.asarray(sorted(train_df["item"].unique().tolist()), dtype=np.int64)
    if args.negative_candidates == "train_items":
        candidate_items = train_items
    else:
        candidate_items = np.arange(item_emb.shape[0], dtype=np.int64)
    user_pos = build_user_positive_sets(train_df)

    if args.method == "aldi_coldrec_reimpl":
        method_model = ALDIColdRec(user_emb, item_emb, item_content)
        paper_method = "ColdRec model/ALDI.py logic"
    else:
        method_model = GARColdRec(user_emb, item_emb, item_content)
        paper_method = "ColdRec model/GAR.py logic"
    history = train_loop(method_model, train_df, candidate_items, user_pos, args)
    method_model.eval()
    final_user, final_item = method_model.export_embeddings(target_items, args.eval_batch_size)

    out_method_name = args.out_method_name or args.method
    out_dir = root / "experiments" / "revision_main" / args.dataset_key / args.model / out_method_name / f"seed_{args.seed}"
    meta = {
        "coldrec_reimplementation": True,
        "method_source": paper_method,
        "reason_for_reimplementation": "Avoid ColdRec internal id remapping while preserving ColdRec loss/model logic.",
        "input_policy": "original_user_item_interactions_only",
        "id_space": "ProbLLM original user/item ids; no ColdRec remapping",
        "seed_dir": str(seed_dir),
        "checkpoint": str(ckpt),
        "content_path": str(content_path),
        "content_preprocess": "raw_aligned",
        "strict_target_items": int(len(strict_items)),
        "warmup_target_items": int(len(warmup_items)),
        "export_target_item_policy": args.target_item_policy,
        "export_target_items": int(len(target_items)),
        "train_interactions": int(len(train_df)),
        "negative_sampling": "uniform over negative candidate items, excluding the user's warm-train positives",
        "negative_candidate_policy": args.negative_candidates,
        "negative_candidate_items": int(len(candidate_items)),
        "output_method_name": out_method_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "reg": args.reg,
        "alpha": args.alpha,
        "beta": args.beta,
        "gamma": args.gamma if args.method == "aldi_coldrec_reimpl" else None,
        "lambda_uncert": args.lambda_uncert if args.method == "aldi_coldrec_reimpl" else None,
        "freq_coef_M": args.freq_coef_M if args.method == "aldi_coldrec_reimpl" else None,
        "train_history_tail": history[-5:],
    }
    evaluate_and_save(final_user, final_item, para, args, out_dir, meta)
    if args.save_embeddings:
        save_exported_embeddings(final_user, final_item, out_dir, meta)


if __name__ == "__main__":
    main()
