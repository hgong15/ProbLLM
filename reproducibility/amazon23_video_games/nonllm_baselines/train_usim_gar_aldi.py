import os
import random

import numpy as np
import torch

from metric import ndcg


def set_seed(seed, use_gpu=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_user_pos(train_pairs):
    user_pos = {}
    for user, item in train_pairs:
        user_pos.setdefault(int(user), set()).add(int(item))
    return user_pos


def sample_batches(train_pairs, user_pos, item_pool, batch_size):
    order = np.random.permutation(len(train_pairs))
    item_pool = np.asarray(item_pool, dtype=np.int64)
    for beg in range(0, len(order), batch_size):
        idx = order[beg : beg + batch_size]
        users = train_pairs[idx, 0].astype(np.int64)
        pos = train_pairs[idx, 1].astype(np.int64)
        neg = np.random.choice(item_pool, size=len(users), replace=True).astype(np.int64)
        for row, user in enumerate(users):
            used = user_pos.get(int(user), set())
            while int(neg[row]) in used:
                neg[row] = np.random.choice(item_pool)
        yield users, pos, neg


def mse_loss(a, b):
    return torch.nn.functional.mse_loss(a, b)


def l2_reg_loss(reg, *args):
    out = 0.0
    for tensor in args:
        out = out + torch.sum(tensor * tensor) / max(1, tensor.shape[0])
    return float(reg) * out


GROUP_CANDIDATE_MODES = {"group", "grouped", "split", "target"}
COLDREC_CANDIDATE_MODES = {"coldrec", "coldrec_item", "official", "official_cold"}


def eval_candidate_mode():
    return os.environ.get("PROBLLM_EVAL_CANDIDATE_MODE", "full").strip().lower()


def use_masked_candidate_eval():
    mode = eval_candidate_mode()
    return mode in GROUP_CANDIDATE_MODES or mode in COLDREC_CANDIDATE_MODES


def use_coldrec_candidate_eval():
    return eval_candidate_mode() in COLDREC_CANDIDATE_MODES


def eval_mask(*arrays):
    if not use_masked_candidate_eval():
        return None
    valid = [np.asarray(array, dtype=np.int64) for array in arrays if array is not None and len(array) > 0]
    if not valid:
        return None
    return np.unique(np.concatenate(valid)).astype(np.int64)


def _get_embeddings(model, args, para_dict):
    cold_items = [np.asarray(para_dict.get("strict_cold_item", para_dict.get("cold_item", [])), dtype=np.int64)]
    if "warmup_item" in para_dict:
        cold_items.append(np.asarray(para_dict["warmup_item"], dtype=np.int64))
    cold_items = np.unique(np.concatenate(cold_items)) if cold_items else np.asarray([], dtype=np.int64)
    user_emb, item_emb, _ = model.embeddings_for_eval(cold_items)
    return user_emb.detach(), item_emb.detach()


def _evaluate(model, args, para_dict, excludes, split, mask):
    user_emb, item_emb = _get_embeddings(model, args, para_dict)
    item_array = para_dict["item_array"]

    def get_user_rating(batch_users, _items):
        users = torch.as_tensor(batch_users, dtype=torch.long, device=args.device)
        scores = user_emb[users].matmul(item_emb.t())
        return scores.detach().cpu().numpy()

    def get_topk(rating, k):
        values, indices = torch.topk(torch.from_numpy(rating), k=k, dim=1)
        return values.numpy(), indices.numpy()

    if split == "cold":
        users = para_dict["cold_test_user"][: args.n_test_user]
        nei = para_dict["cold_test_user_nb"]
        exclude = excludes["test_cold"]
    elif split == "warm":
        users = para_dict["warm_test_user"][: args.n_test_user]
        nei = para_dict["warm_test_user_nb"]
        exclude = excludes["test_warm"]
    elif split == "hybrid":
        users = para_dict["hybrid_test_user"][: args.n_test_user]
        nei = para_dict["hybrid_test_user_nb"]
        exclude = excludes["test_hybrid"]
    elif split == "warmup":
        users = para_dict["warmup_test_user"][: args.n_test_user]
        nei = para_dict["warmup_test_user_nb"]
        exclude = excludes["test_warmup"]
    elif split == "val_cold":
        users = para_dict["cold_val_user"][: args.n_test_user]
        nei = para_dict["cold_val_user_nb"]
        exclude = excludes["val_cold"]
    elif split == "val_hybrid":
        users = para_dict["hybrid_val_user"][: args.n_test_user]
        nei = para_dict["hybrid_val_user_nb"]
        exclude = excludes["val_hybrid"]
    elif split == "val_warmup":
        users = para_dict["warmup_val_user"][: args.n_test_user]
        nei = para_dict["warmup_val_user_nb"]
        exclude = excludes["val_warmup"]
    else:
        raise ValueError(split)
    result, _ = ndcg.test(get_topk, get_user_rating, nei, users, item_array, exclude, masked_items=mask)
    return result


def evaluate_validation(model, args, para_dict, excludes):
    if args.valid_type == "cold":
        if use_coldrec_candidate_eval():
            mask = eval_mask(para_dict["warm_item"])
        else:
            mask = eval_mask(para_dict["warm_item"], para_dict.get("warmup_item", []))
        result = _evaluate(model, args, para_dict, excludes, "val_cold", mask)
    elif args.valid_type == "warmup":
        strict = para_dict.get("strict_cold_item", para_dict.get("cold_item"))
        if use_coldrec_candidate_eval():
            mask = eval_mask(para_dict["warm_item"])
        else:
            mask = eval_mask(para_dict["warm_item"], strict)
        result = _evaluate(model, args, para_dict, excludes, "val_warmup", mask)
    else:
        result = _evaluate(model, args, para_dict, excludes, "val_hybrid", None)
    return float(result["ndcg"][0])


def evaluate_all(model, args, para_dict, item_content, excludes):
    strict = np.asarray(para_dict.get("strict_cold_item", para_dict.get("cold_item")), dtype=np.int64)
    warmup = np.asarray(para_dict.get("warmup_item", []), dtype=np.int64)
    warm = np.asarray(para_dict["warm_item"], dtype=np.int64)
    if use_coldrec_candidate_eval():
        cold_mask = eval_mask(warm)
    else:
        cold_mask = eval_mask(warm, warmup)
    cold = _evaluate(model, args, para_dict, excludes, "cold", cold_mask)
    warm_res = _evaluate(model, args, para_dict, excludes, "warm", eval_mask(strict, warmup))
    hybrid = _evaluate(model, args, para_dict, excludes, "hybrid", None)
    return cold, warm_res, hybrid


def evaluate_warmup(model, args, para_dict, excludes):
    if "warmup_test_user" not in para_dict or "warmup_item" not in para_dict:
        return None
    strict = para_dict.get("strict_cold_item", para_dict.get("cold_item"))
    if use_coldrec_candidate_eval():
        mask = eval_mask(para_dict["warm_item"])
    else:
        mask = eval_mask(para_dict["warm_item"], strict)
    return _evaluate(model, args, para_dict, excludes, "warmup", mask)
