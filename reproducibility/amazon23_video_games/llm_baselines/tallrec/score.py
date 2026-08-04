#!/usr/bin/env python3
"""Evaluate TALLRec with title-TF-IDF Top-50 retrieval and Yes/No scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache



def prompt(row: dict[str, object], include_output: bool = True) -> str:
    suffix = row["output"] if include_output else ""
    return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{row['instruction']}

### Input:
{row['input']}

### Response:
{suffix}"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pairs(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["user", "item"])
    return frame.astype({"user": int, "item": int})


def load_titles(path: Path, dataset: str, n_items: int) -> list[str]:
    frame = pd.read_csv(path, encoding="latin1")
    titles = [""] * n_items
    if dataset == "ml-1m":
        for row in frame.itertuples(index=False):
            item = int(getattr(row, "item"))
            title = str(getattr(row, "title"))
            genres = str(getattr(row, "genres", ""))
            if 0 <= item < n_items:
                suffix = f" [{genres}]" if genres and genres != "nan" else ""
                titles[item] = title + suffix
    elif dataset == "CiteULike":
        item_column = "doc.id" if "doc.id" in frame.columns else "item"
        for raw_item, title in zip(frame[item_column], frame["title"].fillna("")):
            item = int(raw_item) - 1 if item_column == "doc.id" else int(raw_item)
            if 0 <= item < n_items:
                titles[item] = str(title)
    else:
        for row in frame.itertuples(index=False):
            item = int(getattr(row, "item"))
            title = str(getattr(row, "title", "") or "")
            categories = str(getattr(row, "categories", "") or "")
            suffix = f" [Category: {categories[:160]}]" if categories and categories != "nan" else ""
            if 0 <= item < n_items:
                titles[item] = (title[:240] + suffix).strip()
    return [value if value.strip() else f"Item {index}" for index, value in enumerate(titles)]


def retrieve_title_tfidf(
    item_features,
    candidate_items: np.ndarray,
    history: list[int],
    blocked_items: set[int],
    topk: int,
) -> list[int]:
    available = np.asarray(
        [int(item) for item in candidate_items if int(item) not in blocked_items],
        dtype=np.int64,
    )
    if len(available) <= topk:
        return available.tolist()
    visible_history = np.asarray(
        [int(item) for item in history if 0 <= int(item) < item_features.shape[0]],
        dtype=np.int64,
    )
    if len(visible_history) == 0:
        return available[:topk].tolist()
    profile = item_features[visible_history].mean(axis=0)
    scores = np.asarray(item_features[available].dot(profile.T)).reshape(-1)
    order = np.lexsort((available, -scores))
    return available[order[:topk]].tolist()


def make_row(
    dataset: str,
    user: int,
    item: int,
    history: list[int],
    titles: list[str],
) -> dict[str, object]:
    entity = "movie" if dataset == "ml-1m" else ("paper" if dataset == "CiteULike" else "product")
    preferences = ", ".join(f'"{titles[index]}"' for index in history[-10:])
    return {
        "instruction": (
            "Given the user's preference and unpreference, identify whether the "
            f'user will like the target {entity} by answering "Yes." or "No."'
        ),
        "input": (
            f"User Preference: {preferences or 'None available'}\n"
            "User Unpreference: None available in this implicit-feedback dataset.\n"
            f'Whether the user will like the target {entity} "{titles[item]}"?'
        ),
        "output": "",
    }


def label_token(tokenizer, label: str) -> int:
    token_ids = tokenizer.encode(label, add_special_tokens=False)
    if len(token_ids) != 1:
        raise ValueError(f"Expected one token for {label!r}, got {token_ids}")
    return int(token_ids[0])


def dcg(labels: list[int]) -> float:
    return sum(value / math.log2(index + 2) for index, value in enumerate(labels))


def evaluate(
    ranked: dict[int, list[tuple[int, float]]],
    truth: dict[int, set[int]],
    k: int,
) -> dict[str, float | int]:
    recall = 0.0
    ndcg = 0.0
    covered = 0
    hits = 0
    for user, positives in truth.items():
        top_items = [item for item, _score in ranked.get(user, [])[:k]]
        covered += int(bool(top_items))
        labels = [int(item in positives) for item in top_items]
        hit_count = sum(labels)
        hits += hit_count
        recall += hit_count / len(positives)
        ideal = dcg([1] * min(k, len(positives)))
        ndcg += dcg(labels) / ideal if ideal else 0.0
    users = len(truth)
    return {
        "users": users,
        "users_with_candidates": covered,
        "candidate_user_coverage": covered / users if users else 0.0,
        "hits@20": hits,
        "recall@20": recall / users if users else 0.0,
        "ndcg@20": ndcg / users if users else 0.0,
    }


def score_with_shared_prefix_cache(
    model,
    tokenizer,
    texts: list[str],
    batch_size: int,
    max_length: int,
    yes_id: int,
    no_id: int,
) -> tuple[list[float] | None, int]:
    """Score one user's candidates while reusing the exact common token prefix.

    Tokenization and left truncation are still applied to each complete prompt.
    If the resulting sequences do not share a useful prefix, ``None`` requests
    the ordinary full-prompt path.
    """
    tokenized = tokenizer(
        texts,
        padding=False,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )["input_ids"]
    minimum_length = min(len(values) for values in tokenized)
    prefix_length = 0
    for index in range(minimum_length):
        token = tokenized[0][index]
        if any(values[index] != token for values in tokenized[1:]):
            break
        prefix_length += 1
    # Keep at least one uncached token so the returned logit is the response
    # logit for every candidate, including duplicate-title candidates.
    prefix_length = min(prefix_length, minimum_length - 1)
    if prefix_length < 16:
        return None, prefix_length

    prefix_ids = torch.tensor(
        [tokenized[0][:prefix_length]], dtype=torch.long, device="cuda"
    )
    with torch.inference_mode():
        prefix_output = model(
            input_ids=prefix_ids,
            attention_mask=torch.ones_like(prefix_ids),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
    legacy_cache = prefix_output.past_key_values.to_legacy_cache()
    del prefix_output

    suffixes = [values[prefix_length:] for values in tokenized]
    # Small exact-length buckets bound the number of vocabulary-logit positions
    # retained while preserving each candidate's final real-token logit.
    buckets: dict[int, list[int]] = defaultdict(list)
    for index, suffix in enumerate(suffixes):
        buckets[(len(suffix) - 1) // 8].append(index)
    margins = [0.0] * len(texts)
    for bucket in sorted(buckets):
        indices = buckets[bucket]
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            batch_suffixes = [suffixes[index] for index in batch_indices]
            suffix_lengths = [len(values) for values in batch_suffixes]
            minimum_suffix = min(suffix_lengths)
            maximum_suffix = max(suffix_lengths)
            keep_logits = maximum_suffix - minimum_suffix + 1
            input_ids = torch.full(
                (len(batch_indices), maximum_suffix),
                tokenizer.pad_token_id,
                dtype=torch.long,
                device="cuda",
            )
            suffix_mask = torch.zeros_like(input_ids)
            for row, values in enumerate(batch_suffixes):
                length = len(values)
                input_ids[row, :length] = torch.tensor(
                    values, dtype=torch.long, device="cuda"
                )
                suffix_mask[row, :length] = 1
            attention_mask = torch.cat(
                [
                    torch.ones(
                        (len(batch_indices), prefix_length),
                        dtype=torch.long,
                        device="cuda",
                    ),
                    suffix_mask,
                ],
                dim=1,
            )
            expanded_cache = tuple(
                (
                    key.expand(len(batch_indices), -1, -1, -1),
                    value.expand(len(batch_indices), -1, -1, -1),
                )
                for key, value in legacy_cache
            )
            batch_cache = DynamicCache.from_legacy_cache(expanded_cache)
            with torch.inference_mode():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=batch_cache,
                    use_cache=False,
                    logits_to_keep=keep_logits,
                    return_dict=True,
                ).logits
            output_start = maximum_suffix - keep_logits
            row_indices = torch.arange(len(batch_indices), device="cuda")
            output_indices = torch.tensor(
                [length - 1 - output_start for length in suffix_lengths],
                dtype=torch.long,
                device="cuda",
            )
            label_logits = logits[
                row_indices, output_indices
            ][:, [yes_id, no_id]].float()
            values = (label_logits[:, 0] - label_logits[:, 1]).cpu().tolist()
            for index, value in zip(batch_indices, values):
                margins[index] = float(value)
    return margins, prefix_length


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--raw_data", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["strict_cold", "warmup"])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--user_block_size", type=int, default=8)
    parser.add_argument(
        "--num_user_shards",
        type=int,
        default=1,
        help=(
            "Number of contiguous, user-block-aligned evaluation shards. "
            "Shard outputs must be merged before reporting."
        ),
    )
    parser.add_argument(
        "--user_shard_index",
        type=int,
        default=0,
        help="Zero-based index of this contiguous user shard.",
    )
    parser.add_argument(
        "--strict_cold_skip_users",
        type=int,
        default=0,
        help=(
            "Number of already completed leading strict-cold users to omit. "
            "Must be aligned to user_block_size."
        ),
    )
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--retrieval_topk", type=int, default=50)
    parser.add_argument(
        "--prefix_cache",
        action="store_true",
        help="Reuse each user's exact common token prefix after full-prompt tokenization.",
    )
    parser.add_argument(
        "--max_users",
        type=int,
        default=0,
        help="Diagnostic-only cap on evaluation users; 0 evaluates the full split.",
    )
    args = parser.parse_args()
    if args.num_user_shards <= 0:
        raise ValueError("--num_user_shards must be positive")
    if not 0 <= args.user_shard_index < args.num_user_shards:
        raise ValueError("--user_shard_index must be in [0, num_user_shards)")
    if args.strict_cold_skip_users < 0:
        raise ValueError("--strict_cold_skip_users cannot be negative")
    if args.strict_cold_skip_users % args.user_block_size:
        raise ValueError(
            "--strict_cold_skip_users must be aligned to --user_block_size"
        )

    split_files = {
        "overall": ("overall_test_item", "overall_test.csv"),
        "strict_cold": ("cold_test_item", "cold_item_test.csv"),
        "warmup": ("warmup_test_item", "warmup_test.csv"),
    }
    unknown = sorted(set(args.splits) - set(split_files))
    if unknown:
        raise ValueError(f"Unsupported splits: {unknown}")

    required = [
        args.data_dir / "warm_train.csv",
        args.data_dir / "n_user_item.pkl",
        args.data_dir / "convert_dict.pkl",
        args.raw_data,
    ]
    for split in args.splits:
        required.append(args.data_dir / split_files[split][1])
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    with (args.data_dir / "n_user_item.pkl").open("rb") as handle:
        shape = pickle.load(handle)
    n_items = int(shape["item"])
    titles = load_titles(args.raw_data, args.dataset, n_items)
    item_features = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=1
    ).fit_transform(titles)
    train = read_pairs(args.data_dir / "warm_train.csv")
    histories: dict[int, list[int]] = defaultdict(list)
    blocked: dict[int, set[int]] = defaultdict(set)
    for user, item in train.itertuples(index=False):
        histories[int(user)].append(int(item))
        blocked[int(user)].add(int(item))
    with (args.data_dir / "convert_dict.pkl").open("rb") as handle:
        convert_dict = pickle.load(handle)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    yes_id = label_token(tokenizer, "Yes")
    no_id = label_token(tokenizer, "No")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    top_path = args.output_dir / "top20.jsonl"
    metrics: dict[str, dict[str, object]] = {}
    candidate_meta: dict[str, dict[str, object]] = {}

    with top_path.open("w", encoding="utf-8") as top_handle:
        for split in args.splits:
            universe_key, test_file = split_files[split]
            if universe_key not in convert_dict:
                raise KeyError(
                    f"Candidate-universe key {universe_key!r} is absent from "
                    f"{args.data_dir / 'convert_dict.pkl'}"
                )
            strict_items = set(
                int(item)
                for item in convert_dict.get(
                    "strict_cold_item", convert_dict.get("cold_item", [])
                )
            )
            warmup_items = set(int(item) for item in convert_dict.get("warmup_item", []))
            warm_items = set(int(item) for item in convert_dict.get("warm_item", []))
            non_target_items = set(range(n_items)) - strict_items - warmup_items - warm_items
            if split == "overall":
                candidate_items = np.arange(n_items, dtype=np.int64)
            elif split == "strict_cold":
                candidate_items = np.asarray(
                    sorted(strict_items | non_target_items), dtype=np.int64
                )
            else:
                candidate_items = np.asarray(
                    sorted(warmup_items | non_target_items), dtype=np.int64
                )
            test = read_pairs(args.data_dir / test_file)
            truth: dict[int, set[int]] = defaultdict(set)
            for user, item in test.itertuples(index=False):
                truth[int(user)].add(int(item))
            full_users = sorted(truth)
            if args.max_users > 0:
                full_users = full_users[: args.max_users]
            skipped_prefix_users = (
                args.strict_cold_skip_users if split == "strict_cold" else 0
            )
            if skipped_prefix_users > len(full_users):
                raise ValueError(
                    f"Cannot skip {skipped_prefix_users} users from "
                    f"{split} with only {len(full_users)} users"
                )
            remaining_users = full_users[skipped_prefix_users:]
            remaining_blocks = math.ceil(
                len(remaining_users) / args.user_block_size
            )
            blocks_per_shard, extra_blocks = divmod(
                remaining_blocks, args.num_user_shards
            )
            shard_block_start = (
                args.user_shard_index * blocks_per_shard
                + min(args.user_shard_index, extra_blocks)
            )
            shard_block_count = blocks_per_shard + int(
                args.user_shard_index < extra_blocks
            )
            shard_block_end = shard_block_start + shard_block_count
            shard_user_start = shard_block_start * args.user_block_size
            shard_user_end = min(
                shard_block_end * args.user_block_size,
                len(remaining_users),
            )
            users = remaining_users[shard_user_start:shard_user_end]
            truth = {user: truth[user] for user in users}
            print(
                f"{split}: shard {args.user_shard_index}/"
                f"{args.num_user_shards}, full_users={len(full_users)}, "
                f"skipped_prefix_users={skipped_prefix_users}, "
                f"shard_user_range=[{shard_user_start}, {shard_user_end}), "
                f"shard_users={len(users)}",
                flush=True,
            )
            ranked: dict[int, list[tuple[int, float]]] = {}
            scored_pairs = 0

            for block_start in range(0, len(users), args.user_block_size):
                block_users = users[block_start : block_start + args.user_block_size]
                if args.prefix_cache:
                    for user in block_users:
                        user_blocked = blocked.get(user, set())
                        user_items = retrieve_title_tfidf(
                            item_features,
                            candidate_items,
                            histories.get(user, []),
                            user_blocked,
                            args.retrieval_topk,
                        )
                        texts = [
                            prompt(
                                make_row(
                                    args.dataset,
                                    user,
                                    item,
                                    histories.get(user, []),
                                    titles,
                                ),
                                include_output=False,
                            )
                            for item in user_items
                        ]
                        margins, prefix_length = score_with_shared_prefix_cache(
                            model,
                            tokenizer,
                            texts,
                            args.batch_size,
                            args.max_length,
                            yes_id,
                            no_id,
                        )
                        if margins is None:
                            margins = []
                            for start in range(0, len(texts), args.batch_size):
                                encoded = tokenizer(
                                    texts[start : start + args.batch_size],
                                    padding=True,
                                    truncation=True,
                                    max_length=args.max_length,
                                    return_tensors="pt",
                                )
                                encoded = {
                                    key: value.to("cuda")
                                    for key, value in encoded.items()
                                }
                                with torch.inference_mode():
                                    logits = model(
                                        **encoded, logits_to_keep=1
                                    ).logits[:, -1, :]
                                label_logits = logits[:, [yes_id, no_id]].float()
                                margins.extend(
                                    (
                                        label_logits[:, 0] - label_logits[:, 1]
                                    ).cpu().tolist()
                                )
                        values = list(zip(user_items, margins))
                        values.sort(key=lambda value: (-value[1], value[0]))
                        ranked[user] = values[: args.topk]
                        scored_pairs += len(texts)
                        for rank, (item, score) in enumerate(
                            ranked[user], start=1
                        ):
                            top_handle.write(
                                json.dumps(
                                    {
                                        "split": split,
                                        "user": user,
                                        "rank": rank,
                                        "item": item,
                                        "yes_no_margin": score,
                                        "shared_prefix_tokens": prefix_length,
                                    }
                                )
                                + "\n"
                            )
                    print(
                        f"{split}: users "
                        f"{min(block_start + len(block_users), len(users))}/"
                        f"{len(users)}, scored_pairs={scored_pairs}",
                        flush=True,
                    )
                    continue
                pair_users: list[int] = []
                pair_items: list[int] = []
                texts: list[str] = []
                for user in block_users:
                    user_blocked = blocked.get(user, set())
                    user_candidates = retrieve_title_tfidf(
                        item_features,
                        candidate_items,
                        histories.get(user, []),
                        user_blocked,
                        args.retrieval_topk,
                    )
                    for item_value in user_candidates:
                        item = int(item_value)
                        if item in user_blocked:
                            continue
                        row = make_row(
                            args.dataset,
                            user,
                            item,
                            histories.get(user, []),
                            titles,
                        )
                        pair_users.append(user)
                        pair_items.append(item)
                        texts.append(prompt(row, include_output=False))

                block_scores: dict[int, list[tuple[int, float]]] = defaultdict(list)
                for start in range(0, len(texts), args.batch_size):
                    batch_texts = texts[start : start + args.batch_size]
                    encoded = tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=args.max_length,
                        return_tensors="pt",
                    )
                    encoded = {key: value.to("cuda") for key, value in encoded.items()}
                    with torch.inference_mode():
                        logits = model(**encoded, logits_to_keep=1).logits[:, -1, :]
                    label_logits = logits[:, [yes_id, no_id]].float()
                    margins = (label_logits[:, 0] - label_logits[:, 1]).cpu().tolist()
                    for offset, margin in enumerate(margins):
                        index = start + offset
                        block_scores[pair_users[index]].append(
                            (pair_items[index], float(margin))
                        )
                    scored_pairs += len(batch_texts)

                for user in block_users:
                    values = block_scores[user]
                    values.sort(key=lambda value: (-value[1], value[0]))
                    ranked[user] = values[: args.topk]
                    for rank, (item, score) in enumerate(ranked[user], start=1):
                        top_handle.write(
                            json.dumps(
                                {
                                    "split": split,
                                    "user": user,
                                    "rank": rank,
                                    "item": item,
                                    "yes_no_margin": score,
                                }
                            )
                            + "\n"
                        )
                print(
                    f"{split}: users {min(block_start + len(block_users), len(users))}/"
                    f"{len(users)}, scored_pairs={scored_pairs}",
                    flush=True,
                )

            split_metrics = evaluate(ranked, truth, args.topk)
            split_metrics["candidate_pairs_scored"] = scored_pairs
            metrics[split] = split_metrics
            candidate_meta[split] = {
                "universe_source": "convert_dict.pkl",
                "universe_key": universe_key,
                "test_file": test_file,
                "candidate_items": int(len(candidate_items)),
                "evaluation_users": int(len(users)),
                "full_evaluation_users": int(len(full_users)),
                "skipped_prefix_users": int(skipped_prefix_users),
                "remaining_user_start": int(shard_user_start),
                "remaining_user_end": int(shard_user_end),
                "num_user_shards": int(args.num_user_shards),
                "user_shard_index": int(args.user_shard_index),
                "training_positive_exclusion": True,
                "retrieval": "title_tfidf_mean_history_profile",
                "retrieval_topk": int(args.retrieval_topk),
                "diagnostic_max_users": int(args.max_users),
            }

    result = {
        "method": "TALLRec",
        "protocol": (
            "title-TF-IDF Top-50 retrieval followed by the released TALLRec "
            "two-stage Yes/No scorer"
        ),
        "dataset": args.dataset,
        "adapter": str(args.adapter),
        "splits": args.splits,
        "scoring_implementation": (
            "exact-common-token-prefix cache" if args.prefix_cache else "full prompts"
        ),
        "candidate_meta": candidate_meta,
        "metrics": metrics,
        "input_sha256": {str(path): sha256(path) for path in required},
    }
    result_path = args.output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
