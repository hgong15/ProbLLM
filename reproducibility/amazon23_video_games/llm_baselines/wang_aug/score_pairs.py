#!/usr/bin/env python3
"""Score Wang et al. A/B prompts with position-debiased next-token logits."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def content_token(tokenizer, label: str) -> int:
    token_ids = tokenizer.encode(" " + label, add_special_tokens=False)
    if not token_ids:
        raise ValueError(f"Cannot tokenize label {label!r}")
    return int(token_ids[-1])


def swap_candidates(prompt_text: str) -> str:
    lines = prompt_text.splitlines()
    index_a = next((i for i, line in enumerate(lines) if line.startswith("A. ")), None)
    index_b = next((i for i, line in enumerate(lines) if line.startswith("B. ")), None)
    if index_a is None or index_b is None:
        raise ValueError("Prompt is missing A./B. candidate lines")
    content_a = lines[index_a][3:]
    content_b = lines[index_b][3:]
    lines[index_a] = "A. " + content_b
    lines[index_b] = "B. " + content_a
    return "\n".join(lines)


def label_log_odds(model, tokenizer, prompts, token_a, token_b, max_length):
    formatted = [f"[INST] {value} [/INST]" for value in prompts]
    encoded = tokenizer(
        formatted,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    with torch.inference_mode():
        logits = model(**encoded, logits_to_keep=1).logits[:, -1, :].float()
    return logits[:, token_a] - logits[:, token_b]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input_json", type=Path, required=True)
    parser.add_argument("--output_csv", type=Path, required=True)
    parser.add_argument("--predictions_jsonl", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=1024)
    args = parser.parse_args()

    examples = json.loads(args.input_json.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).eval().to("cuda")
    token_a = content_token(tokenizer, "A")
    token_b = content_token(tokenizer, "B")

    rows = []
    for start in range(0, len(examples), args.batch_size):
        batch = examples[start : start + args.batch_size]
        prompts = [example["prompt"] for example in batch]
        swapped = [swap_candidates(value) for value in prompts]
        forward = label_log_odds(
            model, tokenizer, prompts, token_a, token_b, args.max_length
        )
        reverse_labels = label_log_odds(
            model, tokenizer, swapped, token_a, token_b, args.max_length
        )
        combined = 0.5 * (forward - reverse_labels)
        prob_a = torch.sigmoid(combined).cpu().tolist()
        forward_prob = torch.sigmoid(forward).cpu().tolist()
        reverse_prob = torch.sigmoid(-reverse_labels).cpu().tolist()
        for example, probability, p_forward, p_reverse, log_odds in zip(
            batch,
            prob_a,
            forward_prob,
            reverse_prob,
            combined.cpu().tolist(),
        ):
            choose_a = probability >= 0.5
            rows.append(
                {
                    "user": int(example["user"]),
                    "item_a": int(example["item_a"]),
                    "item_b": int(example["item_b"]),
                    "prob_a": float(probability),
                    "prob_a_forward": float(p_forward),
                    "prob_a_reverse": float(p_reverse),
                    "combined_log_odds": float(log_odds),
                    "choice": "A" if choose_a else "B",
                    "pos_item": int(
                        example["item_a"] if choose_a else example["item_b"]
                    ),
                    "neg_item": int(
                        example["item_b"] if choose_a else example["item_a"]
                    ),
                }
            )
        print(
            f"scored {min(start + len(batch), len(examples))}/{len(examples)}",
            flush=True,
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "user",
        "item_a",
        "item_b",
        "prob_a",
        "prob_a_forward",
        "prob_a_reverse",
        "combined_log_odds",
        "choice",
        "pos_item",
        "neg_item",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with args.predictions_jsonl.open("w", encoding="utf-8") as handle:
        for example, row in zip(examples, rows):
            handle.write(json.dumps({**example, **row}, ensure_ascii=False) + "\n")
    print(f"saved {len(rows)} Wang et al. augmentation triples", flush=True)


if __name__ == "__main__":
    main()
