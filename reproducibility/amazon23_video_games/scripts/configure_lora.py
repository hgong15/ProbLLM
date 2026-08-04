#!/usr/bin/env python3
"""Write the LLaMA-Factory LoRA configuration for one audit seed."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = f"""### model
model_name_or_path: {args.base_model}
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 8
lora_alpha: 16
lora_dropout: 0.0
lora_target: all

### dataset
dataset: train_sample
dataset_dir: {args.run_root / 'llama_data'}
template: llama2
cutoff_len: 1024
max_samples: {args.max_samples}
overwrite_cache: true
preprocessing_num_workers: 8
dataloader_num_workers: 2

### output
output_dir: {args.run_root / 'adapter'}
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
save_only_model: false
report_to: none

### train
per_device_train_batch_size: 8
gradient_accumulation_steps: 1
learning_rate: 1.0e-4
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
seed: {args.seed}
"""
    (args.run_root / "train_lora.yaml").write_text(config, encoding="utf-8")


if __name__ == "__main__":
    main()
