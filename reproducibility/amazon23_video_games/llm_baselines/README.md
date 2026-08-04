# Four LLM baselines

All commands below use the same seed-specific Amazon split and candidate policy as ProbLLM. Fixed repository links and revisions are also available in [`manifest.json`](manifest.json).

## Common input preparation

```bash
export REPO=/path/to/ProbLLM
export SEED=42
export DATA=/path/to/seed_42/data/amazon23_video_games_seed_42
export PROBLLM_RUN=/path/to/seed_42/probllm
export BASELINE_RUN=/path/to/seed_42/llm_baselines
export MODEL=/path/to/Llama-2-7b-hf

python "$REPO/reproducibility/amazon23_video_games/llm_baselines/prepare_inputs.py" \
  --data-dir "$DATA" \
  --candidate-file "$PROBLLM_RUN/candidates_top50.csv" \
  --score-file "$PROBLLM_RUN/scores.jsonl" \
  --output-dir "$BASELINE_RUN/prepared" --seed "$SEED"
```

### TALLRec

- Upstream: [SAI990323/TALLRec](https://github.com/SAI990323/TALLRec/tree/c1db29ce6501bce32cc8c3e343c4eb14155beeb1)
- Adaptation/evaluation entry: [`tallrec/score.py`](tallrec/score.py)
- Upstream training entry: `finetune_rec.py`

```bash
git clone https://github.com/SAI990323/TALLRec.git "$BASELINE_RUN/TALLRec"
git -C "$BASELINE_RUN/TALLRec" checkout c1db29ce6501bce32cc8c3e343c4eb14155beeb1

CUDA_VISIBLE_DEVICES=0 python "$BASELINE_RUN/TALLRec/finetune_rec.py" \
  --base_model "$MODEL" \
  --train_data_path "$BASELINE_RUN/prepared/tallrec/train.json" \
  --val_data_path "$BASELINE_RUN/prepared/tallrec/val.json" \
  --output_dir "$BASELINE_RUN/tallrec_adapter" \
  --batch_size 128 --micro_batch_size 32 --num_epochs 200 \
  --learning_rate 1e-4 --cutoff_len 512 \
  --lora_r 8 --lora_alpha 16 --lora_dropout 0.05 \
  --lora_target_modules '[q_proj,v_proj]' \
  --train_on_inputs True --group_by_length True --sample 64 --seed "$SEED"

CUDA_VISIBLE_DEVICES=0 python "$REPO/reproducibility/amazon23_video_games/llm_baselines/tallrec/score.py" \
  --base_model "$MODEL" --adapter "$BASELINE_RUN/tallrec_adapter" \
  --data_dir "$DATA" --raw_data "$DATA/raw-data.csv" \
  --dataset "amazon23_video_games_seed_${SEED}" \
  --output_dir "$BASELINE_RUN/tallrec_result" \
  --splits overall strict_cold warmup \
  --retrieval_topk 50 --topk 20 --batch_size 256 --max_length 512
```

The adapter uses title-TF-IDF mean-history retrieval for 50 products and ranks them by the first-token `Yes` versus `No` score from the instruction-tuned model.

### Wang-Aug

- Method paper: [Large Language Models as Data Augmenters for Cold-Start Item Recommendation](https://arxiv.org/abs/2402.11724)
- Adaptation repository: [Wang-Aug directory in ProbLLM](https://github.com/hgong15/ProbLLM/tree/main/reproducibility/amazon23_video_games/llm_baselines/wang_aug)
- LLM scoring entry: [`wang_aug/score_pairs.py`](wang_aug/score_pairs.py)
- LightGCN entry: [`wang_aug/run_lightgcn.py`](wang_aug/run_lightgcn.py)

```bash
CUDA_VISIBLE_DEVICES=0 python "$REPO/reproducibility/amazon23_video_games/llm_baselines/wang_aug/score_pairs.py" \
  --model "$MODEL" \
  --input_json "$BASELINE_RUN/prepared/wang/pairwise_prompts.json" \
  --output_csv "$BASELINE_RUN/wang_triplets.csv" \
  --predictions_jsonl "$BASELINE_RUN/wang_predictions.jsonl" \
  --batch_size 32 --max_length 1024

cd "$REPO/FinalUpdate"
PYTHONPATH="$REPO/FinalUpdate" \
COLDAUG_TRIPLET_FILE="$BASELINE_RUN/wang_triplets.csv" \
COLDAUG_AUX_WEIGHT=1.0 \
PROBLLM_EVAL_CANDIDATE_MODE=group \
FINALUPDATE_VALID_EVERY=1 FINALUPDATE_BEST_METRIC=overall_recall@20 \
CUDA_VISIBLE_DEVICES=0 \
python "$REPO/reproducibility/amazon23_video_games/llm_baselines/wang_aug/run_lightgcn.py" \
  --dataset "amazon23_video_games_seed_${SEED}" --seed "$SEED" \
  --model lgn --load 0 --epochs 200 --lr 0.001 \
  --bpr_batch 4096 --testbatch 128 \
  --file_name "amazon23_wang_aug_seed_${SEED}"
```

The scorer samples 20% of training-visible users, uses up to 20 history products, and averages the original and label-swapped A/B next-token log odds. The selected pair enters LightGCN through an auxiliary BPR loss with weight 1.0.

### LLMRec

- Upstream: [HKUDS/LLMRec](https://github.com/HKUDS/LLMRec/tree/169f361408dedc2334b6aac9ff7a8d016cc84230)
- Adaptation/training entry: [`llmrec/run_lightgcn.py`](llmrec/run_lightgcn.py)

```bash
cd "$REPO/FinalUpdate"
PYTHONPATH="$REPO/FinalUpdate" \
LLMREC_USER_PROFILE_FEATURES="$DATA/llm_user_content_emb.pt" \
LLMREC_ITEM_ATTRIBUTE_FEATURES="$DATA/llm_item_content_emb.pt" \
LLMREC_USER_PROFILE_RATE=2.8 \
LLMREC_ITEM_ATTRIBUTE_RATE=0.005 \
COLDAUG_TRIPLET_FILE="$BASELINE_RUN/prepared/llmrec/triplets.csv" \
COLDAUG_AUX_WEIGHT=0.1 \
PROBLLM_EVAL_CANDIDATE_MODE=group \
FINALUPDATE_VALID_EVERY=1 FINALUPDATE_BEST_METRIC=overall_recall@20 \
CUDA_VISIBLE_DEVICES=0 \
python "$REPO/reproducibility/amazon23_video_games/llm_baselines/llmrec/run_lightgcn.py" \
  --dataset "amazon23_video_games_seed_${SEED}" --seed "$SEED" \
  --model lgn --load 0 --epochs 100 --lr 0.001 \
  --bpr_batch 4096 --testbatch 128 \
  --file_name "amazon23_llmrec_seed_${SEED}" \
  --extended_file "$BASELINE_RUN/prepared/llmrec/positive_edges.csv"
```

This entry uses the shared Top-20 pairs, retains two positive edges per target group, forms user-level positive/negative triplets, and fuses the interaction, user-profile, and item-attribute branches in LightGCN.

### DMRec-M

- Upstream: [BlueGhostYi/DMRec](https://github.com/BlueGhostYi/DMRec/tree/58ff3029601c935f1fdfa1f0df85a6c38300f4f1)
- Adaptation/run entry: [`dmrec_m/run.py`](dmrec_m/run.py)

```bash
CUDA_VISIBLE_DEVICES=0 python "$REPO/reproducibility/amazon23_video_games/llm_baselines/dmrec_m/run.py" \
  --data-dir "$BASELINE_RUN/prepared/dmrec_data" \
  --item-emb "$DATA/llm_item_content_emb.pt" \
  --output-dir "$BASELINE_RUN/dmrec_result" --seed "$SEED" \
  --beta 0.5 --dropout 0.3 --lr 0.001 \
  --batch-size 512 --eval-batch-size 256 \
  --max-epochs 1000 --eval-every 3 --patience 20 \
  --strict-candidate-items "$BASELINE_RUN/prepared/dmrec_data/strict_candidate_items.npy" \
  --warmup-candidate-items "$BASELINE_RUN/prepared/dmrec_data/warmup_candidate_items.npy" \
  --device cuda
```

DMRec-M uses frozen LLaMA-2 item representations and training-history mean user profiles in the language branch, then ranks with the trained Mult-VAE/MDDM decoder.
