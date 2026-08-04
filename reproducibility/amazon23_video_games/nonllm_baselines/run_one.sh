#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 8 ]]; then
  echo "usage: $0 METHOD SEED GPU DATA_DIR BACKBONE_CHECKPOINT ITEM_CONTENT COLDREC_ROOT OUTPUT_DIR" >&2
  exit 64
fi

METHOD=$1
SEED=$2
GPU=$3
DATA_DIR=$(realpath "$4")
BACKBONE=$(realpath "$5")
ITEM_CONTENT=$(realpath "$6")
COLDREC=$(realpath "$7")
OUTPUT=$8
PYTHON_BIN=${PYTHON_BIN:-python3}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DATASET=$(basename "$DATA_DIR")

if [[ -e "$OUTPUT" ]]; then
  echo "output directory already exists: $OUTPUT" >&2
  exit 65
fi
mkdir -p "$OUTPUT/status"
date -u +%FT%TZ > "$OUTPUT/status/started_at"
echo preparing > "$OUTPUT/status/state"

finish() {
  rc=$?
  echo "$rc" > "$OUTPUT/status/exit_code"
  if [[ $rc -eq 0 && -s "$OUTPUT/metrics.json" ]]; then
    echo complete > "$OUTPUT/status/state"
  else
    echo failed > "$OUTPUT/status/state"
  fi
  date -u +%FT%TZ > "$OUTPUT/status/finished_at"
}
trap finish EXIT

case "$METHOD" in
  DeepMusic|DropoutNet|CLCRec|MetaEmb|MTPR)
    "$PYTHON_BIN" "$SCRIPT_DIR/prepare_fixed_lightgcn.py" \
      --source-data "$DATA_DIR" --source-checkpoint "$BACKBONE" \
      --item-content "$ITEM_CONTENT" --coldrec-root "$COLDREC" \
      --output-root "$OUTPUT/stage" --dataset "$DATASET" \
      > "$OUTPUT/prepare.log" 2>&1
    case "$METHOD" in
      DeepMusic) INTERNAL=DeepMusicOfficial; EXTRA=(--deepmusic_mse_weight 1.0 --deepmusic_rank_weight 0.0 --deepmusic_score_weight 0.0 --deepmusic_neg_mse 0.0) ;;
      DropoutNet) INTERNAL=DropoutNet; EXTRA=() ;;
      CLCRec) INTERNAL=CLCRecOfficial; EXTRA=(--num_neg 1 --lr 0.001 --reg 0.001 --lr_lambda 0.9 --temp_value 1.0 --clc_num_sample 0.5) ;;
      MetaEmb) INTERNAL=MetaEmbOfficial; EXTRA=(--metaemb_episode_items 64 --metaemb_support 20 --metaemb_query 20 --metaemb_alpha 0.1) ;;
      MTPR) INTERNAL=MTPR; EXTRA=() ;;
    esac
    echo running > "$OUTPUT/status/state"
    CUDA_VISIBLE_DEVICES="$GPU" \
    COLDREC_ROOT="$OUTPUT/stage/coldrec_runtime" \
    PROBLLM_EVAL_CANDIDATE_MODE=group \
    "$PYTHON_BIN" "$SCRIPT_DIR/train_deepmusic_dropoutnet_clcrec_metaemb_mtpr.py" \
      --dataset "$DATASET" --datadir "$OUTPUT/stage/data" \
      --method "$INTERNAL" --backbone_type LightGCN --device cuda \
      --seed "$SEED" --factor_num 200 --epochs 80 --patience 8 \
      --batch_size 4096 --lr 0.001 --reg 0.0001 \
      --n_test_user 2000 --final_n_test_user -1 --test_batch_us 200 \
      --valid_type hybrid --neg_pool warm --output "$OUTPUT/metrics.json" \
      "${EXTRA[@]}" > "$OUTPUT/train.log" 2>&1
    ;;
  GAR|ALDI|GNP|MI-GCN|UCC)
    STAGE="$OUTPUT/stage"
    SEED_DIR="$STAGE/experiments/revision_main/$DATASET/lgn/warm_only/seed_${SEED}"
    mkdir -p "$STAGE/data" "$STAGE/code/checkpoints" "$SEED_DIR"
    ln -s "$DATA_DIR" "$STAGE/data/$DATASET"
    ln -s "$BACKBONE" "$STAGE/code/checkpoints/lgn-revision_${DATASET}_lgn_warm_only_seed${SEED}.pth.tar"
    for name in warm_emb.csv warmup_support.csv convert_dict.pkl; do
      ln -s "$DATA_DIR/$name" "$SEED_DIR/$name"
    done
    echo running > "$OUTPUT/status/state"
    if [[ "$METHOD" == UCC ]]; then
      CUDA_VISIBLE_DEVICES="$GPU" PROBLLM_EVAL_CANDIDATE_MODE=group \
      "$PYTHON_BIN" "$SCRIPT_DIR/evaluate_graph_baselines.py" \
        --root "$STAGE" --dataset "$DATASET" --dataset_key "$DATASET" \
        --model lgn --method ucc --seed "$SEED" --topk 20 \
        --batch_size 128 --lgn_layers 2 --checkpoint "$BACKBONE" \
        --out_method_suffix amazon23 > "$OUTPUT/train.log" 2>&1
      cp "$STAGE/experiments/revision_main/$DATASET/lgn/ucc_amazon23/seed_${SEED}/final_metrics.json" "$OUTPUT/metrics.json"
    elif [[ "$METHOD" == GAR || "$METHOD" == ALDI ]]; then
      INTERNAL=gar_coldrec_reimpl
      [[ "$METHOD" == ALDI ]] && INTERNAL=aldi_coldrec_reimpl
      PROBLLM_ITEM_CONTENT_PATH="$ITEM_CONTENT" \
      PROBLLM_EVAL_CANDIDATE_MODE=group CUDA_VISIBLE_DEVICES="$GPU" \
      "$PYTHON_BIN" "$SCRIPT_DIR/train_aldi_gar.py" \
        --root "$STAGE" --dataset "$DATASET" --dataset_key "$DATASET" \
        --model lgn --method "$INTERNAL" --out_method_name "$INTERNAL" \
        --seed "$SEED" --epochs 80 --batch_size 4096 \
        --eval_batch_size 128 --device cuda --emb_size 200 --lgn_layers 2 \
        --negative_candidates train_items --target_item_policy strict_and_warmup \
        > "$OUTPUT/train.log" 2>&1
      cp "$STAGE/experiments/revision_main/$DATASET/lgn/$INTERNAL/seed_${SEED}/final_metrics.json" "$OUTPUT/metrics.json"
    else
      INTERNAL=gnp_paper_reimpl
      [[ "$METHOD" == MI-GCN ]] && INTERNAL=mi_gcn_paper_reimpl
      PROBLLM_ITEM_CONTENT_PATH="$ITEM_CONTENT" \
      PROBLLM_EVAL_CANDIDATE_MODE=group CUDA_VISIBLE_DEVICES="$GPU" \
      "$PYTHON_BIN" "$SCRIPT_DIR/train_gnp_migcn.py" \
        --root "$STAGE" --dataset "$DATASET" --dataset_key "$DATASET" \
        --model lgn --method "$INTERNAL" --out_method_name "$INTERNAL" \
        --seed "$SEED" --epochs 80 --batch_size 4096 \
        --eval_batch_size 128 --device cuda --hidden_dim 200 --lgn_layers 2 \
        > "$OUTPUT/train.log" 2>&1
      cp "$STAGE/experiments/revision_main/$DATASET/lgn/$INTERNAL/seed_${SEED}/final_metrics.json" "$OUTPUT/metrics.json"
    fi
    ;;
  *)
    echo "unsupported method: $METHOD" >&2
    exit 64
    ;;
esac

sha256sum "$OUTPUT/metrics.json" > "$OUTPUT/status/result_sha256.txt"
