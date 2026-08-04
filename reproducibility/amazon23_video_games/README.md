# Amazon Reviews 2023 Video Games audit

This directory reproduces the dated-new-listing audit reported in Supplementary Tables S10--S11. It contains the dataset builder, the ProbLLM preparation and scoring stages, the four LLM-baseline adaptations, the fixed protocol, and the five-seed metrics used to form the reported mean and standard deviation.

## Fixed protocol

The source is the `Video_Games` category of [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023). Products must have `Date First Available` between 2023-01-01 and 2023-09-30, and a review is retained only when it does not precede that product-specific date. The final vocabulary contains 740 users and 653 products. The five run seeds are `42`, `2020`, `2021`, `2022`, and `2023`.

Each run contains 263 strict-cold, 120 warm-up, and 48 warm target products. The other 222 products are non-target ranking candidates. Overall evaluation ranks all 653 products. Strict-cold evaluation ranks the 263 strict-cold products together with the 222 non-target products; warm-up evaluation analogously ranks 120 plus 222 products. Training positives are removed before ranking.

[`protocol.json`](protocol.json) records the complete fixed configuration.

## 1. Build the dated dataset

Run each seed in a separate output root:

```bash
export REPO=$PWD
export WORK=/path/to/amazon23_audit
export COLDREC=/path/to/ColdRec

for SEED in 42 2020 2021 2022 2023; do
  python reproducibility/amazon23_video_games/scripts/prepare_dated_video_games.py \
    --root "$WORK/seed_${SEED}/project" \
    --coldrec-root "$COLDREC" \
    --dataset "amazon23_video_games_seed_${SEED}" \
    --seed "$SEED"
done
```

The builder reads the raw review and metadata JSONL files through Hugging Face, applies the product-date check, writes all training/validation/test slices, and records counts and provenance in `split_meta.json` and `newlisting_manifest.json`.

For a run directory, use:

```bash
python reproducibility/amazon23_video_games/scripts/validate_protocol.py \
  --data-dir "$WORK/seed_42/project/data/amazon23_video_games_seed_42"
```

## 2. Build ProbLLM inputs

The item text is the title plus category, truncated to 240 and 160 characters. Histories use at most 20 training-visible products and 3,000 characters. SFT uses at most 1,200 balanced examples, with leave-one-out positive histories and negatives drawn from training-visible products.

```bash
export SEED=42
export DATA="$WORK/seed_${SEED}/project/data/amazon23_video_games_seed_${SEED}"
export RUN="$WORK/seed_${SEED}/probllm"
export MODEL=/path/to/Llama-2-7b-hf

python reproducibility/amazon23_video_games/scripts/prepare_probllm_inputs.py \
  --data-dir "$DATA" --llama-data-dir "$RUN/llama_data" \
  --seed "$SEED" --max-samples 1200 --history-items 20 --leave-one-out-sft

python reproducibility/amazon23_video_games/scripts/configure_lora.py \
  --run-root "$RUN" --base-model "$MODEL" --max-samples 1200 --seed "$SEED"

llamafactory-cli train "$RUN/train_lora.yaml"
```

Extract the LLM representations and build the TF-IDF/SVD mean-profile Top-50 candidate pairs:

```bash
python reproducibility/amazon23_video_games/scripts/extract_llm_embeddings.py \
  --model_dir "$MODEL" --adapter_model_path "$RUN/adapter" \
  --dataset "amazon23_video_games_seed_${SEED}" --data_dir "$DATA" --batch_size 64

python reproducibility/amazon23_video_games/scripts/build_tfidf_candidates.py \
  --data-dir "$DATA" --dataset "amazon23_video_games_seed_${SEED}" \
  --mode profile --topk 50 \
  --output-csv "$RUN/candidates_top50.csv" \
  --diagnostics-json "$RUN/candidates_top50.meta.json"

python reproducibility/amazon23_video_games/scripts/build_candidate_prompts.py \
  --data-dir "$DATA" --candidate-csv "$RUN/candidates_top50.csv" \
  --output-json "$RUN/prompts.json"

CUDA_VISIBLE_DEVICES=0 python reproducibility/amazon23_video_games/scripts/score_probllm_pairs.py \
  --model_name_or_path "$MODEL" --adapter_name_or_path "$RUN/adapter" \
  --eval_json "$RUN/prompts.json" --save_name "$RUN/scores.jsonl" \
  --mode tallrec --batch_size 64 --max_length 1024 \
  --score_method next_token --torch_dtype float16 \
  --prompt_template legacy --omit_prompt_output

python reproducibility/amazon23_video_games/scripts/build_pseudo_edges.py \
  --side item --candidate-csv "$RUN/candidates_top50.csv" \
  --predictions "$RUN/scores.jsonl" --output-dir "$RUN/selection" \
  --k 50 --taus=0.484 --prefix tfidf_profile_k50
```

## 3. Train the downstream LightGCN

Place or link the seed-specific dataset directory at `data/amazon23_video_games_seed_<seed>` in the repository. Run the fixed validation-selected setting with the matching seed-specific pseudo-edge file:

```bash
export DATASET="amazon23_video_games_seed_${SEED}"
export EDGES="$RUN/selection/tfidf_profile_k50_top50_tau_0p484.csv"

cd FinalUpdate
PROBLLM_EVAL_CANDIDATE_MODE=group \
FINALUPDATE_VALID_EVERY=1 \
FINALUPDATE_BEST_METRIC=overall_ndcg@20 \
CUDA_VISIBLE_DEVICES=0 \
python main_best.py \
  --dataset "$DATASET" --seed "$SEED" --model lgn --load 0 \
  --epochs 120 --bpr_batch 4096 --testbatch 128 \
  --file_name "amazon23_probllm_seed_${SEED}" \
  --extended_file "$EDGES" \
  --graph_cache "amazon23_probllm_seed_${SEED}.npz" \
  --rwft_weighted 1 --rwft_beta 0.3 \
  --caga_gamma 0.1 --caga_k0 5 --caga_target_object item \
  --caga_lambda0 1 --caga_mu2 1 --sim_prob_column probability
```

Run the same steps for all five seeds. The validation selector and frozen-test aggregator accept the resulting grid layout:

```bash
python reproducibility/amazon23_video_games/scripts/select_probllm_validation.py \
  --grid-dir /path/to/grid --output /path/to/grid/validation_selection.json

python reproducibility/amazon23_video_games/scripts/aggregate_probllm_test.py \
  --grid-dir /path/to/grid \
  --selection /path/to/grid/validation_selection.json \
  --output /path/to/grid/selected_test_summary.json
```

## 4. LLM baselines and results

The four baseline repositories, fixed revisions, adaptations, and commands are listed in [`llm_baselines/README.md`](llm_baselines/README.md).

The ten non-LLM baseline implementations and common run entry are listed in [`nonllm_baselines/README.md`](nonllm_baselines/README.md).

[`results/raw_metrics.csv`](results/raw_metrics.csv) contains every seed-level Recall@20 and NDCG@20 value for ten non-LLM baselines, four LLM baselines, and ProbLLM. [`results/reported_summary.json`](results/reported_summary.json) is the corresponding mean and sample standard deviation over the five seeds.
