# Ten non-LLM baselines

The Amazon audit evaluates DeepMusic, DropoutNet, CLCRec, MetaEmb, MTPR, GAR, ALDI, GNP, MI-GCN, and UCC with a fixed LightGCN backbone and the shared seed-specific split. The ColdRec dependency is pinned to [`YuanchenBei/ColdRec@18efd24`](https://github.com/YuanchenBei/ColdRec/tree/18efd24ec79b0ac2b5b7b10ebc8703274fc117d1).

[`run_one.sh`](run_one.sh) is the common entry for all ten rows. It prepares the LightGCN embeddings in the format consumed by ColdRec, runs the selected method, applies the audit candidate masks, and writes `metrics.json`.

```bash
git clone https://github.com/YuanchenBei/ColdRec.git /path/to/ColdRec
git -C /path/to/ColdRec checkout 18efd24ec79b0ac2b5b7b10ebc8703274fc117d1

export REPO=/path/to/ProbLLM
export DATA=/path/to/seed_42/data/amazon23_video_games_seed_42
export CHECKPOINT=/path/to/seed_42/lightgcn_backbone.pth.tar
export CONTENT="$DATA/amazon23_video_games_seed_42_item_content.npy"
export COLDREC=/path/to/ColdRec
export OUT=/path/to/seed_42/nonllm

for METHOD in DeepMusic DropoutNet CLCRec MetaEmb MTPR GAR ALDI GNP MI-GCN UCC; do
  bash "$REPO/reproducibility/amazon23_video_games/nonllm_baselines/run_one.sh" \
    "$METHOD" 42 0 "$DATA" "$CHECKPOINT" "$CONTENT" "$COLDREC" "$OUT/$METHOD"
done
```

Use the corresponding seed-specific data directory and LightGCN checkpoint for each of `42`, `2020`, `2021`, `2022`, and `2023`.
