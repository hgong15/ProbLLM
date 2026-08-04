import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reproducibility" / "amazon23_video_games"
SEEDS = {42, 2020, 2021, 2022, 2023}


def load_rows():
    with (AUDIT / "results" / "raw_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        return list(csv.DictReader(handle))


def mean_sd(rows, method, split, metric):
    selected = [
        row
        for row in rows
        if row["method"] == method and row["split"] == split
    ]
    assert {int(row["seed"]) for row in selected} == SEEDS
    values = [float(row[metric]) for row in selected]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def test_protocol_counts_and_fixed_setting():
    protocol = json.loads((AUDIT / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["dataset"]["category"] == "Video_Games"
    assert protocol["dataset"]["users"] == 740
    assert protocol["dataset"]["items"] == 653
    assert protocol["split_protocol"]["target_items"] == {
        "strict_cold": 263,
        "warmup": 120,
        "warm": 48,
    }
    assert protocol["split_protocol"]["non_target_candidate_items"] == 222
    assert protocol["split_protocol"]["candidate_items"] == {
        "overall": 653,
        "strict_cold": 485,
        "warmup": 342,
    }
    assert protocol["probllm"]["retrieval_topk"] == 50
    assert protocol["probllm"]["score_threshold"] == 0.484
    assert protocol["probllm"]["rwft_beta"] == 0.3
    assert protocol["probllm"]["caga_gamma"] == 0.1
    assert protocol["probllm"]["caga_lambda0"] == 1.0
    assert protocol["probllm"]["caga_mu2"] == 1.0
    assert protocol["probllm"]["caga_target_object"] == "item"
    assert protocol["probllm"]["downstream_epochs"] == 120


def test_four_baseline_repositories_and_entries_exist():
    manifest = json.loads(
        (AUDIT / "llm_baselines" / "manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest) == {"TALLRec", "Wang-Aug", "LLMRec", "DMRec-M"}
    assert manifest["TALLRec"]["upstream_revision"].startswith("c1db29c")
    assert manifest["LLMRec"]["upstream_revision"].startswith("169f361")
    assert manifest["DMRec-M"]["upstream_revision"].startswith("58ff302")
    for details in manifest.values():
        relative = details["adaptation"]
        assert (AUDIT / "llm_baselines" / relative).is_file()


def test_reported_amazon_means_and_sample_sd():
    rows = load_rows()
    assert len(rows) == 15 * 5 * 3
    methods = {row["method"] for row in rows}
    assert len(methods) == 15

    expected = {
        "ProbLLM": {
            "overall": ((0.2003, 0.0074), (0.0891, 0.0043)),
            "strict_cold": ((0.2930, 0.0196), (0.1368, 0.0087)),
            "warmup": ((0.3680, 0.0305), (0.1703, 0.0068)),
        },
        "TALLRec": {
            "overall": ((0.1085, 0.0254), (0.0431, 0.0062)),
            "strict_cold": ((0.1467, 0.0196), (0.0603, 0.0063)),
            "warmup": ((0.3306, 0.0314), (0.1278, 0.0070)),
        },
        "Wang-Aug": {
            "overall": ((0.0617, 0.0258), (0.0249, 0.0122)),
            "strict_cold": ((0.0532, 0.0308), (0.0243, 0.0156)),
            "warmup": ((0.2114, 0.1035), (0.0827, 0.0490)),
        },
        "LLMRec": {
            "overall": ((0.1182, 0.0243), (0.0441, 0.0139)),
            "strict_cold": ((0.1930, 0.0487), (0.0894, 0.0268)),
            "warmup": ((0.3288, 0.0192), (0.1434, 0.0094)),
        },
        "DMRec-M": {
            "overall": ((0.0788, 0.0429), (0.0310, 0.0190)),
            "strict_cold": ((0.0971, 0.0320), (0.0397, 0.0128)),
            "warmup": ((0.2370, 0.0963), (0.1027, 0.0519)),
        },
    }
    for method, splits in expected.items():
        for split, (recall_expected, ndcg_expected) in splits.items():
            recall = mean_sd(rows, method, split, "recall@20")
            ndcg = mean_sd(rows, method, split, "ndcg@20")
            assert tuple(round(value, 4) for value in recall) == recall_expected
            assert tuple(round(value, 4) for value in ndcg) == ndcg_expected


def test_committed_summary_matches_raw_metrics():
    rows = load_rows()
    summary = json.loads(
        (AUDIT / "results" / "reported_summary.json").read_text(encoding="utf-8")
    )
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["split"], "recall@20")].append(
            float(row["recall@20"])
        )
        grouped[(row["method"], row["split"], "ndcg@20")].append(
            float(row["ndcg@20"])
        )
    for (method, split, metric), values in grouped.items():
        entry = summary["metrics"][method][split][metric]
        assert math.isclose(entry["mean"], sum(values) / len(values))
