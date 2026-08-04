import hashlib
import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
EDGE_BUILDER = REPO_ROOT / "scripts" / "build_main_table_pseudo_edges.py"
LAUNCHER = REPO_ROOT / "scripts" / "run_main_table_finalupdate.sh"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MainTableProvenanceIntegrationTest(unittest.TestCase):
    def test_verified_edges_are_accepted_by_the_dry_run_launcher(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            data_dir.mkdir()
            with (data_dir / "convert_dict.pkl").open("wb") as handle:
                pickle.dump(
                    {
                        "cold_object": "item",
                        "strict_cold_item": [2],
                        "warmup_item": [],
                    },
                    handle,
                )
            (data_dir / "warm_emb.csv").write_text("user,item\n0,0\n", encoding="utf-8")
            candidates = root / "candidates.csv"
            candidates.write_text(
                "user,item,entity_type\n0,2,strict_cold\n1,2,strict_cold\n",
                encoding="utf-8",
            )
            candidates.with_suffix(".meta.json").write_text(
                json.dumps(
                    {
                        "method": "paper_style_llm_mapped_embedding_topk",
                        "filter_source": "llm",
                        "filter_source_requested": "llm",
                        "cold_object": "item",
                        "topk": 20,
                        "output_csv": str(candidates),
                    }
                ),
                encoding="utf-8",
            )
            predictions = root / "predictions.jsonl"
            predictions.write_text(
                "\n".join(
                    json.dumps(record)
                    for record in (
                        {"predict": "0.5", "user_id": 0, "item_id": 2},
                        {"predict": "0.6", "user_id": 1, "item_id": 2},
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            Path(f"{predictions}.meta.json").write_text(
                json.dumps(
                    {
                        "setting": "movielens_item",
                        "score_method": "generate",
                        "max_length": 1024,
                        "max_new_tokens": 8,
                        "prompt_template": "legacy",
                        "eval_json_sha256": "fixture",
                        "prediction_jsonl_sha256": sha256(predictions),
                    }
                ),
                encoding="utf-8",
            )
            output = root / "pseudo.csv"
            subprocess.run(
                [
                    sys.executable,
                    str(EDGE_BUILDER),
                    "--setting", "movielens_item",
                    "--candidate-csv", str(candidates),
                    "--prediction-jsonl", str(predictions),
                    "--data-dir", str(data_dir),
                    "--output-csv", str(output),
                ],
                check=True,
            )
            completed = subprocess.run(
                [
                    "bash", str(LAUNCHER),
                    "--setting", "movielens_item", "--seed", "42", "--model", "lgn",
                    "--edge-file", str(output), "--edge-summary", str(output.with_suffix(".summary.json")),
                    "--init-checkpoint", str(root / "warm.ckpt"), "--data-root", str(root / "raw"),
                    "--runroot", str(root / "run"), "--output-root", str(root / "output"), "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("validated_pseudo_edge_summary", completed.stdout)


if __name__ == "__main__":
    unittest.main()
