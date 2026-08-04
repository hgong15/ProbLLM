import importlib.util
import csv
import json
import math
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:  # The protocol-only tests still run in lightweight environments.
    torch = None


REPO_ROOT = Path(__file__).resolve().parents[1]
CAGA_PATH = REPO_ROOT / "FinalUpdate" / "caga.py"
if torch is not None:
    SPEC = importlib.util.spec_from_file_location("probllm_caga", CAGA_PATH)
    CAGA = importlib.util.module_from_spec(SPEC)
    assert SPEC.loader is not None
    SPEC.loader.exec_module(CAGA)

    FILTER_PATH = REPO_ROOT / "scripts" / "build_paper_style_llm_candidates.py"
    FILTER_SPEC = importlib.util.spec_from_file_location(
        "probllm_candidate_filter", FILTER_PATH
    )
    FILTER = importlib.util.module_from_spec(FILTER_SPEC)
    assert FILTER_SPEC.loader is not None
    FILTER_SPEC.loader.exec_module(FILTER)
else:
    CAGA = None
    FILTER = None

EDGE_BUILDER_PATH = REPO_ROOT / "scripts" / "build_main_table_pseudo_edges.py"
EDGE_SPEC = importlib.util.spec_from_file_location(
    "probllm_main_table_edge_builder", EDGE_BUILDER_PATH
)
EDGE_BUILDER = importlib.util.module_from_spec(EDGE_SPEC)
assert EDGE_SPEC.loader is not None
EDGE_SPEC.loader.exec_module(EDGE_BUILDER)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class CagaObjectiveTest(unittest.TestCase):
    def test_matches_softmax_stop_gradient_alignment_formula(self):
        target = torch.tensor([[0.0, 0.0]], requires_grad=True)
        counterparts = torch.tensor([[1.0, 0.0], [0.0, 2.0]], requires_grad=True)
        neighbor_ids = torch.tensor([[0, 1]])
        scores = torch.tensor([[0.0, 1.0]])
        mask = torch.tensor([[True, True]])
        degrees = torch.tensor([2.0])

        loss = CAGA.caga_alignment_loss(
            target,
            counterparts,
            neighbor_ids,
            scores,
            mask,
            degrees,
            gamma=0.5,
            lambda0=2.0,
            reduction="sum",
        )

        attention = torch.softmax(scores, dim=1)
        aggregate = attention[0, 0] * counterparts.detach()[0] + attention[0, 1] * counterparts.detach()[1]
        expected = 2.0 * math.exp(-1.0) * torch.sum(aggregate ** 2)
        self.assertTrue(torch.allclose(loss.detach(), expected, atol=1e-7))

        loss.backward()
        self.assertIsNotNone(target.grad)
        self.assertGreater(float(target.grad.abs().sum()), 0.0)
        self.assertIsNone(counterparts.grad)

    def test_observed_degree_is_not_normalized_by_k0(self):
        target = torch.tensor([[0.0]])
        counterparts = torch.tensor([[1.0]])
        common = dict(
            target_embeddings=target,
            counterpart_embeddings=counterparts,
            neighbor_ids=torch.tensor([[0]]),
            confidence_scores=torch.tensor([[1.0]]),
            neighbor_mask=torch.tensor([[True]]),
            gamma=0.5,
            lambda0=1.0,
            reduction="sum",
        )
        degree_zero = CAGA.caga_alignment_loss(
            observed_degrees=torch.tensor([0.0]), **common
        )
        degree_four = CAGA.caga_alignment_loss(
            observed_degrees=torch.tensor([4.0]), **common
        )
        self.assertAlmostEqual(
            float(degree_four / degree_zero), math.exp(-2.0), places=6
        )

    def test_ranking_mask_contains_training_positives_only(self):
        finalupdate = str(REPO_ROOT / "FinalUpdate")
        sys.path.insert(0, finalupdate)
        original_argv = sys.argv
        sys.argv = [sys.argv[0]]
        try:
            import dataloader

            loader = object.__new__(dataloader.Loader)
            loader.observed_train_by_user = [{1, 2}]
            # The current validation/test ground truth must not affect the
            # exclusion set; only the two training positives are masked.
            excluded = loader.get_exclude_pair((0, 0), {0: [2, 3]})
            self.assertEqual(set(excluded[:, 1].tolist()), {1, 2})
        finally:
            sys.argv = original_argv
            sys.path.remove(finalupdate)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class CandidateEmbeddingInterfaceTest(unittest.TestCase):
    def write_embeddings(self, root, user, item):
        user_path = root / "user.npy"
        item_path = root / "item.npy"
        np.save(user_path, np.asarray(user, dtype=np.float32))
        np.save(item_path, np.asarray(item, dtype=np.float32))
        return user_path, item_path

    def test_external_embeddings_use_common_filter_interface(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            user_path, item_path = self.write_embeddings(
                root,
                [[3.0, 4.0], [0.0, 2.0]],
                [[1.0, 0.0], [0.0, 5.0], [1.0, 1.0]],
            )
            args = SimpleNamespace(
                filter_source="external",
                user_external_emb=str(user_path),
                item_external_emb=str(item_path),
                normalize_external=True,
            )
            user, item, provenance = FILTER.load_filter_embeddings(
                args, root, torch.device("cpu")
            )
            self.assertEqual(tuple(user.shape), (2, 2))
            self.assertEqual(tuple(item.shape), (3, 2))
            self.assertTrue(
                torch.allclose(
                    torch.linalg.vector_norm(user, dim=1), torch.ones(2)
                )
            )
            self.assertEqual(provenance[0]["encoder"], "external")
            self.assertEqual(
                provenance[0]["projection"], "identity/precomputed common space"
            )

    def test_external_source_requires_explicit_pair(self):
        args = SimpleNamespace(
            filter_source="external",
            user_external_emb=None,
            item_external_emb=None,
            normalize_external=False,
        )
        with self.assertRaisesRegex(ValueError, "requires --user_external_emb"):
            FILTER.load_filter_embeddings(args, Path("."), torch.device("cpu"))

    def test_aldi_alias_and_dimension_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            user_path, item_path = self.write_embeddings(
                root,
                [[1.0, 2.0]],
                [[1.0, 2.0, 3.0]],
            )
            args = SimpleNamespace(
                filter_source="aldi",
                user_external_emb=str(user_path),
                item_external_emb=str(item_path),
                normalize_external=False,
            )
            with self.assertRaisesRegex(ValueError, "dimensions differ"):
                FILTER.load_filter_embeddings(args, root, torch.device("cpu"))

    def test_external_interface_builds_topk_and_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "cold_item_val.csv").write_text(
                "user,item\n0,1\n", encoding="utf-8"
            )
            (data_dir / "cold_item_test.csv").write_text(
                "user,item\n", encoding="utf-8"
            )
            (data_dir / "warmup_val.csv").write_text(
                "user,item\n", encoding="utf-8"
            )
            (data_dir / "warmup_test.csv").write_text(
                "user,item\n", encoding="utf-8"
            )
            (data_dir / "warm_emb.csv").write_text(
                "user,item\n0,0\n1,0\n", encoding="utf-8"
            )
            user_path, item_path = self.write_embeddings(
                root,
                [[1.0, 0.0], [0.0, 1.0], [0.5, 0.0]],
                [[0.0, 1.0], [1.0, 0.0]],
            )
            output = root / "candidates.csv"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "build_paper_style_llm_candidates.py"),
                    "--data_dir",
                    str(data_dir),
                    "--cold_object",
                    "item",
                    "--filter_source",
                    "external",
                    "--user_external_emb",
                    str(user_path),
                    "--item_external_emb",
                    str(item_path),
                    "--topk",
                    "2",
                    "--device",
                    "cpu",
                    "--output_csv",
                    str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["user"]) for row in rows], [0, 2])
            metadata = json.loads(
                output.with_suffix(".meta.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["filter_source"], "external")
            self.assertEqual(metadata["embedding_provenance"][0]["user_shape"], [3, 2])


class MainTableProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(
            (REPO_ROOT / "configs" / "main_table_protocol.json").read_text(
                encoding="utf-8"
            )
        )

    def test_shared_paper_values(self):
        shared = self.protocol["shared"]
        self.assertEqual(shared["warmup_k"], 5)
        self.assertEqual(shared["history_length"], 20)
        self.assertEqual(shared["embedding_dimension"], 200)
        self.assertEqual(shared["lightgcn_layers"], 2)
        self.assertEqual(shared["caga_lambda0"], 1.0)
        self.assertEqual(shared["caga_mu2"], 1.0)

    def test_setting_specific_paper_values(self):
        expected = {
            "citeulike_item": (50, 0.002, 1.0, 0.01, "item", 100, 5e-5),
            "movielens_item": (20, 0.5, 0.8, 0.05, "item", 100, 1e-3),
            "movielens_user": (50, 0.7, 0.8, 0.3, "user", 100, 1e-3),
            "bookcrossing_user": (50, 0.2, 0.8, 1.0, "user", 100, 1e-3),
        }
        for name, values in expected.items():
            setting = self.protocol["settings"][name]
            actual = (
                setting["candidate_budget"],
                setting["threshold"],
                setting["rwft_beta"],
                setting["caga_gamma"],
                setting["caga_target_object"],
                setting["final_epochs"],
                setting["final_learning_rate"],
            )
            self.assertEqual(actual, values)
            self.assertEqual(
                setting["reliability_encoding"],
                "direct bounded pairwise confidence score",
            )
            self.assertNotIn("score_prior", setting)
            self.assertEqual(setting["filter_source"], "llm")

    def test_canonical_edge_builder_uses_strict_threshold_and_direct_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            data_dir.mkdir()
            with (data_dir / "convert_dict.pkl").open("wb") as handle:
                pickle.dump(
                    {
                        "cold_object": "item",
                        "strict_cold_item": [2],
                        "warmup_item": [3],
                    },
                    handle,
                )
            (data_dir / "warm_emb.csv").write_text(
                "user,item\n0,0\n", encoding="utf-8"
            )
            candidates = root / "candidates.csv"
            candidates.write_text(
                "user,item,entity_type\n"
                "0,2,strict_cold\n"
                "1,2,strict_cold\n"
                "0,3,warmup\n",
                encoding="utf-8",
            )
            candidates.with_suffix(".meta.json").write_text(
                json.dumps(
                    {
                        "method": "paper_llm_filter",
                        "filter_source": "llm",
                        "filter_source_requested": "llm",
                        "cold_object": "item",
                        "topk": 20,
                        "embedding_provenance": [
                            {
                                "encoder": "llm",
                                "projection": "canonical candidate filter",
                            }
                        ],
                        "output_csv": str(candidates),
                    }
                ),
                encoding="utf-8",
            )
            predictions = root / "predictions.jsonl"
            predictions.write_text(
                '\n'.join(
                    json.dumps({"predict": value, "user_id": user, "item_id": item})
                    for value, user, item in (("0.5", 0, 2), ("0.6", 1, 2), ("0.002", 0, 3))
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
                        "prediction_jsonl_sha256": EDGE_BUILDER.file_sha256(predictions),
                    }
                ),
                encoding="utf-8",
            )
            output = root / "pseudo.csv"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "build_main_table_pseudo_edges.py"),
                    "--setting",
                    "movielens_item",
                    "--candidate-csv",
                    str(candidates),
                    "--prediction-jsonl",
                    str(predictions),
                    "--data-dir",
                    str(data_dir),
                    "--output-csv",
                    str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["user"], rows[0]["item"]), ("1", "2"))
            self.assertEqual(float(rows[0]["probability"]), 0.6)
            summary = json.loads(
                output.with_suffix(".summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["protocol_filter_source"], "llm")
            self.assertEqual(summary["candidate_filter_source"], "llm")
            self.assertTrue(summary["filter_source_matches_protocol"])
            self.assertEqual(
                summary["candidate_provenance"]["embedding_provenance"][0]["encoder"], "llm"
            )

    def test_canonical_edge_builder_rejects_unverified_provenance_and_alignment(self):
        setting = self.protocol["settings"]["movielens_item"]
        with self.assertRaisesRegex(ValueError, "filter_source"):
            EDGE_BUILDER.validate_candidate_provenance(
                {"filter_source": "external", "cold_object": "item", "topk": 20},
                setting,
                "candidates.csv",
            )
        with self.assertRaisesRegex(ValueError, "Prediction/candidate mismatch"):
            EDGE_BUILDER.validate_prediction_alignment(
                [{"user": "0", "item": "2"}],
                [{"score": 0.6, "user": 0, "item": 3}],
            )

    def test_user_candidates_must_be_training_visible_warm_items(self):
        setting = self.protocol["settings"]["movielens_user"]
        para = {
            "strict_cold_user": [7],
            "warmup_user": [],
            "mixed_warm_item": [4],
            # Item 5 appears outside the training graph and must not be
            # admitted merely because it occurs in the broader warm slice.
            "warm_item": [4, 5],
        }
        with self.assertRaisesRegex(ValueError, "not in the warm-item universe"):
            EDGE_BUILDER.validate_candidates(
                [{"user": "7", "item": "5", "entity_type": "strict_cold"}],
                setting,
                para,
                observed_pairs=set(),
            )


if __name__ == "__main__":
    unittest.main()
