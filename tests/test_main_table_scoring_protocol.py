import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "scripts" / "main_table_scoring_protocol.py"
SPEC = importlib.util.spec_from_file_location("main_table_scoring_protocol", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
CONFIG = REPO_ROOT / "configs" / "main_table_protocol.json"


def load_scorer_module():
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = object
    transformers.AutoTokenizer = object
    score_path = REPO_ROOT / "scripts" / "score_llm_pairwise.py"
    spec = importlib.util.spec_from_file_location("probllm_score_llm_pairwise", score_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    with patch.dict(sys.modules, {"transformers": transformers}):
        spec.loader.exec_module(module)
    return module


SCORER = load_scorer_module()


class MainTableScoringProtocolTest(unittest.TestCase):
    def test_canonical_readouts_are_locked_to_the_protocol(self):
        cite = MODULE.canonical_score_spec(CONFIG, "citeulike_item")
        movie = MODULE.canonical_score_spec(CONFIG, "movielens_item")
        self.assertEqual(cite["score_method"], "next_token")
        self.assertEqual(movie["score_method"], "generate")
        self.assertEqual(cite["max_length"], 1024)
        self.assertEqual(movie["max_length"], 1024)
        self.assertEqual(movie["max_new_tokens"], 8)

    def test_noncanonical_overrides_are_rejected(self):
        movie = MODULE.canonical_score_spec(CONFIG, "movielens_item")
        with self.assertRaisesRegex(ValueError, "cannot be overridden"):
            MODULE.validate_canonical_override(
                movie,
                score_method="next_token",
                max_length=None,
                max_new_tokens=None,
                prompt_template=None,
            )

    def test_prediction_manifest_must_match_the_scoring_spec(self):
        movie = MODULE.canonical_score_spec(CONFIG, "movielens_item")
        manifest = {
            "setting": "movielens_item",
            "score_method": "generate",
            "max_length": 1024,
            "max_new_tokens": 8,
            "prompt_template": "legacy",
        }
        MODULE.validate_prediction_manifest(manifest, movie)
        manifest["max_length"] = 2048
        with self.assertRaisesRegex(ValueError, "does not match"):
            MODULE.validate_prediction_manifest(manifest, movie)

    def test_scorer_locks_and_records_main_table_options(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evaluation = root / "pairs.json"
            evaluation.write_text("[]\n", encoding="utf-8")
            prediction = root / "scores.jsonl"
            prediction.write_text('{"predict":"0.6"}\n', encoding="utf-8")
            args = types.SimpleNamespace(
                setting="movielens_item",
                config=CONFIG,
                score_method=None,
                max_length=None,
                max_new_tokens=None,
                prompt_template=None,
                eval_json=str(evaluation),
                model_name_or_path="base-model",
                adapter_name_or_path="adapter",
            )
            spec = SCORER.resolve_scoring_options(args)
            self.assertEqual(args.score_method, "generate")
            self.assertEqual(args.max_length, 1024)
            SCORER.write_prediction_metadata(args, prediction, total=1, spec=spec)
            metadata = json.loads(Path(f"{prediction}.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["setting"], "movielens_item")
            self.assertEqual(metadata["score_method"], "generate")
            self.assertEqual(metadata["prediction_jsonl_sha256"], SCORER.file_sha256(prediction))


if __name__ == "__main__":
    unittest.main()
