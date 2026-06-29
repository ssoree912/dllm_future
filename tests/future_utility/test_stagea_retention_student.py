from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from future_utility.records import RecordSchemaError
from tests.future_utility.test_stagea_retention_features import _retention_label, _runtime_features


class StageARetentionStudentTests(unittest.TestCase):
    def test_training_saves_attention_free_checkpoint_and_beats_random_topk(self) -> None:
        # Given: a Todo 2 retention-feature artifact with deterministic labels.
        from future_utility.stagea_retention_features import FEATURE_CONTRACT, save_stagea_retention_feature_artifact
        from future_utility.stagea_retention_student import (
            DEFAULT_RETENTION_FEATURE_DIM,
            StageARetentionStudentScorer,
            evaluate_stagea_retention_student,
            train_stagea_retention_student,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            features = root / "features"
            out = root / "student"
            features.mkdir()
            save_stagea_retention_feature_artifact(_retention_label(), features / "label.pt", runtime_feature_state=_runtime_features())

            # When: the deployable retention student trains and evaluates from the feature artifact.
            train_metrics = train_stagea_retention_student(features, out, epochs=80, device="cpu", seed=11)
            eval_metrics = evaluate_stagea_retention_student(out, features, retention=0.50)
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            scorer = StageARetentionStudentScorer.from_pretrained(out)
            scores = scorer.score_candidates(features=_runtime_features())

        # Then: config is deployable, uses the Todo 2 contract, and learns above random overlap.
        self.assertEqual(train_metrics["checkpoint_schema"], "stagea_retention_student_v1")
        self.assertEqual(config["feature_dim"], DEFAULT_RETENTION_FEATURE_DIM)
        self.assertEqual(config["uses_attention_at_inference"], False)
        self.assertEqual(config["uses_fresh_cache_at_inference"], False)
        self.assertEqual(tuple(config["feature_contract"]), FEATURE_CONTRACT)
        forbidden = {"drift", "fresh_key_states", "fresh_value_states", "fresh_cache", "current_attention"}
        self.assertTrue(forbidden.isdisjoint(set(config["feature_contract"])))
        self.assertEqual(tuple(scores.shape), (2, 3))
        self.assertGreater(eval_metrics["student_topk_overlap"], eval_metrics["random_topk_overlap"])

    def test_loss_ignores_unobserved_target_changes(self) -> None:
        # Given: two targets differ only where observed_mask is false.
        from future_utility.stagea_retention_student import stagea_retention_student_loss

        pred = torch.tensor([[0.3, 1.0, -2.0], [0.4, 0.1, 3.0]], dtype=torch.float32)
        target_a = torch.tensor([[2.0, 3.0, 99.0], [5.0, 4.0, -50.0]], dtype=torch.float32)
        target_b = torch.tensor([[2.0, 3.0, -99.0], [5.0, 4.0, 50.0]], dtype=torch.float32)
        observed = torch.tensor([[True, True, False], [True, True, False]], dtype=torch.bool)

        # When: the listwise/ranking/top-k loss is computed.
        loss_a = stagea_retention_student_loss(pred, target_a, observed)
        loss_b = stagea_retention_student_loss(pred, target_b, observed)

        # Then: unobserved target values have no effect.
        torch.testing.assert_close(loss_a, loss_b)

    def test_training_rejects_all_false_observed_mask(self) -> None:
        # Given: a Todo 2 feature artifact whose observed mask contains no labels.
        from future_utility.stagea_retention_features import save_stagea_retention_feature_artifact
        from future_utility.stagea_retention_student import train_stagea_retention_student

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            features = root / "features"
            features.mkdir()
            path = features / "bad.pt"
            save_stagea_retention_feature_artifact(_retention_label(), path, runtime_feature_state=_runtime_features())
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["observed_mask"] = torch.zeros((2, 3), dtype=torch.bool)
            torch.save(payload, path)

            # When / Then: training rejects the malformed observed mask.
            with self.assertRaises(RecordSchemaError) as error:
                train_stagea_retention_student(features, root / "student", epochs=1)
        self.assertIn("observed_mask", str(error.exception))

    def test_malformed_checkpoint_rejects(self) -> None:
        # Given: checkpoint directories with bad schema and bad feature dimension.
        from future_utility.stagea_retention_student import StageARetentionStudentScorer

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            bad_schema = root / "bad-schema"
            bad_dim = root / "bad-dim"
            for checkpoint in (bad_schema, bad_dim):
                checkpoint.mkdir()
                torch.save({}, checkpoint / "pytorch_model.bin")
            (bad_schema / "config.json").write_text(
                json.dumps({"checkpoint_schema": "wrong", "feature_dim": 8, "feature_contract": []}),
                encoding="utf-8",
            )
            (bad_dim / "config.json").write_text(
                json.dumps(
                    {
                        "checkpoint_schema": "stagea_retention_student_v1",
                        "feature_dim": 9,
                        "scorer_dim": 32,
                        "layer_indices": [0],
                        "uses_attention_at_inference": False,
                        "uses_fresh_cache_at_inference": False,
                        "feature_contract": [
                            "importance_proxy",
                            "importance_variance_proxy",
                            "importance_slope_proxy",
                            "frontier_distance",
                            "cache_age",
                            "last_refresh_step",
                            "absolute_position",
                            "block_index",
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # When / Then: malformed checkpoint configs fail before scoring.
            with self.assertRaises(RecordSchemaError) as schema_error:
                StageARetentionStudentScorer.from_pretrained(bad_schema)
            with self.assertRaises(RecordSchemaError) as dim_error:
                StageARetentionStudentScorer.from_pretrained(bad_dim)
        self.assertIn("checkpoint_schema", str(schema_error.exception))
        self.assertIn("feature_dim", str(dim_error.exception))

    def test_rejects_over_budget_decision_cost(self) -> None:
        # Given: valid features and a patched decision timer that exceeds the budget.
        from future_utility.stagea_retention_features import save_stagea_retention_feature_artifact
        from future_utility.stagea_retention_student import train_stagea_retention_student

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            features = root / "features"
            features.mkdir()
            save_stagea_retention_feature_artifact(_retention_label(), features / "label.pt", runtime_feature_state=_runtime_features())

            # When / Then: the public trainer rejects over-budget inference cost.
            with patch("future_utility.stagea_retention_student.perf_counter", side_effect=(0.0, 1.0)):
                with self.assertRaises(RecordSchemaError) as error:
                    train_stagea_retention_student(features, root / "student", epochs=1)
        self.assertIn("decision_cost_fraction_of_saved_retention_compute", str(error.exception))


if __name__ == "__main__":
    unittest.main()
