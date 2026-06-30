from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tests.future_utility.test_stageb_refresh_records import _stageb_artifact


class StageBRefreshStudentTests(unittest.TestCase):
    def test_trains_signed_student_with_negative_labels_and_observed_mask(self) -> None:
        # Given: Stage-B labels include harmful refresh examples and one unobserved candidate.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_refresh_student import (
            stageb_refresh_student_loss,
            train_stageb_refresh_student,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            out = root / "student"
            labels.mkdir()
            artifact = _stageb_artifact()
            save_stageb_refresh_artifact(artifact, labels / "label.pt")

            # When: the smoke trainer fits from synthetic cheap features only.
            metrics = train_stageb_refresh_student(
                labels,
                out,
                epochs=20,
                batch_size=1,
                device="cpu",
                features_source="synthetic-smoke",
                seed=3,
            )
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))

        # Then: negative labels are counted, unobserved labels are excluded, and config is attention-free.
        self.assertGreater(metrics["negative_label_count"], 0)
        self.assertEqual(metrics["observed_entry_count"], 3)
        self.assertEqual(metrics["unobserved_entry_count"], 1)
        self.assertEqual(metrics["epochs"], 20)
        self.assertEqual(metrics["batch_size"], 1)
        self.assertEqual(metrics["optimizer_steps"], 20)
        self.assertEqual(metrics["uses_attention_at_inference"], False)
        self.assertEqual(config["uses_attention_at_inference"], False)
        forbidden = {"candidate_fresh_hidden", "fresh_key_states", "fresh_value_states", "attention_map"}
        self.assertTrue(forbidden.isdisjoint(set(config["feature_contract"])))

        # Given / When: two targets differ only at an unobserved entry.
        pred = torch.tensor([[0.0, 0.5], [1.0, -1.0]], dtype=torch.float32)
        target_a = torch.tensor([[-1.0, 1.0], [0.5, 99.0]], dtype=torch.float32)
        target_b = torch.tensor([[-1.0, 1.0], [0.5, -99.0]], dtype=torch.float32)
        observed = torch.tensor([[True, True], [True, False]], dtype=torch.bool)
        loss_a = stageb_refresh_student_loss(pred, target_a, observed)
        loss_b = stageb_refresh_student_loss(pred, target_b, observed)

        # Then: the unobserved label has no influence on the composite loss.
        torch.testing.assert_close(loss_a, loss_b)

    def test_rejects_expensive_fresh_candidate_features_and_over_budget_cost(self) -> None:
        # Given: a Stage-B artifact attempts to smuggle expensive fresh-candidate state.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_student import (
            StageBDecisionCost,
            validate_stageb_student_feature_payload,
            validate_stageb_student_inference_cost,
        )

        payload = _stageb_artifact().to_payload()
        payload["candidate_fresh_hidden"] = torch.ones((2, 2, 4), dtype=torch.float32)

        # When / Then: inference feature validation fails closed on expensive tensors.
        with self.assertRaises(RecordSchemaError) as feature_error:
            validate_stageb_student_feature_payload(payload)
        self.assertIn("candidate_fresh_hidden", str(feature_error.exception))

        # When / Then: over-budget decision cost is rejected at the same public guard.
        with self.assertRaises(RecordSchemaError) as cost_error:
            validate_stageb_student_inference_cost(
                StageBDecisionCost(
                    decision_seconds=0.006,
                    saved_refresh_compute_seconds=0.1,
                )
            )
        self.assertIn("decision_cost_fraction_of_saved_refresh_compute", str(cost_error.exception))

    def test_loads_saved_student_checkpoint_for_inference(self) -> None:
        # Given: a saved Stage-B student checkpoint and a tiny feature tensor.
        from future_utility.stageb_refresh_student import (
            DEFAULT_FEATURE_DIM,
            FEATURE_CONTRACT,
            StageBRefreshStudentScorer,
            StageBStudentFeatures,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=(0, 1))
            features = StageBStudentFeatures(
                values=torch.ones((2, 3, DEFAULT_FEATURE_DIM), dtype=torch.float32),
                layer_indices=torch.tensor([0, 1], dtype=torch.long),
            )
            expected = scorer.score_candidates(features=features)
            scorer.save_pretrained(root, {"stage": "B"})

            # When: the checkpoint is loaded through the public inference path.
            loaded = StageBRefreshStudentScorer.from_pretrained(root)
            actual = loaded.score_candidates(features=features)

        # Then: loaded weights reproduce the same candidate scores.
        self.assertEqual(FEATURE_CONTRACT, ("changed_context_exposure", "reader_sensitivity", "exposure_sensitivity_product"))
        torch.testing.assert_close(actual, expected)

    def test_rejects_malformed_checkpoint_schema_and_feature_dimension(self) -> None:
        # Given: saved Stage-B student checkpoints with malformed inference metadata.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_student import (
            DEFAULT_FEATURE_DIM,
            StageBRefreshStudentScorer,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            bad_schema = root / "bad-schema"
            bad_dim = root / "bad-dim"
            bad_contract = root / "bad-contract"
            bad_json = root / "bad-json"
            bad_layer = root / "bad-layer"
            scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=(0, 1))
            scorer.save_pretrained(bad_schema, {"stage": "B"})
            scorer.save_pretrained(bad_dim, {"stage": "B"})
            scorer.save_pretrained(bad_contract, {"stage": "B"})
            scorer.save_pretrained(bad_json, {"stage": "B"})
            scorer.save_pretrained(bad_layer, {"stage": "B"})
            schema_config = json.loads((bad_schema / "config.json").read_text(encoding="utf-8"))
            schema_config["checkpoint_schema"] = "stageb_refresh_student_v0"
            (bad_schema / "config.json").write_text(json.dumps(schema_config), encoding="utf-8")
            dim_config = json.loads((bad_dim / "config.json").read_text(encoding="utf-8"))
            dim_config["feature_dim"] = DEFAULT_FEATURE_DIM + 1
            (bad_dim / "config.json").write_text(json.dumps(dim_config), encoding="utf-8")
            contract_config = json.loads((bad_contract / "config.json").read_text(encoding="utf-8"))
            contract_config["feature_contract"] = ["wrong_feature"] * DEFAULT_FEATURE_DIM
            (bad_contract / "config.json").write_text(json.dumps(contract_config), encoding="utf-8")
            (bad_json / "config.json").write_text("{bad json", encoding="utf-8")
            layer_config = json.loads((bad_layer / "config.json").read_text(encoding="utf-8"))
            layer_config["layer_indices"] = ["not-an-int"]
            (bad_layer / "config.json").write_text(json.dumps(layer_config), encoding="utf-8")

            # When / Then: checkpoint loading rejects schema, feature, and config-format drift.
            with self.assertRaises(RecordSchemaError) as schema_error:
                StageBRefreshStudentScorer.from_pretrained(bad_schema)
            with self.assertRaises(RecordSchemaError) as dim_error:
                StageBRefreshStudentScorer.from_pretrained(bad_dim)
            with self.assertRaises(RecordSchemaError) as contract_error:
                StageBRefreshStudentScorer.from_pretrained(bad_contract)
            with self.assertRaises(RecordSchemaError) as json_error:
                StageBRefreshStudentScorer.from_pretrained(bad_json)
            with self.assertRaises(RecordSchemaError) as layer_error:
                StageBRefreshStudentScorer.from_pretrained(bad_layer)
        self.assertIn("checkpoint_schema", str(schema_error.exception))
        self.assertIn("feature_dim", str(dim_error.exception))
        self.assertIn("feature_contract", str(contract_error.exception))
        self.assertIn("student checkpoint config", str(json_error.exception))
        self.assertIn("layer_indices", str(layer_error.exception))

    def test_train_student_rejects_measured_over_budget_decision_cost(self) -> None:
        # Given: a valid Stage-B label set and a measured decision pass that takes too long.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_refresh_student import train_stageb_refresh_student

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            labels.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), labels / "label.pt")

            # When / Then: the public train path rejects the measured over-budget decision cost.
            with patch("future_utility.stageb_refresh_student.perf_counter", side_effect=(0.0, 1.0)):
                with self.assertRaises(RecordSchemaError) as cost_error:
                    train_stageb_refresh_student(
                        labels,
                        root / "student",
                        steps=1,
                        device="cpu",
                        features_source="synthetic-smoke",
                    )
        self.assertIn("decision_cost_fraction_of_saved_refresh_compute", str(cost_error.exception))

    def test_train_student_rejects_conflicting_duration_arguments(self) -> None:
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_refresh_student import train_stageb_refresh_student

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            labels.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), labels / "label.pt")

            with self.assertRaises(RecordSchemaError):
                train_stageb_refresh_student(
                    labels,
                    root / "student",
                    steps=1,
                    epochs=1,
                    device="cpu",
                    features_source="synthetic-smoke",
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for GPU device regression coverage")
    def test_train_student_measures_decision_cost_on_gpu_device(self) -> None:
        # Given: a valid Stage-B label set and a GPU training device.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_refresh_student import train_stageb_refresh_student

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            out = root / "student"
            labels.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), labels / "label.pt")

            # When: the student trains and measures inference cost on CUDA.
            metrics = train_stageb_refresh_student(
                labels,
                out,
                epochs=1,
                device="cuda:0",
                features_source="synthetic-smoke",
            )

            # Then: the checkpoint is saved after cost measurement without CPU/CUDA tensor mismatch.
            self.assertEqual(metrics["steps"], 1)
            self.assertEqual(metrics["optimizer_steps"], 1)
            self.assertTrue((out / "pytorch_model.bin").exists())


if __name__ == "__main__":
    unittest.main()
