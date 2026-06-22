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
                steps=20,
                device="cpu",
                features_source="synthetic-smoke",
                seed=3,
            )
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))

        # Then: negative labels are counted, unobserved labels are excluded, and config is attention-free.
        self.assertGreater(metrics["negative_label_count"], 0)
        self.assertEqual(metrics["observed_entry_count"], 3)
        self.assertEqual(metrics["unobserved_entry_count"], 1)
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
                steps=1,
                device="cuda:0",
                features_source="synthetic-smoke",
            )

            # Then: the checkpoint is saved after cost measurement without CPU/CUDA tensor mismatch.
            self.assertEqual(metrics["steps"], 1)
            self.assertTrue((out / "pytorch_model.bin").exists())


if __name__ == "__main__":
    unittest.main()
