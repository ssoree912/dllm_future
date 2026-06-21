from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from future_utility.records import RecordSchemaError
from future_utility.stagea_records import (
    StageACandidatePosition,
    StageADecisionProtocol,
    StageAHorizonEvent,
    StageATeacherLabelArtifact,
)


class StageAStudentScorerTests(unittest.TestCase):
    def test_student_feature_builder_rejects_labels_without_explicit_hidden_tensors(self) -> None:
        # Given: a valid Stage-A label artifact that has teacher targets but no current-state hidden tensors.
        from future_utility.stagea_student_features import build_stagea_student_features

        artifact = _label_artifact()

        # When/Then: the student feature path rejects it instead of synthesizing hidden state from token ids.
        with self.assertRaises(RecordSchemaError):
            build_stagea_student_features(artifact, hidden_dim=4, prior_dim=5)

    def test_feature_builder_preserves_explicit_active_summary_and_rejects_wrong_hidden_shape(self) -> None:
        # Given: explicit current-state hidden tensors from a feature-complete artifact boundary.
        from future_utility.stagea_student_features import build_stagea_student_features

        artifact = _label_artifact()
        candidate_hidden = _candidate_hidden()
        low_active = torch.zeros((1, 4), dtype=torch.float32)
        high_active = torch.ones((1, 4), dtype=torch.float32)

        # When: only the active summary tensor changes.
        low = build_stagea_student_features(
            artifact,
            hidden_dim=4,
            prior_dim=5,
            candidate_hidden=candidate_hidden,
            active_summary=low_active,
        )
        high = build_stagea_student_features(
            artifact,
            hidden_dim=4,
            prior_dim=5,
            candidate_hidden=candidate_hidden,
            active_summary=high_active,
        )

        # Then: the explicit active summary is preserved and malformed hidden tensors are rejected.
        self.assertFalse(torch.equal(low.active_summary, high.active_summary))
        with self.assertRaises(RecordSchemaError):
            build_stagea_student_features(
                artifact,
                hidden_dim=4,
                prior_dim=5,
                candidate_hidden=torch.ones((4, 4), dtype=torch.float32),
                active_summary=high_active,
            )

    def test_rejects_candidate_only_features_and_depends_on_active_summary(self) -> None:
        # Given: the relational Stage-A scorer contract requires current active-block state.
        from future_utility.stagea_student import StageAStudentScorer

        scorer = StageAStudentScorer(hidden_dim=2, prior_dim=1, layer_embedding_dim=1, scorer_dim=1, layer_indices=(0,))
        candidate_hidden = torch.tensor([[[1.0, 2.0]]])
        priors = torch.zeros((1, 1, 1), dtype=torch.float32)
        layers = torch.tensor([0], dtype=torch.long)

        # When/Then: candidate-only hidden features fail fast instead of silently scoring.
        with self.assertRaises(RecordSchemaError):
            scorer.score_candidates(
                candidate_hidden=candidate_hidden,
                active_summary=None,
                scalar_priors=priors,
                layer_indices=layers,
            )

        with torch.no_grad():
            scorer.layer_embedding.weight.fill_(0.0)
            scorer.network[0].weight.zero_()
            scorer.network[0].bias.zero_()
            scorer.network[0].weight[0, 2] = 1.0
            scorer.network[2].weight.fill_(1.0)
            scorer.network[2].bias.zero_()

        # When: only the active summary changes.
        low = scorer.score_candidates(
            candidate_hidden=candidate_hidden,
            active_summary=torch.tensor([[0.0, 0.0]]),
            scalar_priors=priors,
            layer_indices=layers,
        )
        high = scorer.score_candidates(
            candidate_hidden=candidate_hidden,
            active_summary=torch.tensor([[3.0, 0.0]]),
            scalar_priors=priors,
            layer_indices=layers,
        )

        # Then: scores depend on active-summary features.
        self.assertGreater(float(high.item()), float(low.item()))

    def test_uses_layer_embedding_in_scores(self) -> None:
        # Given: identical token features for two layers.
        from future_utility.stagea_student import StageAStudentScorer

        scorer = StageAStudentScorer(hidden_dim=1, prior_dim=0, layer_embedding_dim=1, scorer_dim=1, layer_indices=(0, 1))
        with torch.no_grad():
            scorer.layer_embedding.weight[0].fill_(0.0)
            scorer.layer_embedding.weight[1].fill_(3.0)
            scorer.network[0].weight.zero_()
            scorer.network[0].bias.zero_()
            scorer.network[0].weight[0, -1] = 1.0
            scorer.network[2].weight.fill_(1.0)
            scorer.network[2].bias.zero_()

        # When: layer ids differ while candidate/current-state features match.
        scores = scorer.score_candidates(
            candidate_hidden=torch.ones((2, 1, 1), dtype=torch.float32),
            active_summary=torch.ones((2, 1), dtype=torch.float32),
            scalar_priors=torch.zeros((2, 1, 0), dtype=torch.float32),
            layer_indices=torch.tensor([0, 1], dtype=torch.long),
        )

        # Then: the layer embedding changes the score.
        self.assertGreater(float(scores[1, 0]), float(scores[0, 0]))


class StageAStudentLossTests(unittest.TestCase):
    def test_observed_mask_excludes_unobserved_entries_from_all_losses(self) -> None:
        # Given: two target tensors that differ only at an unobserved candidate.
        from future_utility.stagea_student_losses import stagea_student_loss

        pred = torch.tensor([[0.2, 0.1, 8.0]], dtype=torch.float32)
        target_a = torch.tensor([[3.0, 1.0, -100.0]], dtype=torch.float32)
        target_b = torch.tensor([[3.0, 1.0, 100.0]], dtype=torch.float32)
        observed = torch.tensor([[True, True, False]])

        # When: the combined Stage-A loss is computed with observed_mask.
        loss_a = stagea_student_loss(pred, target_a, observed)
        loss_b = stagea_student_loss(pred, target_b, observed)

        # Then: unobserved values are excluded, not treated as zero labels.
        self.assertTrue(torch.isfinite(loss_a))
        self.assertAlmostEqual(float(loss_a), float(loss_b), places=6)

    def test_training_rejects_observed_mask_all_false(self) -> None:
        # Given: a malformed v2 label with no observed entries.
        from future_utility.stagea_student import train_stagea_student

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            out = root / "student"
            _save_feature_artifact(_label_artifact(observed=False), labels / "bad.pt")

            # When/Then: training rejects the artifact instead of learning zero labels.
            with self.assertRaises(RecordSchemaError):
                train_stagea_student(labels, out, steps=1, device="cpu")

    def test_training_rejects_legacy_v1_label_artifact(self) -> None:
        # Given: a legacy prompt/gold artifact appears in the training labels directory.
        from future_utility.stagea_student import train_stagea_student

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            labels.mkdir()
            torch.save(
                {
                    "schema_version": 1,
                    "confirmed_token_ids": torch.tensor([1]),
                    "active_seq_idx": torch.tensor([0]),
                    "candidate_indices": torch.tensor([0]),
                    "teacher_raw": torch.tensor([[1.0]]),
                    "attention": torch.tensor([[1.0]]),
                },
                labels / "legacy.pt",
            )

            # When/Then: the Stage-A student accepts only v2 label artifacts.
            with self.assertRaises(RecordSchemaError):
                train_stagea_student(labels, root / "student", steps=1, device="cpu")


class StageAStudentInferenceTests(unittest.TestCase):
    def test_rejects_checkpoint_that_requires_attention_at_inference(self) -> None:
        # Given: a checkpoint config that declares attention-dependent inference.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            _save_feature_artifact(_label_artifact(), labels / "label.pt")
            (checkpoint / "config.json").write_text(
                json.dumps(
                    {
                        "checkpoint_schema": "stagea_student_v1",
                        "hidden_dim": 4,
                        "prior_dim": 5,
                        "layer_embedding_dim": 2,
                        "scorer_dim": 8,
                        "layer_indices": [0],
                        "uses_attention_at_inference": True,
                    }
                ),
                encoding="utf-8",
            )

            # When: eval-student is driven through the public CLI.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stagea_cli",
                    "eval-student",
                    "--checkpoint",
                    str(checkpoint),
                    "--labels",
                    str(labels),
                    "--retention",
                    "0.50",
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: attention-required checkpoints are rejected before inference.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("uses_attention_at_inference", result.stderr)

    def test_synthetic_training_learns_deterministic_teacher_attention_free(self) -> None:
        # Given: deterministic v2 labels where the teacher ranking is a current-state feature.
        from future_utility.stagea_student import evaluate_stagea_student, train_stagea_student

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            out = root / "student"
            _save_feature_artifact(_label_artifact(), labels / "label.pt")

            # When: the CPU student trains for a small fixed number of steps and is evaluated.
            train_metrics = train_stagea_student(labels, out, steps=80, device="cpu", seed=7)
            eval_metrics = evaluate_stagea_student(out, labels, retention=0.50)

            # Then: inference is attention-free and top-k overlap beats the random baseline.
            self.assertFalse(train_metrics["uses_attention_at_inference"])
            self.assertFalse(eval_metrics["uses_attention_at_inference"])
            self.assertGreater(eval_metrics["student_topk_overlap"], eval_metrics["random_topk_overlap"])


def _label_artifact(*, observed: bool = True) -> StageATeacherLabelArtifact:
    observed_mask = torch.full((1, 4), observed, dtype=torch.bool)
    raw = torch.tensor([[0.1, 0.2, 1.5, 3.0]], dtype=torch.float32)
    return StageATeacherLabelArtifact(
        sample_id="sample",
        dataset_name="toy",
        split="test",
        model_name="toy",
        decoding_config_hash="hash",
        input_ids=torch.tensor([101, 11, 12, 21, 22, 31, 32, 33], dtype=torch.long),
        prompt_len=1,
        block_index=0,
        decision_step=1,
        candidate_scope="response_nonactive",
        candidate_positions=(
            StageACandidatePosition(position=1, region="decoded_prefix"),
            StageACandidatePosition(position=2, region="decoded_prefix"),
            StageACandidatePosition(position=6, region="masked_suffix"),
            StageACandidatePosition(position=7, region="masked_suffix"),
        ),
        protected_prompt_positions=torch.tensor([0], dtype=torch.long),
        protected_active_positions=torch.tensor([3, 4, 5], dtype=torch.long),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=(StageAHorizonEvent(position=3, token_id=21, event_step=1),),
        layer_indices=(0,),
        teacher_name="future_attention_teacher",
        utility_raw=raw,
        utility_normalized=torch.softmax(raw, dim=1),
        observed_mask=observed_mask,
        valid_layer_flags=torch.tensor([True]),
        raw_scale_summary={"min": 0.1, "max": 3.0, "mean": 1.2},
        cost_metadata={"uses_attention_at_inference": False, "signal": "future_attention_teacher"},
        coverage_metadata={"observed_fraction": 1.0 if observed else 0.0},
    )


def _save_feature_artifact(artifact: StageATeacherLabelArtifact, path: Path) -> None:
    from future_utility.stagea_student_features import save_stagea_student_feature_artifact

    save_stagea_student_feature_artifact(
        artifact,
        path,
        candidate_hidden=_candidate_hidden(),
        active_summary=_active_summary(),
        hidden_dim=4,
        prior_dim=5,
    )


def _candidate_hidden() -> torch.Tensor:
    signal = torch.tensor([0.0, 0.1, 1.5, 3.0], dtype=torch.float32)
    return torch.stack((signal, torch.zeros_like(signal), torch.zeros_like(signal), torch.ones_like(signal)), dim=1).unsqueeze(0)


def _active_summary() -> torch.Tensor:
    return torch.tensor([[1.0, 0.5, 0.25, 0.125]], dtype=torch.float32)


if __name__ == "__main__":
    unittest.main()
