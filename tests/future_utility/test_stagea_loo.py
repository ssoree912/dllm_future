from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from future_utility.stagea_records import StageATeacherLabelArtifact


class StageALooTeacherTests(unittest.TestCase):
    def test_singleton_delta_nll_and_kl_match_hand_computation(self) -> None:
        # Given: deterministic full logits and singleton drop logits for observed pairs.
        from future_utility.stagea_loo import StageALooReplayRequest, build_singleton_sparse_loo_labels

        trace = _trace_artifact()
        full_logits = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=torch.float32)
        drop_logits = full_logits.repeat(2, 3, 1, 1)
        drop_logits[0, 0] = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 3.0]], dtype=torch.float32)
        drop_logits[0, 2] = torch.tensor([[0.0, 3.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        drop_logits[1, 1] = torch.tensor([[0.0, 2.0, 0.0], [2.0, 0.0, 1.0]], dtype=torch.float32)
        observed_mask = torch.tensor([[True, False, True], [False, True, False]], dtype=torch.bool)

        # When: sparse singleton LOO labels are computed.
        labels = build_singleton_sparse_loo_labels(
            StageALooReplayRequest(
                trace_record=trace,
                full_logits=full_logits,
                dropped_logits=drop_logits,
                observed_mask=observed_mask,
            )
        )

        # Then: primary delta NLL and secondary KL match hand computation for observed pairs.
        token_ids = torch.tensor([1, 2], dtype=torch.long)
        full_nll = F.cross_entropy(full_logits, token_ids, reduction="sum")
        expected_delta = F.cross_entropy(drop_logits[0, 0], token_ids, reduction="sum") - full_nll
        expected_kl = F.kl_div(
            F.log_softmax(drop_logits[0, 0], dim=-1),
            F.softmax(full_logits, dim=-1),
            reduction="none",
        ).sum()
        self.assertEqual(labels.artifact.teacher_name, "loo_delta_nll_singleton")
        self.assertEqual(tuple(labels.artifact.utility_raw.shape), (2, 3))
        self.assertTrue(torch.allclose(labels.artifact.utility_raw[0, 0], expected_delta))
        self.assertTrue(torch.allclose(labels.kl_secondary[0, 0], expected_kl))
        self.assertEqual(labels.artifact.cost_metadata["kl_secondary_present"], True)
        self.assertEqual(labels.artifact.cost_metadata["loo_policy"], "singleton_sparse")

    def test_saved_loo_label_preserves_secondary_kl_tensor(self) -> None:
        # Given: sparse singleton LOO labels with unobserved pairs.
        from future_utility.stagea_loo import StageALooReplayRequest, build_singleton_sparse_loo_labels
        from future_utility.stagea_records import load_stagea_label_artifact, save_stagea_label_artifact

        trace = _trace_artifact()
        full_logits = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=torch.float32)
        drop_logits = full_logits.repeat(2, 3, 1, 1)
        drop_logits[0, 0] = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 3.0]], dtype=torch.float32)
        drop_logits[1, 1] = torch.tensor([[0.0, 2.0, 0.0], [2.0, 0.0, 1.0]], dtype=torch.float32)
        observed_mask = torch.tensor([[True, False, False], [False, True, False]], dtype=torch.bool)
        labels = build_singleton_sparse_loo_labels(
            StageALooReplayRequest(
                trace_record=trace,
                full_logits=full_logits,
                dropped_logits=drop_logits,
                observed_mask=observed_mask,
            )
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            label_path = Path(tmp_dir) / "loo.pt"

            # When: the label is persisted and loaded through the public artifact API.
            save_stagea_label_artifact(labels.artifact, label_path)
            payload = torch.load(label_path, map_location="cpu", weights_only=True)
            loaded = load_stagea_label_artifact(label_path)

        # Then: the saved v2 payload and loader preserve numeric KL with sparse mask semantics.
        self.assertIn("utility_kl", payload)
        self.assertIsNotNone(loaded.utility_kl)
        self.assertEqual(tuple(loaded.utility_kl.shape), (2, 3))
        self.assertTrue(torch.allclose(loaded.utility_kl[observed_mask], labels.kl_secondary[observed_mask]))
        self.assertTrue(torch.isnan(loaded.utility_kl[~observed_mask]).all())

    def test_grouped_diagnostic_loo_cannot_train_primary_student(self) -> None:
        # Given: a grouped diagnostic artifact that has label-shaped tensors.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_loo import assert_primary_student_trainable_loo

        artifact = _trace_artifact(
            teacher_name="loo_grouped_diagnostic",
            cost_metadata_extra={"loo_policy": "grouped_diagnostic"},
        )

        # When / Then: primary student training rejects grouped/broadcast LOO values.
        with self.assertRaises(RecordSchemaError) as caught:
            assert_primary_student_trainable_loo(artifact)
        self.assertIn("observed_mask required for primary LOO", str(caught.exception))

    def test_unobserved_pairs_are_excluded_not_zero_filled(self) -> None:
        # Given: unobserved drop logits that would produce large nonzero labels if used.
        from future_utility.stagea_loo import StageALooReplayRequest, build_singleton_sparse_loo_labels

        trace = _trace_artifact()
        full_logits = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=torch.float32)
        drop_logits = torch.full((2, 3, 2, 3), -9.0, dtype=torch.float32)
        drop_logits[:, :, :, 0] = 9.0
        drop_logits[0, 2] = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        observed_mask = torch.tensor([[False, False, True], [False, False, False]], dtype=torch.bool)

        # When: sparse LOO labels are computed.
        labels = build_singleton_sparse_loo_labels(
            StageALooReplayRequest(
                trace_record=trace,
                full_logits=full_logits,
                dropped_logits=drop_logits,
                observed_mask=observed_mask,
            )
        )

        # Then: only observed entries have numeric labels; unobserved entries are masked NaN, not zeros.
        self.assertTrue(labels.artifact.observed_mask[0, 2])
        self.assertTrue(torch.isnan(labels.artifact.utility_raw[0, 0]))
        self.assertTrue(torch.isnan(labels.artifact.utility_normalized[1, 2]))
        self.assertFalse(torch.any(labels.artifact.observed_mask[1]))
        self.assertFalse(torch.equal(torch.nan_to_num(labels.artifact.utility_raw), torch.zeros((2, 3))))

    def test_missing_observed_mask_is_rejected(self) -> None:
        # Given: a primary LOO replay request without sparse observation coverage.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_loo import StageALooReplayRequest, build_singleton_sparse_loo_labels

        trace = _trace_artifact()
        full_logits = torch.zeros((2, 3), dtype=torch.float32)
        drop_logits = torch.zeros((2, 3, 2, 3), dtype=torch.float32)

        # When / Then: construction fails closed instead of treating missing entries as zeros.
        with self.assertRaises(RecordSchemaError) as caught:
            build_singleton_sparse_loo_labels(
                StageALooReplayRequest(
                    trace_record=trace,
                    full_logits=full_logits,
                    dropped_logits=drop_logits,
                    observed_mask=None,
                )
            )
        self.assertIn("observed_mask", str(caught.exception))

    def test_wrong_logits_shape_is_rejected(self) -> None:
        # Given: dropped logits that do not match [layers, candidates, events, vocab].
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_loo import StageALooReplayRequest, build_singleton_sparse_loo_labels

        trace = _trace_artifact()
        full_logits = torch.zeros((2, 3), dtype=torch.float32)
        drop_logits = torch.zeros((2, 2, 3), dtype=torch.float32)
        observed_mask = torch.ones((2, 3), dtype=torch.bool)

        # When / Then: the replay boundary rejects malformed logits before metric computation.
        with self.assertRaises(RecordSchemaError) as caught:
            build_singleton_sparse_loo_labels(
                StageALooReplayRequest(
                    trace_record=trace,
                    full_logits=full_logits,
                    dropped_logits=drop_logits,
                    observed_mask=observed_mask,
                )
            )
        self.assertIn("dropped_logits", str(caught.exception))

    def test_sparse_observed_mask_rejects_no_candidates(self) -> None:
        # Given / When / Then: sparse mask construction rejects an empty candidate set.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_loo import stratified_sparse_observed_mask

        with self.assertRaises(RecordSchemaError) as caught:
            stratified_sparse_observed_mask(layer_count=2, candidate_count=0, max_candidates_per_layer=1)
        self.assertIn("candidate_count", str(caught.exception))


def _trace_artifact(
    *,
    teacher_name: str = "dense_trace",
    cost_metadata_extra: dict[str, bool | float | int | str] | None = None,
) -> "StageATeacherLabelArtifact":
    from future_utility.stagea_records import (
        StageACandidatePosition,
        StageADecisionProtocol,
        StageAHorizonEvent,
        StageATeacherLabelArtifact,
    )

    cost_metadata = {
        "oracle_mode": "dense_semi_ar_rollout",
        "backend": "toy",
        "uses_gold_teacher_input": False,
        "uses_physical_kv_deletion": False,
    }
    if cost_metadata_extra is not None:
        cost_metadata.update(cost_metadata_extra)
    return StageATeacherLabelArtifact(
        sample_id="toy-0",
        dataset_name="toy",
        split="test",
        model_name="toy-model",
        decoding_config_hash="toy-hash",
        input_ids=torch.tensor([11, 12, 21, 22, 23, 24, 25], dtype=torch.long),
        prompt_len=2,
        block_index=0,
        decision_step=1,
        candidate_scope="response_nonactive",
        candidate_positions=(
            StageACandidatePosition(position=2, region="decoded_prefix"),
            StageACandidatePosition(position=5, region="masked_suffix"),
            StageACandidatePosition(position=6, region="masked_suffix"),
        ),
        protected_prompt_positions=torch.tensor([0, 1], dtype=torch.long),
        protected_active_positions=torch.tensor([3, 4], dtype=torch.long),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=(
            StageAHorizonEvent(position=3, token_id=1, event_step=1),
            StageAHorizonEvent(position=4, token_id=2, event_step=2),
        ),
        layer_indices=(0, 1),
        teacher_name=teacher_name,
        utility_raw=torch.ones((2, 3), dtype=torch.float32),
        utility_normalized=torch.ones((2, 3), dtype=torch.float32),
        observed_mask=torch.ones((2, 3), dtype=torch.bool),
        valid_layer_flags=torch.ones((2,), dtype=torch.bool),
        raw_scale_summary={"min": 1.0, "max": 1.0, "mean": 1.0},
        cost_metadata=cost_metadata,
        coverage_metadata={"observed_fraction": 1.0},
    )


if __name__ == "__main__":
    unittest.main()
