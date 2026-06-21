from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from future_utility.records import ArtifactValue


class StageAAttentionTeacherTests(unittest.TestCase):
    def test_current_and_future_attention_can_rank_different_candidates(self) -> None:
        # Given: decision-state attention favors candidate 2, while future horizon attention favors candidate 3.
        from future_utility.stagea_attention import build_attention_label

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "trace.pt"
            torch.save(_attention_payload(), path)

            # When: current and future attention labels are built from the same trace.
            current = build_attention_label(path, teacher="current-attention")
            future = build_attention_label(path, teacher="future-attention")

            # Then: the baseline and privileged teacher can disagree on rank.
            self.assertEqual(current.teacher_name, "current_attention_baseline")
            self.assertEqual(future.teacher_name, "future_attention_teacher")
            self.assertGreater(float(current.utility_raw[0, 0]), float(current.utility_raw[0, 1]))
            self.assertGreater(float(future.utility_raw[0, 1]), float(future.utility_raw[0, 0]))
            self.assertEqual(current.cost_metadata["uses_attention_at_inference"], False)
            self.assertEqual(future.cost_metadata["uses_attention_at_inference"], False)

    def test_future_attention_requires_horizon_attention_weights(self) -> None:
        # Given: a dense trace payload whose horizon attention tensor is missing.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_attention import build_attention_label

        payload = _attention_payload()
        payload.pop("horizon_attention_weights")

        # When / Then: the future teacher fails as a structured record error.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "trace.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError):
                build_attention_label(path, teacher="future-attention")

    def test_future_sums_only_horizon_confirmed_queries_and_current_uses_decision_state_only(self) -> None:
        # Given: a non-horizon query has misleading future attention and horizon tensors conflict with current tensors.
        from future_utility.stagea_attention import build_attention_label

        payload = _attention_payload()
        payload["horizon_attention_query_positions"] = torch.tensor([4, 5, 7], dtype=torch.long)
        payload["horizon_attention_weights"] = torch.tensor(
            [[[0.0, 0.0, 0.2, 3.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.1, 2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 99.0, 0.0, 0.0, 0.0, 0.0, 0.0]]],
            dtype=torch.float32,
        )

        # When: labels are built.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "trace.pt"
            torch.save(payload, path)
            current = build_attention_label(path, teacher="current-attention")
            future = build_attention_label(path, teacher="future-attention")

        # Then: future ignores the non-horizon query and current ignores horizon tensors.
        self.assertAlmostEqual(float(future.utility_raw[0, 0]), 0.3)
        self.assertAlmostEqual(float(future.utility_raw[0, 1]), 5.0)
        self.assertGreater(float(current.utility_raw[0, 0]), float(current.utility_raw[0, 1]))

    def test_future_attention_rejects_wrong_attention_shape(self) -> None:
        # Given: horizon attention has rank 2 instead of [layers, queries, seq].
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_attention import build_attention_label

        payload = _attention_payload()
        payload["horizon_attention_weights"] = torch.ones((1, 8), dtype=torch.float32)

        # When / Then: shape validation fails before labels are written.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "trace.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError):
                build_attention_label(path, teacher="future-attention")

    def test_current_attention_rejects_partial_active_query_coverage(self) -> None:
        # Given: one required active-query row is missing from decision attention.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_attention import build_attention_label

        payload = _attention_payload()
        payload["decision_attention_query_positions"] = torch.tensor([4], dtype=torch.long)
        payload["decision_attention_weights"] = torch.tensor(
            [[[0.0, 0.0, 4.0, 0.5, 0.0, 0.0, 0.0, 0.0]]],
            dtype=torch.float32,
        )

        # When / Then: current attention rejects the incomplete active-query coverage.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "trace.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError):
                build_attention_label(path, teacher="current-attention")

    def test_future_attention_rejects_partial_horizon_query_coverage(self) -> None:
        # Given: one required horizon event row is missing from horizon attention.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_attention import build_attention_label

        payload = _attention_payload()
        payload["horizon_attention_query_positions"] = torch.tensor([4], dtype=torch.long)
        payload["horizon_attention_weights"] = torch.tensor(
            [[[0.0, 0.0, 0.2, 3.0, 0.0, 0.0, 0.0, 0.0]]],
            dtype=torch.float32,
        )

        # When / Then: future attention rejects the incomplete horizon-event coverage.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "trace.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError):
                build_attention_label(path, teacher="future-attention")


def _attention_payload() -> dict[str, ArtifactValue]:
    from future_utility.stagea_records import (
        StageACandidatePosition,
        StageADecisionProtocol,
        StageAHorizonEvent,
        StageATeacherLabelArtifact,
    )

    artifact = StageATeacherLabelArtifact(
        sample_id="toy-0",
        dataset_name="toy",
        split="test",
        model_name="toy-model",
        decoding_config_hash="hash",
        input_ids=torch.tensor([10, 11, 20, 21, 30, 31, 40, 41], dtype=torch.long),
        prompt_len=2,
        block_index=0,
        decision_step=1,
        candidate_scope="response_nonactive",
        candidate_positions=(
            StageACandidatePosition(position=2, region="decoded_prefix"),
            StageACandidatePosition(position=3, region="decoded_prefix"),
        ),
        protected_prompt_positions=torch.tensor([0, 1], dtype=torch.long),
        protected_active_positions=torch.tensor([4, 5], dtype=torch.long),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=(
            StageAHorizonEvent(position=4, token_id=30, event_step=1),
            StageAHorizonEvent(position=5, token_id=31, event_step=2),
        ),
        layer_indices=(0,),
        teacher_name="dense_trace",
        utility_raw=torch.ones((1, 2), dtype=torch.float32),
        utility_normalized=torch.full((1, 2), 0.5, dtype=torch.float32),
        observed_mask=torch.ones((1, 2), dtype=torch.bool),
        valid_layer_flags=torch.ones((1,), dtype=torch.bool),
        raw_scale_summary={"min": 1.0, "max": 1.0, "mean": 1.0},
        cost_metadata={
            "oracle_mode": "dense_semi_ar_rollout",
            "backend": "synthetic",
            "trace_hash": "abc",
            "uses_gold_teacher_input": False,
            "uses_physical_kv_deletion": False,
        },
        coverage_metadata={"observed_fraction": 1.0},
    )
    payload = artifact.to_payload()
    payload.update(
        {
            "decision_attention_query_positions": torch.tensor([4, 5], dtype=torch.long),
            "decision_attention_weights": torch.tensor(
                [[[0.0, 0.0, 4.0, 0.5, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.25, 0.0, 0.0, 0.0, 0.0]]],
                dtype=torch.float32,
            ),
            "horizon_attention_query_positions": torch.tensor([4, 5], dtype=torch.long),
            "horizon_attention_weights": torch.tensor(
                [[[0.0, 0.0, 0.2, 3.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.1, 2.0, 0.0, 0.0, 0.0, 0.0]]],
                dtype=torch.float32,
            ),
            "value_norms": torch.tensor([[1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float32),
        }
    )
    return payload


if __name__ == "__main__":
    unittest.main()
