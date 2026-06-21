from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import TypeAlias

import torch

FixtureMetadata: TypeAlias = dict[str, bool | float | int | str | tuple[int, ...]]
FixturePayloadValue: TypeAlias = (
    bool
    | float
    | int
    | str
    | FixtureMetadata
    | torch.Tensor
    | tuple[int, ...]
    | tuple[tuple[int, str], ...]
    | tuple[tuple[int, int, int], ...]
    | tuple[int, str, str, str]
)


def _v2_payload() -> dict[str, FixturePayloadValue]:
    from future_utility.stagea_records import (
        STAGEA_SCHEMA_VERSION,
        StageACandidatePosition,
        StageADecisionProtocol,
        StageAHorizonEvent,
        StageATeacherLabelArtifact,
    )

    artifact = StageATeacherLabelArtifact(
        sample_id="gsm8k-train-000001",
        dataset_name="gsm8k",
        split="train",
        model_name="llada-smoke",
        decoding_config_hash="decode-sha",
        input_ids=torch.tensor([11, 12, 13, 14, 15, 16], dtype=torch.long),
        prompt_len=2,
        block_index=0,
        decision_step=1,
        candidate_scope="response_nonactive",
        candidate_positions=(
            StageACandidatePosition(position=2, region="decoded_prefix"),
            StageACandidatePosition(position=5, region="masked_suffix"),
        ),
        protected_prompt_positions=torch.tensor([0, 1], dtype=torch.long),
        protected_active_positions=torch.tensor([3, 4], dtype=torch.long),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=(
            StageAHorizonEvent(position=3, token_id=21, event_step=1),
            StageAHorizonEvent(position=4, token_id=22, event_step=2),
        ),
        layer_indices=(0, 1),
        teacher_name="future_attention_teacher",
        utility_raw=torch.tensor([[1.0, 3.0], [2.0, 4.0]], dtype=torch.float32),
        utility_normalized=torch.tensor([[0.25, 0.75], [0.33, 0.67]], dtype=torch.float32),
        observed_mask=torch.tensor([[True, True], [True, False]], dtype=torch.bool),
        valid_layer_flags=torch.tensor([True, True], dtype=torch.bool),
        raw_scale_summary={"min": 1.0, "max": 4.0, "mean": 2.5},
        cost_metadata={"num_replays": 0, "uses_physical_kv_deletion": False},
        coverage_metadata={"observed_fraction": 0.75},
    )
    payload = artifact.to_payload()
    self_check = payload["schema_version"] == STAGEA_SCHEMA_VERSION
    if not self_check:
        raise AssertionError("fixture schema_version drifted")
    return payload


def _save_v1_teacher_artifact(path: Path) -> None:
    from future_utility.records import TeacherLabelArtifact, save_teacher_artifact
    from future_utility.teachers import TeacherName

    artifact = TeacherLabelArtifact(
        sample_id="legacy-v1",
        dataset_name="gsm8k",
        split="train",
        model_name="llada-smoke",
        decoding_config_hash="decode-sha",
        input_ids=torch.tensor([11, 12, 13, 14], dtype=torch.long),
        prompt_len=2,
        confirmed_token_ids=torch.tensor([1, 2], dtype=torch.long),
        decision_step=1,
        block_index=0,
        active_seq_idx=torch.tensor([0], dtype=torch.long),
        active_seq_mask=torch.tensor([True], dtype=torch.bool),
        active_q_mask=torch.tensor([[True, True, False, False]], dtype=torch.bool),
        candidate_indices=torch.tensor([0, 1, 2], dtype=torch.long),
        decode_indices=torch.tensor([2, 3], dtype=torch.long),
        layer_indices=(0, 1),
        hidden_states=torch.zeros((2, 3, 4), dtype=torch.float32),
        logits_full=torch.zeros((2, 8), dtype=torch.float32),
        token_weights=torch.ones(2, dtype=torch.float32),
        teacher_name=TeacherName.ATTENTION,
        teacher_raw=torch.ones((2, 3), dtype=torch.float32),
        teacher_norm=torch.full((2, 3), 1.0 / 3.0, dtype=torch.float32),
        metadata={"group_size": 1, "uses_attention_at_inference": False},
    )
    save_teacher_artifact(artifact, path)


class StageARecordContractTests(unittest.TestCase):
    def test_v2_roundtrip_preserves_block_decision_contract(self) -> None:
        # Given: a v2 Stage-A label artifact with response non-active candidates.
        from future_utility.stagea_records import load_stagea_label_artifact, save_stagea_label_artifact

        payload = _v2_payload()

        # When: it is saved and loaded through the public Stage-A path.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "stagea-label.pt"
            torch.save(payload, path)
            loaded = load_stagea_label_artifact(path)
            save_path = Path(tmp_dir) / "stagea-label-roundtrip.pt"
            save_stagea_label_artifact(loaded, save_path)
            reloaded = load_stagea_label_artifact(save_path)

        # Then: the block decision protocol and label matrix contract survive.
        self.assertEqual(reloaded.schema_version, 2)
        self.assertEqual(reloaded.candidate_scope, "response_nonactive")
        self.assertEqual(reloaded.decision_protocol.decision_delay, 1)
        self.assertEqual(reloaded.decision_protocol.decision_cadence, "once_per_block")
        self.assertEqual(reloaded.decision_protocol.mask_lifetime, "until_block_end")
        self.assertEqual(reloaded.decision_protocol.reentry, "next_block_refresh_only")
        self.assertEqual(tuple(reloaded.observed_mask.shape), (2, 2))
        self.assertEqual(reloaded.observed_mask.dtype, torch.bool)
        self.assertEqual(reloaded.candidate_positions[0].region, "decoded_prefix")
        self.assertEqual(reloaded.candidate_positions[1].region, "masked_suffix")
        self.assertGreater(len(reloaded.horizon_events), 0)
        self.assertEqual(reloaded.raw_scale_summary["max"], 4.0)
        self.assertEqual(reloaded.cost_metadata["uses_physical_kv_deletion"], False)
        self.assertEqual(reloaded.coverage_metadata["observed_fraction"], 0.75)

    def test_rejects_missing_candidate_scope(self) -> None:
        # Given: an otherwise valid Stage-A payload missing the explicit candidate scope.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import load_stagea_label_artifact

        payload = _v2_payload()
        payload.pop("candidate_scope")

        # When / Then: loading fails instead of inferring legacy prompt semantics.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "missing-scope.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError) as caught:
                load_stagea_label_artifact(path)
        self.assertIn("candidate_scope", str(caught.exception))

    def test_stagea_loader_rejects_v1_prompt_gold_teacher_artifact(self) -> None:
        # Given: a legacy v1 prompt/gold teacher artifact saved through the old loader.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import load_stagea_label_artifact

        # When / Then: the Stage-A loader rejects it as legacy instead of reinterpreting it.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "legacy-teacher.pt"
            _save_v1_teacher_artifact(path)
            with self.assertRaises(RecordSchemaError) as caught:
                load_stagea_label_artifact(path)
        self.assertIn("legacy", str(caught.exception))

    def test_rejects_schema_version_mismatch(self) -> None:
        # Given: a Stage-A-shaped artifact with a stale schema version.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import load_stagea_label_artifact

        payload = _v2_payload()
        payload["schema_version"] = 1

        # When / Then: the loader fails closed on stale state.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "stale.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError) as caught:
                load_stagea_label_artifact(path)
        self.assertIn("schema_version", str(caught.exception))

    def test_rejects_mismatched_observed_mask_shape(self) -> None:
        # Given: labels shaped [layers, candidates] but an observed mask with the wrong width.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import load_stagea_label_artifact

        payload = _v2_payload()
        payload["observed_mask"] = torch.ones((2, 1), dtype=torch.bool)

        # When / Then: construction rejects the ambiguous coverage metadata.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "bad-mask.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError) as caught:
                load_stagea_label_artifact(path)
        self.assertIn("observed_mask", str(caught.exception))

    def test_rejects_candidate_protected_overlap(self) -> None:
        # Given: a candidate that overlaps an active protected position.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import load_stagea_label_artifact

        payload = _v2_payload()
        payload["candidate_positions"] = ((3, "decoded_prefix"), (5, "masked_suffix"))

        # When / Then: Stage-A rejects the record before a mask-out policy can evict active KV.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "overlap.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError) as caught:
                load_stagea_label_artifact(path)
        self.assertIn("candidate_positions", str(caught.exception))

    def test_rejects_horizon_event_position_outside_input_bounds(self) -> None:
        # Given: a horizon event whose absolute sequence position is outside input_ids.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import load_stagea_label_artifact

        payload = _v2_payload()
        payload["horizon_events"] = ((99, 21, 1),)

        # When / Then: Stage-A rejects the horizon event before labels can reference impossible positions.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "bad-horizon.pt"
            torch.save(payload, path)
            with self.assertRaises(RecordSchemaError) as caught:
                load_stagea_label_artifact(path)
        self.assertIn("horizon_events", str(caught.exception))

    def test_direct_position_records_reject_negative_positions(self) -> None:
        # Given: public Stage-A position records constructed directly by a caller.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import StageACandidatePosition, StageAHorizonEvent

        # When / Then: each record rejects negative absolute positions at construction.
        with self.assertRaises(RecordSchemaError) as candidate_error:
            StageACandidatePosition(position=-1, region="decoded_prefix")
        with self.assertRaises(RecordSchemaError) as horizon_error:
            StageAHorizonEvent(position=-1, token_id=21, event_step=1)
        self.assertIn("candidate position", str(candidate_error.exception))
        self.assertIn("horizon position", str(horizon_error.exception))


if __name__ == "__main__":
    unittest.main()
