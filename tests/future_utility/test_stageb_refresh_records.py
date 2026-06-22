from __future__ import annotations

import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import torch


def _stageb_artifact() -> "StageBRefreshDecisionArtifact":
    from future_utility.stageb_refresh_records import (
        StageBDensePseudoTarget,
        StageBMixedCacheState,
        StageBRefreshCandidatePosition,
        StageBRefreshDecisionArtifact,
    )

    return StageBRefreshDecisionArtifact(
        sample_id="gsm8k-train-000001",
        dataset_name="gsm8k",
        split="train",
        model_name="llada-smoke",
        decoding_config_hash="decode-sha",
        input_ids=torch.tensor([11, 12, 13, 14, 15, 16, 17], dtype=torch.long),
        prompt_len=2,
        block_index=0,
        decision_step=3,
        candidate_scope="response_nonactive",
        candidate_positions=(
            StageBRefreshCandidatePosition(position=2, region="decoded_prefix"),
            StageBRefreshCandidatePosition(position=6, region="masked_suffix"),
        ),
        active_query_positions=(3, 4),
        base_refresh_set=(3, 4),
        dense_pseudo_targets=(
            StageBDensePseudoTarget(position=3, token_id=21, event_step=3),
            StageBDensePseudoTarget(position=4, token_id=22, event_step=4),
        ),
        mixed_cache_state=StageBMixedCacheState(
            mixed_cache_policy="periodic",
            cache_age=torch.tensor([[2, 5], [1, 4]], dtype=torch.long),
            last_refresh_step=torch.tensor([[1, 0], [2, 0]], dtype=torch.long),
        ),
        layer_indices=(0, 1),
        refresh_value_source="finite_delta_nll",
        utility_raw=torch.tensor([[-0.75, 1.25], [0.5, -0.25]], dtype=torch.float32),
        utility_normalized=torch.tensor([[-1.0, 1.0], [0.75, -0.5]], dtype=torch.float32),
        observed_mask=torch.tensor([[True, True], [True, False]], dtype=torch.bool),
        raw_metadata={"teacher": "dense_oracle", "signed": True},
        cost_metadata={"num_replays": 4, "uses_physical_kv_deletion": False},
        proxy_metadata={"online_proxy": "lagged_reader_sensitivity"},
        scheduler_metadata={"policy_mode": "oracle", "budget": 1},
        coverage_metadata={"observed_fraction": 0.75},
    )


class StageBRefreshRecordContractTests(unittest.TestCase):
    def test_roundtrip_preserves_signed_refresh_contract(self) -> None:
        # Given: a Stage-B refresh decision with signed utility and mixed-cache state.
        from future_utility.stageb_refresh_records import (
            STAGEB_REFRESH_SCHEMA_VERSION,
            load_stageb_refresh_artifact,
            save_stageb_refresh_artifact,
        )

        artifact = _stageb_artifact()

        # When: the payload is saved and loaded through the public Stage-B path.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "stageb-refresh.pt"
            save_stageb_refresh_artifact(artifact, path)
            loaded = load_stageb_refresh_artifact(path)

        # Then: signed values and refresh scheduling metadata survive exactly.
        self.assertEqual(loaded.schema_version, STAGEB_REFRESH_SCHEMA_VERSION)
        self.assertEqual(loaded.stage, "B")
        self.assertEqual(loaded.action, "refresh")
        self.assertEqual(loaded.active_query_positions, (3, 4))
        self.assertEqual(loaded.base_refresh_set, (3, 4))
        self.assertEqual(loaded.mixed_cache_state.mixed_cache_policy, "periodic")
        torch.testing.assert_close(loaded.mixed_cache_state.cache_age, artifact.mixed_cache_state.cache_age)
        torch.testing.assert_close(loaded.mixed_cache_state.last_refresh_step, artifact.mixed_cache_state.last_refresh_step)
        torch.testing.assert_close(loaded.utility_raw, artifact.utility_raw)
        torch.testing.assert_close(loaded.utility_normalized, artifact.utility_normalized)
        torch.testing.assert_close(loaded.observed_mask, artifact.observed_mask)
        self.assertLess(float(loaded.utility_raw.min().item()), 0.0)
        self.assertGreater(float(loaded.utility_raw.max().item()), 0.0)
        self.assertEqual(loaded.observed_mask.dtype, torch.bool)
        self.assertEqual(loaded.raw_metadata["teacher"], "dense_oracle")
        self.assertEqual(loaded.cost_metadata["num_replays"], 4)
        self.assertEqual(loaded.proxy_metadata["online_proxy"], "lagged_reader_sensitivity")
        self.assertEqual(loaded.scheduler_metadata["budget"], 1)
        self.assertEqual(loaded.coverage_metadata["observed_fraction"], 0.75)

    def test_dataclasses_are_frozen_and_slotted(self) -> None:
        # Given: a valid Stage-B artifact object graph.
        artifact = _stageb_artifact()

        # When / Then: schema records reject mutation and do not carry instance dicts.
        with self.assertRaises(FrozenInstanceError):
            artifact.sample_id = "changed"
        with self.assertRaises(FrozenInstanceError):
            artifact.mixed_cache_state.mixed_cache_policy = "changed"
        self.assertFalse(hasattr(artifact, "__dict__"))
        self.assertFalse(hasattr(artifact.mixed_cache_state, "__dict__"))
        self.assertFalse(hasattr(artifact.candidate_positions[0], "__dict__"))
        self.assertFalse(hasattr(artifact.dense_pseudo_targets[0], "__dict__"))

    def test_rejects_stagea_artifact_and_missing_observed_mask(self) -> None:
        # Given: stale and ambiguous record payloads.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_records import load_stageb_refresh_artifact
        from tests.future_utility.test_stagea_records import _v2_payload

        stageb_payload = _stageb_artifact().to_payload()
        stageb_payload.pop("observed_mask")

        # When / Then: the Stage-B loader fails closed.
        with tempfile.TemporaryDirectory() as tmp_dir:
            stagea_path = Path(tmp_dir) / "stagea.pt"
            missing_mask_path = Path(tmp_dir) / "stageb-missing-mask.pt"
            torch.save(_v2_payload(), stagea_path)
            torch.save(stageb_payload, missing_mask_path)
            with self.assertRaises(RecordSchemaError) as stagea_error:
                load_stageb_refresh_artifact(stagea_path)
            with self.assertRaises(RecordSchemaError) as mask_error:
                load_stageb_refresh_artifact(missing_mask_path)
        self.assertIn("Stage-B", str(stagea_error.exception))
        self.assertIn("observed_mask", str(mask_error.exception))

    def test_rejects_malformed_signed_utility_contract(self) -> None:
        # Given: Stage-B payloads with malformed signed utility tensors.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_records import load_stageb_refresh_artifact

        integer_utility_payload = _stageb_artifact().to_payload()
        integer_utility_payload["utility_raw"] = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        bad_shape_payload = _stageb_artifact().to_payload()
        bad_shape_payload["utility_normalized"] = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

        # When / Then: dtype and shape drift are rejected instead of producing misleading success.
        with tempfile.TemporaryDirectory() as tmp_dir:
            integer_utility_path = Path(tmp_dir) / "stageb-integer-utility.pt"
            bad_shape_path = Path(tmp_dir) / "stageb-bad-shape.pt"
            torch.save(integer_utility_payload, integer_utility_path)
            torch.save(bad_shape_payload, bad_shape_path)
            with self.assertRaises(RecordSchemaError) as dtype_error:
                load_stageb_refresh_artifact(integer_utility_path)
            with self.assertRaises(RecordSchemaError) as shape_error:
                load_stageb_refresh_artifact(bad_shape_path)
        self.assertIn("utility_raw", str(dtype_error.exception))
        self.assertIn("utility_normalized", str(shape_error.exception))

    def test_rejects_position_and_path_drift(self) -> None:
        # Given: refresh records that would corrupt active-query scheduling.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_records import (
            load_stageb_refresh_artifact,
            save_stageb_refresh_artifact,
        )

        candidate_overlap = _stageb_artifact().to_payload()
        candidate_overlap["candidate_positions"] = ((3, "decoded_prefix"), (6, "masked_suffix"))
        target_outside_active = _stageb_artifact().to_payload()
        target_outside_active["dense_pseudo_targets"] = ((5, 99, 4),)

        # When / Then: invalid positions and non-PT outputs are rejected.
        with tempfile.TemporaryDirectory() as tmp_dir:
            overlap_path = Path(tmp_dir) / "stageb-overlap.pt"
            target_path = Path(tmp_dir) / "stageb-bad-target.pt"
            torch.save(candidate_overlap, overlap_path)
            torch.save(target_outside_active, target_path)
            with self.assertRaises(RecordSchemaError) as overlap_error:
                load_stageb_refresh_artifact(overlap_path)
            with self.assertRaises(RecordSchemaError) as target_error:
                load_stageb_refresh_artifact(target_path)
            with self.assertRaises(RecordSchemaError) as path_error:
                save_stageb_refresh_artifact(_stageb_artifact(), Path(tmp_dir) / "stageb.json")
        self.assertIn("candidate_positions", str(overlap_error.exception))
        self.assertIn("dense_pseudo_targets", str(target_error.exception))
        self.assertIn("artifact path", str(path_error.exception))


if __name__ == "__main__":
    unittest.main()
