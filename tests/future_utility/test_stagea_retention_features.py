from __future__ import annotations

from dataclasses import dataclass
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


class StageARetentionFeatureTests(unittest.TestCase):
    def test_runtime_builder_contract_and_roundtrip_preserve_candidate_mapping(self) -> None:
        # Given: inference-available frame, block mask, and cache state for two layers.
        from future_utility.stagea_retention_features import (
            FEATURE_CONTRACT,
            load_stagea_retention_feature_batches,
            save_stagea_retention_feature_artifact,
        )

        label = _retention_label()
        features = _runtime_features()

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "retention-features.pt"

            # When: the training feature artifact is serialized and loaded.
            save_stagea_retention_feature_artifact(label, path, runtime_feature_state=features)
            loaded = load_stagea_retention_feature_batches(path)[0]
            payload = torch.load(path, map_location="cpu", weights_only=True)

        # Then: the exact contract, shapes, dtype, and candidate mapping survive.
        self.assertEqual(FEATURE_CONTRACT, (
            "importance_proxy",
            "importance_variance_proxy",
            "importance_slope_proxy",
            "frontier_distance",
            "cache_age",
            "last_refresh_step",
            "absolute_position",
            "block_index",
        ))
        self.assertEqual(payload["retention_feature_schema"], "stagea_retention_features_v1")
        self.assertEqual(tuple(payload["retention_feature_contract"]), FEATURE_CONTRACT)
        self.assertEqual(tuple(loaded.features.values.shape), (2, 3, 8))
        self.assertEqual(loaded.features.values.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(loaded.features.values).all()))
        torch.testing.assert_close(loaded.features.candidate_positions, torch.tensor([2, 3, 7], dtype=torch.long))
        torch.testing.assert_close(loaded.features.layer_indices, torch.tensor([0, 1], dtype=torch.long))
        torch.testing.assert_close(loaded.utility_raw, label.utility_raw)
        torch.testing.assert_close(loaded.observed_mask, label.observed_mask)
        self.assertEqual(payload["retention_feature_source_metadata"]["importance_variance_source"], "unavailable_zero")
        self.assertEqual(loaded.features.source_metadata["importance_slope_source"], "unavailable_zero")
        self.assertEqual(loaded.label_provenance["retention_label_schema"], "stagea_retention_labels_v1")

    def test_runtime_builder_does_not_require_current_attention(self) -> None:
        # Given: only runtime frame/block/cache state, with no current or future attention artifact.
        features = _runtime_features()

        # When / Then: cheap inference features are built from runtime state only.
        self.assertEqual(tuple(features.values.shape), (2, 3, 8))
        torch.testing.assert_close(features.candidate_positions, torch.tensor([2, 3, 7], dtype=torch.long))
        self.assertEqual(features.source_metadata["importance_proxy_source"], "normalized_inverse_age_frontier_absolute_position")
        self.assertEqual(features.source_metadata["importance_variance_source"], "unavailable_zero")
        self.assertEqual(features.source_metadata["importance_slope_source"], "unavailable_zero")
        self.assertAlmostEqual(float(features.values[0, 0, 0]), 7.0 / 12.0)
        self.assertAlmostEqual(float(features.values[1, 2, 4]), 7.0)

    def test_runtime_builder_uses_normalized_fallback_feature_definitions(self) -> None:
        # Given: runtime cache state without rolling importance variance or slope metadata.
        features = _runtime_features()

        # When / Then: Todo 2 fallback definitions are normalized and source-tagged.
        torch.testing.assert_close(features.values[:, :, 1], torch.zeros((2, 3), dtype=torch.float32))
        torch.testing.assert_close(features.values[:, :, 2], torch.zeros((2, 3), dtype=torch.float32))
        torch.testing.assert_close(
            features.values[:, :, 3],
            torch.tensor([[0.25, 0.125, 0.25], [0.25, 0.125, 0.25]], dtype=torch.float32),
        )
        torch.testing.assert_close(
            features.values[:, :, 5],
            torch.tensor([[0.2, 0.0, 0.4], [0.2, 0.6, 0.4]], dtype=torch.float32),
        )
        torch.testing.assert_close(
            features.values[:, :, 6],
            torch.tensor([[0.25, 0.375, 0.875], [0.25, 0.375, 0.875]], dtype=torch.float32),
        )
        torch.testing.assert_close(
            features.values[:, :, 0],
            torch.tensor(
                [
                    [7.0 / 12.0, 5.0 / 9.0, 1.0 / 3.0],
                    [11.0 / 18.0, 17.0 / 30.0, 1.0 / 3.0],
                ],
                dtype=torch.float32,
            ),
        )
        self.assertEqual(features.source_metadata["importance_variance_source"], "unavailable_zero")
        self.assertEqual(features.source_metadata["importance_slope_source"], "unavailable_zero")

    def test_runtime_builder_defaults_missing_last_refresh_step_to_zero(self) -> None:
        # Given: an inference cache state from an older runtime with no last_refresh_step.
        features = _runtime_features_without_last_refresh()

        # When / Then: feature building succeeds and emits the Todo 2 normalized zero fallback.
        self.assertEqual(tuple(features.values.shape), (2, 3, 8))
        torch.testing.assert_close(features.values[:, :, 5], torch.zeros((2, 3), dtype=torch.float32))
        self.assertEqual(
            features.source_metadata["last_refresh_step_source"],
            "unavailable_zero_normalized_by_decision_step",
        )

    def test_runtime_builder_synthesizes_cache_age_when_metadata_missing(self) -> None:
        # Given: an inference cache state from a runtime with no cache_age metadata.
        features = _runtime_features_without_cache_age()

        # When / Then: feature building succeeds and emits Todo 2 synthetic cache ages.
        expected = torch.tensor([[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]], dtype=torch.float32)
        torch.testing.assert_close(features.values[:, :, 4], expected)
        self.assertEqual(features.source_metadata["cache_age_source"], "synthetic_decision_step")

    def test_retention_label_writer_computes_forward_keep_drop_utility(self) -> None:
        # Given: current-attention KEEP losses and future-attention DROP losses.
        from future_utility.stagea_retention_labels import build_stagea_retention_label_artifact

        current = _attention_artifact("current_attention_baseline", torch.tensor([[1.0, 2.0, 4.0], [2.0, 1.0, 3.0]]))
        future = _attention_artifact("future_attention_teacher", torch.tensor([[5.0, 7.0, 11.0], [3.0, 8.0, 13.0]]))

        # When: keep positions are paired with the alternatives that would be dropped.
        label = build_stagea_retention_label_artifact(current, future, keep_drop_pairs=((2, 7), (3, 2)))

        # Then: utility_raw stores sum(L(DROP_i) - L(KEEP_i)) at KEEP positions only.
        expected = torch.tensor([[10.0, 3.0, 0.0], [11.0, 2.0, 0.0]], dtype=torch.float32)
        torch.testing.assert_close(label.utility_raw, expected)
        torch.testing.assert_close(label.observed_mask, torch.tensor([[True, True, False], [True, True, False]]))
        self.assertEqual(label.teacher_name, "stagea_retention_labels_v1")
        self.assertFalse(bool(label.cost_metadata["uses_attention_at_inference"]))

    def test_training_writer_rejects_missing_retention_labels(self) -> None:
        # Given: ordinary attention labels, not retention labels.
        from future_utility.stagea_retention_features import build_stagea_retention_features

        attention_label = _attention_artifact("future_attention_teacher", torch.ones((2, 3), dtype=torch.float32))

        # When / Then: the retention training writer fails closed.
        with self.assertRaises(RecordSchemaError) as error:
            build_stagea_retention_features(attention_label, _runtime_features())
        self.assertIn("retention_label_schema", str(error.exception))

    def test_rejects_malformed_candidate_positions(self) -> None:
        # Given: runtime feature payload has duplicate and unsorted candidate positions.
        from future_utility.stagea_retention_features import StageARetentionFeatures, validate_stagea_retention_features

        malformed = StageARetentionFeatures(
            values=torch.zeros((2, 3, 8), dtype=torch.float32),
            layer_indices=torch.tensor([0, 1], dtype=torch.long),
            candidate_positions=torch.tensor([2, 7, 7], dtype=torch.long),
        )

        # When / Then: malformed candidate-position payloads are rejected.
        with self.assertRaises(RecordSchemaError) as error:
            validate_stagea_retention_features(malformed)
        self.assertIn("candidate_positions", str(error.exception))


def _runtime_features():
    from future_utility.stagea_retention_features import build_runtime_stagea_retention_features
    from future_utility.stageb_refresh_records import StageBMixedCacheState

    cache = StageBMixedCacheState(
        mixed_cache_policy="runtime",
        cache_age=torch.tensor([[3, 5, 7], [2, 4, 7]], dtype=torch.long),
        last_refresh_step=torch.tensor([[1, 0, 2], [1, 3, 2]], dtype=torch.long),
    )
    return build_runtime_stagea_retention_features(_runtime_frame(), torch.tensor([False, False, True, True, False, False]), cache)


def _runtime_features_without_last_refresh():
    from future_utility.stagea_retention_features import build_runtime_stagea_retention_features

    cache = _CacheWithoutLastRefresh(
        mixed_cache_policy="runtime",
        cache_age=torch.tensor([[3, 5, 7], [2, 4, 7]], dtype=torch.long),
    )
    return build_runtime_stagea_retention_features(_runtime_frame(), torch.tensor([False, False, True, True, False, False]), cache)


def _runtime_features_without_cache_age():
    from future_utility.stagea_retention_features import build_runtime_stagea_retention_features

    cache = _CacheWithoutAge(
        mixed_cache_policy="runtime",
        last_refresh_step=torch.tensor([[1, 0, 2], [1, 3, 2]], dtype=torch.long),
    )
    return build_runtime_stagea_retention_features(_runtime_frame(), torch.tensor([False, False, True, True, False, False]), cache)


def _runtime_frame():
    from future_utility.stagea_candidates import StageAFrameState

    return StageAFrameState(
        prompt_length=2,
        response_length=6,
        active_block_start=2,
        active_block_end=4,
        decoded_positions=(0, 1),
        mask_positions=(5,),
        block_index=1,
        decision_step=4,
        confidence_by_response_position=(0.2, 0.6, 0.9, 0.8, 0.0, 0.3),
        entropy_by_response_position=(0.4, 0.1, 0.0, 0.0, 0.0, 0.7),
    )


@dataclass(frozen=True, slots=True)
class _CacheWithoutLastRefresh:
    mixed_cache_policy: str
    cache_age: torch.Tensor


@dataclass(frozen=True, slots=True)
class _CacheWithoutAge:
    mixed_cache_policy: str
    last_refresh_step: torch.Tensor


def _retention_label() -> StageATeacherLabelArtifact:
    return _attention_artifact(
        "stagea_retention_labels_v1",
        torch.tensor([[10.0, 3.0, 0.0], [11.0, 2.0, 0.0]], dtype=torch.float32),
        observed_mask=torch.tensor([[True, True, False], [True, True, False]], dtype=torch.bool),
        cost_metadata={
            "retention_label_schema": "stagea_retention_labels_v1",
            "current_attention_teacher": "current_attention_baseline",
            "future_attention_teacher": "future_attention_teacher",
            "uses_attention_at_inference": False,
        },
    )


def _attention_artifact(
    teacher_name: str,
    raw: torch.Tensor,
    *,
    observed_mask: torch.Tensor | None = None,
    cost_metadata: dict[str, bool | float | int | str] | None = None,
) -> StageATeacherLabelArtifact:
    observed = observed_mask if observed_mask is not None else torch.ones_like(raw, dtype=torch.bool)
    return StageATeacherLabelArtifact(
        sample_id="sample",
        dataset_name="toy",
        split="train",
        model_name="toy-model",
        decoding_config_hash="hash",
        input_ids=torch.tensor([101, 102, 11, 12, 21, 22, 31, 32], dtype=torch.long),
        prompt_len=2,
        block_index=1,
        decision_step=4,
        candidate_scope="response_nonactive",
        candidate_positions=(
            StageACandidatePosition(position=2, region="decoded_prefix"),
            StageACandidatePosition(position=3, region="decoded_prefix"),
            StageACandidatePosition(position=7, region="masked_suffix"),
        ),
        protected_prompt_positions=torch.tensor([0, 1], dtype=torch.long),
        protected_active_positions=torch.tensor([4, 5], dtype=torch.long),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=(StageAHorizonEvent(position=4, token_id=21, event_step=1),),
        layer_indices=(0, 1),
        teacher_name=teacher_name,
        utility_raw=raw.to(dtype=torch.float32),
        utility_normalized=torch.softmax(raw.to(dtype=torch.float32), dim=1),
        observed_mask=observed,
        valid_layer_flags=torch.tensor([True, True], dtype=torch.bool),
        raw_scale_summary={"min": float(raw.min().item()), "max": float(raw.max().item()), "mean": float(raw.mean().item())},
        cost_metadata=cost_metadata if cost_metadata is not None else {"uses_attention_at_inference": False, "signal": teacher_name},
        coverage_metadata={"observed_fraction": 2.0 / 3.0},
    )


if __name__ == "__main__":
    unittest.main()
