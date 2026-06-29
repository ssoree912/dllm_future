from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import torch


def _toy_retention_scorer(checkpoint_dir: Path, high_score_for_index: int = 0) -> None:
    """Save a toy retention scorer that assigns high scores to candidate at given index."""
    from future_utility.stagea_retention_student import (
        DEFAULT_RETENTION_FEATURE_DIM,
        StageARetentionStudentScorer,
    )

    scorer = StageARetentionStudentScorer(feature_dim=DEFAULT_RETENTION_FEATURE_DIM, layer_indices=(0, 1))
    with torch.no_grad():
        scorer.network[0].weight.zero_()
        scorer.network[0].bias.zero_()
        scorer.network[2].weight.zero_()
        # Use constant positive bias so all candidates score positively
        scorer.network[2].bias.fill_(1.0)
        if high_score_for_index == 0:
            # Slightly higher score for index 0 via absolute_position feature (index 6)
            scorer.network[0].weight[0, 6] = -1.0
        else:
            scorer.network[0].weight[0, 6] = 1.0
    scorer.save_pretrained(checkpoint_dir)


def _toy_refresh_scorer(checkpoint_dir: Path) -> None:
    """Save a toy refresh scorer with constant positive scores."""
    from future_utility.stageb_refresh_student import (
        DEFAULT_FEATURE_DIM,
        StageBRefreshStudentScorer,
    )

    scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=(0, 1))
    with torch.no_grad():
        scorer.network[0].weight.zero_()
        scorer.network[0].bias.zero_()
        scorer.network[2].weight.zero_()
        scorer.network[2].bias.fill_(1.0)
    scorer.save_pretrained(checkpoint_dir, {"stage": "B"})


@dataclass(frozen=True, slots=True)
class _Config:
    num_attention_heads: int = 2
    num_key_value_heads: int = 2
    model_type: str = "llada"


def _make_frame(prompt_len: int = 2, response_len: int = 6) -> "Frame":
    from src.frame import Frame

    return Frame(
        prompts=torch.ones(1, prompt_len, dtype=torch.long),
        generated_tokens=torch.ones(1, response_len, dtype=torch.long),
        confidence=torch.full((1, response_len), -torch.inf),
        steps=torch.zeros(1, response_len, dtype=torch.long),
    )


def _make_block_mask(response_len: int = 6, active_start: int = 4, active_end: int = 6) -> torch.Tensor:
    mask = torch.zeros(1, response_len, dtype=torch.bool)
    mask[0, active_start:active_end] = True
    return mask


class RuntimeTwoStudentCacheTests(unittest.TestCase):
    def test_retention_features_built_without_current_attention_artifacts(self) -> None:
        # Given: a two-student cache with toy checkpoints.
        from future_utility.stagea_retention_student import FORBIDDEN_INFERENCE_FEATURE_KEYS

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=2,
                mask_token_id=0,
                block_length=4,
            )

        # Then: no forbidden inference-time features (attention artifacts) are in the feature contract.
        from future_utility.stagea_retention_features import FEATURE_CONTRACT

        leaked = FORBIDDEN_INFERENCE_FEATURE_KEYS.intersection(FEATURE_CONTRACT)
        self.assertEqual(len(leaked), 0, f"forbidden features in contract: {leaked}")
        # And the cache loaded successfully (fail-closed if checkpoint bad).
        self.assertIsNotNone(cache._retention_scorer)

    def test_runtime_aggregation_matches_aggregate_layer_retention_scores(self) -> None:
        # Given: a cache whose retention scorer scores candidates per layer.
        from future_utility.two_student_policy import aggregate_layer_retention_scores

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache
            from future_utility.stagea_retention_features import build_runtime_stagea_retention_features
            from future_utility.stageb_refresh_contracts import StageBMixedCacheState

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=2,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame()
            block_mask = _make_block_mask()
            cache._response_age = torch.zeros(1, 6, dtype=torch.long)
            cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)

            cache_state = StageBMixedCacheState(
                mixed_cache_policy="two_student",
                cache_age=cache._response_age,
                last_refresh_step=cache._last_refresh_step,
            )
            features = build_runtime_stagea_retention_features(frame, block_mask, cache_state)

            with torch.no_grad():
                layer_scores = cache._retention_scorer.score_candidates(features=features)

            # When: aggregation is applied via the public helper.
            agg = aggregate_layer_retention_scores(layer_scores, features.candidate_positions)

        # Then: the aggregation is finite for candidates with finite per-layer scores.
        self.assertEqual(agg.shape, (features.candidate_positions.numel(),))
        self.assertTrue(torch.isfinite(agg).all())

    def test_candidate_positions_map_to_correct_response_positions(self) -> None:
        # Given: a frame with prompt_len=2 and response_len=6 and active block at [4,5].
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache
            from future_utility.stagea_retention_features import build_runtime_stagea_retention_features
            from future_utility.stageb_refresh_contracts import StageBMixedCacheState

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=2,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame(prompt_len=2, response_len=6)
            block_mask = _make_block_mask(response_len=6, active_start=4, active_end=6)
            cache._response_age = torch.zeros(1, 6, dtype=torch.long)
            cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)
            cache_state = StageBMixedCacheState(
                mixed_cache_policy="two_student",
                cache_age=cache._response_age,
                last_refresh_step=cache._last_refresh_step,
            )
            features = build_runtime_stagea_retention_features(frame, block_mask, cache_state)

        # Then: candidate positions are the non-active response positions (absolute positions).
        candidate_positions = features.candidate_positions.tolist()
        prompt_len = 2
        # Active positions (response indices 4, 5) -> absolute positions 6, 7
        active_abs = {6, 7}
        for pos in candidate_positions:
            self.assertGreaterEqual(pos, prompt_len, "candidate positions must be in response")
            self.assertNotIn(pos, active_abs, "active block positions must not be candidates")

    def test_retained_mask_computed_once_per_block(self) -> None:
        # Given: a cache with state initialized.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=2,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame()
            block_mask = _make_block_mask()
            cache._response_age = torch.zeros(1, 6, dtype=torch.long)
            cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)
            self.assertIsNone(cache._retention_keep_mask)

            # When: on_block_start is called once.
            cache.on_block_start(block_mask, frame)
            mask_after_first = cache._retention_keep_mask

        # Then: the mask is set after the first call.
        self.assertIsNotNone(mask_after_first)
        self.assertEqual(tuple(mask_after_first.shape), (1, 6))

    def test_dropped_tokens_not_selected_for_refresh(self) -> None:
        # Given: a retention mask that drops response positions 0 and 1.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache
            from src.frame import Frame

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=4,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame(prompt_len=2, response_len=6)
            block_mask = _make_block_mask(response_len=6, active_start=4, active_end=6)
            cache._response_age = torch.zeros(1, 6, dtype=torch.long)
            cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)
            cache._previous_student_score = torch.zeros(1, 6, dtype=torch.float32)

            # Manually set a retention mask that drops positions 0 and 1.
            keep_mask = torch.ones(1, 6, dtype=torch.bool)
            keep_mask[0, 0] = False
            keep_mask[0, 1] = False
            keep_mask[0, 4] = True
            keep_mask[0, 5] = True
            cache._retention_keep_mask = keep_mask

            selected = cache._select_response_offsets(block_mask, frame)

        # Then: response offsets 0 and 1 (dropped) are not in the selected offsets.
        selected_list = selected[0].tolist()
        self.assertNotIn(0, selected_list, "dropped position 0 must not be selected for refresh")
        self.assertNotIn(1, selected_list, "dropped position 1 must not be selected for refresh")

    def test_full_refresh_refreshes_only_retained_plus_active(self) -> None:
        # Given: a cache with retention mask and refresh_response=True.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=4,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame(prompt_len=2, response_len=6)
            block_mask = _make_block_mask(response_len=6, active_start=4, active_end=6)
            cache._response_age = torch.zeros(1, 6, dtype=torch.long)
            cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)
            cache._previous_student_score = torch.zeros(1, 6, dtype=torch.float32)

            # Retention mask: drop positions 0 and 1.
            keep_mask = torch.ones(1, 6, dtype=torch.bool)
            keep_mask[0, 0] = False
            keep_mask[0, 1] = False
            cache._retention_keep_mask = keep_mask

            # _select_response_offsets enforces retention regardless of full_refresh logic.
            selected = cache._select_response_offsets(block_mask, frame)

        selected_list = selected[0].tolist()
        self.assertNotIn(0, selected_list)
        self.assertNotIn(1, selected_list)
        # Active block positions 4 and 5 must be selected (forced).
        self.assertIn(4, selected_list)
        self.assertIn(5, selected_list)

    def test_layer_zero_refresh_only_retained(self) -> None:
        # Given: a retention mask with some positions dropped; attention is called for layer 0.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache, _add_retention_to_mask

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=2,
                mask_token_id=0,
                block_length=4,
            )
            # Set retention mask: drop response position 0.
            keep_mask = torch.ones(1, 6, dtype=torch.bool)
            keep_mask[0, 0] = False
            cache._retention_keep_mask = keep_mask
            cache._prompt_length = 2

            x = torch.zeros(1, 8, 4)  # [batch=1, seq_len=2+6, hidden=4]

        # When: the retention-to-mask function is applied for a layer-0 forward.
        modified_mask = _add_retention_to_mask(x, None, keep_mask, prompt_len=2)

        # Then: the modified mask has a large negative value at the dropped position's absolute index.
        self.assertIsNotNone(modified_mask)
        # Dropped response position 0 → absolute index prompt_len + 0 = 2
        self.assertLess(float(modified_mask[0, 0, 0, 2].item()), -1e30)
        # Retained position 1 → absolute index 3 → not masked
        self.assertAlmostEqual(float(modified_mask[0, 0, 0, 3].item()), 0.0, places=3)

    def test_active_block_tokens_always_selected(self) -> None:
        # Given: a retention mask that drops all non-active positions.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=0,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame(prompt_len=2, response_len=6)
            block_mask = _make_block_mask(response_len=6, active_start=4, active_end=6)
            cache._response_age = torch.zeros(1, 6, dtype=torch.long)
            cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)
            cache._previous_student_score = torch.zeros(1, 6, dtype=torch.float32)

            # Drop all non-active positions.
            keep_mask = torch.zeros(1, 6, dtype=torch.bool)
            keep_mask[0, 4] = True
            keep_mask[0, 5] = True
            cache._retention_keep_mask = keep_mask

            selected = cache._select_response_offsets(block_mask, frame)

        # Then: active positions 4 and 5 are always selected (forced), even with budget=0.
        selected_list = selected[0].tolist()
        self.assertIn(4, selected_list)
        self.assertIn(5, selected_list)

    def test_reset_clears_retention_state(self) -> None:
        # Given: a cache with a non-None retention mask.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=2,
                mask_token_id=0,
                block_length=4,
            )
            cache._retention_keep_mask = torch.ones(1, 6, dtype=torch.bool)
            self.assertIsNotNone(cache._retention_keep_mask)

            # When: reset is called.
            cache.reset()

        # Then: retention mask is cleared.
        self.assertIsNone(cache._retention_keep_mask)

    def test_multi_row_selection_resizes_state_when_generated_shape_changes(self) -> None:
        # Given: a two-row decode with row-specific active and retained positions.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")
            _toy_refresh_scorer(root / "refresh")

            from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache
            from src.frame import Frame

            cache = RuntimeTwoStudentCache(
                _Config(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=2,
                mask_token_id=0,
                block_length=4,
            )
            frame = Frame(
                prompts=torch.ones(2, 2, dtype=torch.long),
                generated_tokens=torch.ones(2, 4, dtype=torch.long),
                confidence=torch.zeros(2, 4),
                steps=torch.zeros(2, 4, dtype=torch.long),
            )
            block_mask = torch.tensor(
                [
                    [False, False, True, False],
                    [True, False, False, False],
                ]
            )
            cache._retention_keep_mask = torch.tensor(
                [
                    [False, True, True, False],
                    [True, False, True, False],
                ]
            )

            # When: offsets are selected for the batched step.
            selected = cache._select_response_offsets(block_mask, frame)

            resized_frame = Frame(
                prompts=torch.ones(2, 2, dtype=torch.long),
                generated_tokens=torch.ones(2, 3, dtype=torch.long),
                confidence=torch.zeros(2, 3),
                steps=torch.zeros(2, 3, dtype=torch.long),
            )
            cache._retention_keep_mask = torch.ones(2, 3, dtype=torch.bool)
            cache._select_response_offsets(torch.tensor([[True, False, False], [False, True, False]]), resized_frame)

        # Then: dropped per-row positions are excluded and state follows the new generated shape.
        self.assertNotIn(0, selected[0].tolist())
        self.assertNotIn(1, selected[1].tolist())
        self.assertEqual(tuple(cache._response_age.shape), (2, 3))

    def test_missing_retention_checkpoint_fails_closed(self) -> None:
        # Given: a retention checkpoint path that does not exist.
        from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_refresh_scorer(root / "refresh")

            # When/Then: construction raises because the checkpoint is missing.
            with self.assertRaises(Exception):
                RuntimeTwoStudentCache(
                    _Config(),
                    retention_checkpoint=root / "nonexistent_retention",
                    student_checkpoint=root / "refresh",
                    retention_ratio=0.5,
                    budget=2,
                    mask_token_id=0,
                    block_length=4,
                )

    def test_malformed_retention_checkpoint_fails_closed(self) -> None:
        # Given: a retention checkpoint directory with a corrupt config.json.
        from future_utility.runtime_two_student_cache import RuntimeTwoStudentCache

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            bad_ckpt = root / "bad_retention"
            bad_ckpt.mkdir()
            (bad_ckpt / "config.json").write_text(json.dumps({"checkpoint_schema": "wrong_schema"}))
            (bad_ckpt / "pytorch_model.bin").write_bytes(b"")
            _toy_refresh_scorer(root / "refresh")

            # When/Then: construction raises because schema is wrong.
            with self.assertRaises(Exception):
                RuntimeTwoStudentCache(
                    _Config(),
                    retention_checkpoint=bad_ckpt,
                    student_checkpoint=root / "refresh",
                    retention_ratio=0.5,
                    budget=2,
                    mask_token_id=0,
                    block_length=4,
                )

    def test_attention_mask_excludes_dropped_positions(self) -> None:
        # Given: a cache with a retention mask that drops response position 0.
        from future_utility.runtime_two_student_cache import _add_retention_to_mask

        prompt_len = 2
        response_len = 4
        keep_mask = torch.ones(1, response_len, dtype=torch.bool)
        keep_mask[0, 0] = False  # drop response position 0 → absolute position 2

        x = torch.zeros(1, prompt_len + response_len, 8, dtype=torch.float32)

        # When: no pre-existing attention mask.
        result = _add_retention_to_mask(x, None, keep_mask, prompt_len)

        # Then: the dropped position (absolute index 2) has a large negative value.
        self.assertIsNotNone(result)
        self.assertLess(float(result[0, 0, 0, 2].item()), -1e30)
        # Non-dropped positions have zero additive contribution.
        self.assertAlmostEqual(float(result[0, 0, 0, 3].item()), 0.0, places=3)
        self.assertAlmostEqual(float(result[0, 0, 0, 4].item()), 0.0, places=3)
        self.assertAlmostEqual(float(result[0, 0, 0, 5].item()), 0.0, places=3)

        # When: combining with an existing attention mask.
        existing = torch.zeros(1, 1, 1, prompt_len + response_len)
        combined = _add_retention_to_mask(x, existing, keep_mask, prompt_len)
        self.assertLess(float(combined[0, 0, 0, 2].item()), -1e30)

    def test_attention_mask_uses_input_dtype_floor_for_fp16(self) -> None:
        # Given: a float16 attention path with a dropped response key.
        from future_utility.runtime_two_student_cache import _add_retention_to_mask

        x = torch.zeros(1, 4, 8, dtype=torch.float16)
        keep = torch.tensor([[False, True]])

        # When: retention is converted to an additive attention mask.
        mask = _add_retention_to_mask(x, None, keep, prompt_len=2)

        # Then: the drop value is representable in the model dtype.
        self.assertEqual(mask.dtype, torch.float16)
        self.assertEqual(float(mask[0, 0, 0, 2].item()), float(torch.finfo(torch.float16).min))


if __name__ == "__main__":
    unittest.main()
