from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from tests.future_utility.test_runtime_retention_only_cache import _Config
from tests.future_utility.test_runtime_two_student_cache import _make_block_mask, _make_frame


def _toy_hidden_scorer(checkpoint_dir: Path) -> None:
    from future_utility.stageb_hidden_student import StageBHiddenStudentScorer, StageBHiddenStudentSpec

    scorer = StageBHiddenStudentScorer(
        spec=StageBHiddenStudentSpec(hidden_dim=4, prior_dim=5, layer_indices=(0, 1)),
        layer_embedding_dim=2,
        scorer_dim=8,
    )
    with torch.no_grad():
        for parameter in scorer.parameters():
            parameter.zero_()
        scorer.network[2].bias.fill_(1.0)
    scorer.save_pretrained(checkpoint_dir, {"stage": "B"})


class RuntimeHiddenEvictionOnlyCacheTests(unittest.TestCase):
    def test_hidden_eviction_cache_loads_stageb_hidden_checkpoint(self) -> None:
        # Given: a trained hidden-state Stage-B scorer exists.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_hidden_scorer(root / "hidden")

            from future_utility.runtime_hidden_eviction_only_cache import RuntimeHiddenEvictionOnlyCache

            # When: the hidden eviction-only cache is constructed.
            cache = RuntimeHiddenEvictionOnlyCache(
                _Config(),
                student_checkpoint=root / "hidden",
                eviction_ratio=0.5,
                mask_token_id=0,
                block_length=4,
            )

        # Then: it loads the hidden student checkpoint, not the scalar retention checkpoint.
        self.assertIsNotNone(cache._student_scorer)
        self.assertEqual(cache._retention_ratio, 0.5)

    def test_hidden_eviction_keeps_active_block_and_top_half_candidates(self) -> None:
        # Given: a hidden eviction cache in decode state with a two-token active block.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_hidden_scorer(root / "hidden")

            from future_utility.runtime_hidden_eviction_only_cache import RuntimeHiddenEvictionOnlyCache
            from src.cache.base import CacheState

            cache = RuntimeHiddenEvictionOnlyCache(
                _Config(),
                student_checkpoint=root / "hidden",
                eviction_ratio=0.5,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame(prompt_len=2, response_len=6)
            block_mask = _make_block_mask(response_len=6, active_start=4, active_end=6)
            hidden = torch.ones(1, 8, 4)
            cache.active_seq_mask = torch.ones(1, dtype=torch.bool)
            cache.state = CacheState.DECODE
            cache.on_step_start(block_mask, frame)

            # When: layer 0 hidden states are scored for eviction.
            cache._update_keep_mask(0, hidden)
            keep_mask = cache._retention_keep_mask

        # Then: the active block is always kept and half of non-active candidates are retained.
        self.assertIsNotNone(keep_mask)
        self.assertEqual(keep_mask.tolist(), [[True, True, False, False, True, True]])

    def test_cache_surface_exposes_hidden_eviction_only_cache(self) -> None:
        # Given: a trained hidden-state Stage-B scorer exists.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_hidden_scorer(root / "hidden")

            from src.cache import HiddenEvictionOnlyCache

            # When: the public cache surface is constructed.
            cache = HiddenEvictionOnlyCache(
                _Config(),
                student_checkpoint=root / "hidden",
                eviction_ratio=0.5,
            )

        # Then: the cache maps eviction ratio onto hidden-student top-k retention.
        self.assertEqual(cache._retention_ratio, 0.5)

    def test_empty_candidate_pool_keeps_every_response_token(self) -> None:
        # Given: the active block covers the entire response, leaving no eviction candidates.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_hidden_scorer(root / "hidden")

            from future_utility.runtime_hidden_eviction_only_cache import RuntimeHiddenEvictionOnlyCache
            from src.cache.base import CacheState

            cache = RuntimeHiddenEvictionOnlyCache(
                _Config(),
                student_checkpoint=root / "hidden",
                eviction_ratio=0.5,
                mask_token_id=0,
                block_length=6,
            )
            frame = _make_frame(prompt_len=2, response_len=6)
            block_mask = _make_block_mask(response_len=6, active_start=0, active_end=6)
            hidden = torch.ones(1, 8, 4)
            cache.active_seq_mask = torch.ones(1, dtype=torch.bool)
            cache.state = CacheState.DECODE
            cache.on_step_start(block_mask, frame)

            # When: layer 0 hidden states are scored.
            cache._update_keep_mask(0, hidden)
            keep_mask = cache._retention_keep_mask

        # Then: the policy falls back to keep-all instead of failing.
        self.assertIsNotNone(keep_mask)
        self.assertEqual(keep_mask.tolist(), [[True, True, True, True, True, True]])
