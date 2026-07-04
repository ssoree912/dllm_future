from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from tests.future_utility.test_runtime_retention_only_cache import _Config
from tests.future_utility.test_runtime_two_student_cache import (
    _make_block_mask,
    _make_frame,
    _toy_retention_scorer,
)


class RuntimeEvictionOnlyCacheTests(unittest.TestCase):
    def test_eviction_ratio_maps_to_keep_ratio(self) -> None:
        # Given: only a trained retention scorer exists.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")

            from future_utility.runtime_eviction_only_cache import RuntimeEvictionOnlyCache

            # When: the cache is configured to evict half of the response tokens.
            cache = RuntimeEvictionOnlyCache(
                _Config(),
                retention_checkpoint=root / "retention",
                eviction_ratio=0.5,
                mask_token_id=0,
                block_length=4,
            )

        # Then: it keeps the complementary half according to the learned scorer.
        self.assertEqual(cache._retention_ratio, 0.5)
        self.assertIsNotNone(cache._retention_scorer)

    def test_decode_offsets_are_only_the_active_block(self) -> None:
        # Given: an eviction-only cache in decode state with a two-token active block.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")

            from future_utility.runtime_eviction_only_cache import RuntimeEvictionOnlyCache
            from src.cache.base import CacheState

            cache = RuntimeEvictionOnlyCache(
                _Config(),
                retention_checkpoint=root / "retention",
                eviction_ratio=0.5,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame(response_len=6)
            block_mask = _make_block_mask(response_len=6, active_start=4, active_end=6)
            cache.active_seq_mask = torch.ones(1, dtype=torch.bool)
            cache.state = CacheState.DECODE

            # When: step selection runs.
            cache.on_step_start(block_mask, frame)

        # Then: eviction-only does not schedule extra refresh tokens.
        self.assertEqual(cache.selected_response_offsets.tolist(), [[4, 5]])

    def test_cache_surface_exposes_eviction_only_cache(self) -> None:
        # Given: only a trained retention scorer exists.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")

            from src.cache import EvictionOnlyCache

            # When: the public cache surface is constructed.
            cache = EvictionOnlyCache(
                _Config(),
                retention_checkpoint=root / "retention",
                eviction_ratio=0.5,
            )

        # Then: the cache maps eviction ratio onto learned top-k retention.
        self.assertEqual(cache._retention_ratio, 0.5)
