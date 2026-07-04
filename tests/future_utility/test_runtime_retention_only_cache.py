from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import torch

from tests.future_utility.test_runtime_two_student_cache import (
    _make_block_mask,
    _make_frame,
    _toy_retention_scorer,
)


@dataclass(frozen=True, slots=True)
class _Config:
    num_attention_heads: int = 2
    num_key_value_heads: int = 2
    model_type: str = "llada"


class RuntimeRetentionOnlyCacheTests(unittest.TestCase):
    def test_constructs_without_refresh_student_checkpoint(self) -> None:
        # Given: only a trained retention checkpoint exists.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")

            from future_utility.runtime_retention_only_cache import RuntimeRetentionOnlyCache

            # When: the retention-only runtime cache is constructed.
            cache = RuntimeRetentionOnlyCache(
                _Config(),
                retention_checkpoint=root / "retention",
                retention_ratio=0.5,
                mask_token_id=0,
                block_length=4,
            )

        # Then: it loaded the retention scorer without needing a refresh scorer.
        self.assertIsNotNone(cache._retention_scorer)

    def test_decode_offsets_are_only_the_active_block(self) -> None:
        # Given: a retention-only cache in decode state with a two-token active block.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _toy_retention_scorer(root / "retention")

            from src.cache.base import CacheState
            from future_utility.runtime_retention_only_cache import RuntimeRetentionOnlyCache

            cache = RuntimeRetentionOnlyCache(
                _Config(),
                retention_checkpoint=root / "retention",
                retention_ratio=0.5,
                mask_token_id=0,
                block_length=4,
            )
            frame = _make_frame(response_len=6)
            block_mask = _make_block_mask(response_len=6, active_start=4, active_end=6)
            cache.active_seq_mask = torch.ones(1, dtype=torch.bool)
            cache.state = CacheState.DECODE

            # When: step selection runs.
            cache.on_step_start(block_mask, frame)

        # Then: no extra non-active response token is selected for refresh.
        self.assertEqual(cache.selected_response_offsets.tolist(), [[4, 5]])
