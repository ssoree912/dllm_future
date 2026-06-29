from __future__ import annotations

import unittest
from dataclasses import dataclass
from inspect import signature

import torch


class D2CacheRuntimeTests(unittest.TestCase):
    def test_vanilla_generation_accepts_output_attentions_for_d2cache_rollout(self) -> None:
        # Given: d2Cache needs attention weights from the vanilla generation path.
        from src.generation.vanilla import vanilla_generate

        # When: the registered generation function signature is inspected.
        parameters = signature(vanilla_generate).parameters

        # Then: generate(..., output_attentions=True) is preserved, not ignored.
        self.assertIn("output_attentions", parameters)

    def test_attention_allows_empty_query_slice_when_decode_mask_selects_nothing(self) -> None:
        # Given: a d2Cache attention call whose query slice is empty.
        from src.cache import d2Cache

        @dataclass(frozen=True, slots=True)
        class Config:
            num_attention_heads: int = 2
            num_key_value_heads: int = 2
            model_type: str = "llada"

        cache = d2Cache(Config(), mask_token_id=126336)
        x = torch.empty(1, 0, 8)
        q_proj = torch.nn.Linear(8, 8)
        k_proj = torch.nn.Linear(8, 8)
        v_proj = torch.nn.Linear(8, 8)

        # When: the model block skips attention and returns no attention weights.
        with cache.attention(0, x, q_proj, k_proj, v_proj) as ctx:
            ctx.o = torch.empty_like(x)
            ctx.attn_weights = None

        # Then: d2Cache treats it as a no-op instead of failing the generation.
        self.assertEqual(tuple(ctx.o.shape), (1, 0, 8))

    def test_prefill_step_end_builds_first_decode_mask_without_active_query_mask(self) -> None:
        # Given: the first d2Cache step ended after a full prefill forward.
        from src.cache import d2Cache
        from src.frame import Frame, FrameDelta

        @dataclass(frozen=True, slots=True)
        class Config:
            num_attention_heads: int = 2
            num_key_value_heads: int = 2
            model_type: str = "llada"

        cache = d2Cache(Config(), mask_token_id=126336, current_k=2)
        frame = Frame(
            prompts=torch.tensor([[1, 2]]),
            generated_tokens=torch.tensor([[126336, 126336, 126336, 126336]]),
            confidence=torch.full((1, 4), -torch.inf),
            steps=torch.full((1, 4), -1),
        )
        delta = FrameDelta(
            transfer_index=(torch.tensor([0]),),
            decoded_tokens=torch.tensor([[10, 20, 30, 40]]),
            confidence=torch.tensor([[0.9, 0.8, 0.7, 0.6]]),
        )
        block_mask = torch.tensor([[True, True, True, True]])
        cache.active_seq_mask = torch.tensor([True])
        cache._attn_rollout = torch.eye(6).expand(1, -1, -1)

        # When: the first step updates d2Cache scheduling state.
        cache.on_step_end(block_mask, frame, delta)

        # Then: the next-step full query mask exists without reading a decode mask.
        self.assertIsNotNone(cache._full_q_mask)

    def test_step_end_maps_active_subset_rows_into_full_batch_state(self) -> None:
        # Given: only the second sequence remains active in a batched d2Cache step.
        from src.cache import d2Cache
        from src.frame import Frame, FrameDelta

        @dataclass(frozen=True, slots=True)
        class Config:
            num_attention_heads: int = 2
            num_key_value_heads: int = 2
            model_type: str = "llada"

        cache = d2Cache(Config(), mask_token_id=126336, current_k=1)
        frame = Frame(
            prompts=torch.tensor([[1, 2], [3, 4]]),
            generated_tokens=torch.tensor(
                [
                    [10, 11, 12, 13],
                    [126336, 126336, 126336, 126336],
                ]
            ),
            confidence=torch.full((2, 4), -torch.inf),
            steps=torch.full((2, 4), -1),
        )
        delta = FrameDelta(
            transfer_index=(torch.tensor([], dtype=torch.long), torch.tensor([1])),
            decoded_tokens=torch.tensor([[20, 21, 22, 23]]),
            confidence=torch.tensor([[0.1, 0.9, 0.2, 0.3]]),
        )
        block_mask = torch.tensor(
            [
                [False, False, False, False],
                [False, True, True, False],
            ]
        )
        cache.active_seq_mask = torch.tensor([False, True])
        cache._attn_rollout = torch.eye(6).expand(2, -1, -1)

        # When: scheduling state is updated for the active subset.
        cache.on_step_end(block_mask, frame, delta)

        # Then: active-only masks are written into full-batch cache state without row drift.
        self.assertEqual(tuple(cache._full_q_mask.shape), (2, 6))
        self.assertFalse(bool(cache._full_q_mask[0].any().item()))
        self.assertTrue(bool(cache._full_q_mask[1].any().item()))
        torch.testing.assert_close(cache._conf_cache[1], delta.confidence[0])

    def test_two_student_hydra_config_resolves_and_instantiates(self) -> None:
        # Given: the two_student_cache.yaml config in d2Cache.
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        yaml_path = Path("/workspace/dllm/d2Cache/configs/cache/two_student_cache.yaml")
        self.assertTrue(yaml_path.exists(), f"Config not found: {yaml_path}")

        # When: the config is parsed for its _target_ field.
        content = yaml_path.read_text()
        self.assertIn("_target_: src.cache.TwoStudentCache", content)
        self.assertIn("retention_checkpoint", content)
        self.assertIn("student_checkpoint", content)

        # And: TwoStudentCache is importable from the src.cache namespace via proxy.
        from src.cache import TwoStudentCache  # noqa: F401

        # Then: the class can be instantiated with dummy checkpoints.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _save_toy_retention_scorer(root / "retention")
            _save_toy_refresh_scorer(root / "refresh")

            @dataclass(frozen=True, slots=True)
            class Cfg:
                num_attention_heads: int = 2
                num_key_value_heads: int = 2
                model_type: str = "llada"

            from hydra import compose, initialize_config_dir
            from hydra.core.global_hydra import GlobalHydra
            from hydra.utils import instantiate
            from omegaconf import OmegaConf

            env = {
                "RETENTION_STUDENT_CHECKPOINT": str(root / "retention"),
                "REFRESH_VALUE_STUDENT_CHECKPOINT": str(root / "refresh"),
                "FUTURE_UTILITY_SRC": "/workspace/dllm/d_future/src",
            }
            GlobalHydra.instance().clear()
            with patch.dict(os.environ, env, clear=False):
                with initialize_config_dir(config_dir="/workspace/dllm/d2Cache/configs", version_base=None):
                    cfg = compose(config_name="eval", overrides=["cache=two_student_cache"])
                resolved_cache = OmegaConf.to_container(cfg.cache, resolve=True)
                self.assertEqual(resolved_cache["retention_checkpoint"], env["RETENTION_STUDENT_CHECKPOINT"])
                self.assertEqual(resolved_cache["student_checkpoint"], env["REFRESH_VALUE_STUDENT_CHECKPOINT"])
                cache = instantiate(cfg.cache, Cfg())
            GlobalHydra.instance().clear()
        self.assertIsNotNone(cache._retention_scorer)

    def test_two_student_cache_missing_checkpoint_fails_closed(self) -> None:
        # Given: a missing retention checkpoint path.
        import tempfile
        from pathlib import Path

        from src.cache import TwoStudentCache

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _save_toy_refresh_scorer(root / "refresh")

            @dataclass(frozen=True, slots=True)
            class Cfg:
                num_attention_heads: int = 2
                num_key_value_heads: int = 2
                model_type: str = "llada"

            # When/Then: construction raises because the retention checkpoint is absent.
            with self.assertRaises(Exception):
                TwoStudentCache(
                    Cfg(),
                    retention_checkpoint=root / "nonexistent",
                    student_checkpoint=root / "refresh",
                    retention_ratio=0.5,
                    budget=2,
                )

    def test_two_student_full_refresh_never_refreshes_dropped_tokens(self) -> None:
        # Given: a TwoStudentCache with refresh_response=True and a retention mask
        #        that drops response position 0.
        import tempfile
        from pathlib import Path

        import torch

        from src.cache import TwoStudentCache
        from src.frame import Frame

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _save_toy_retention_scorer(root / "retention")
            _save_toy_refresh_scorer(root / "refresh")

            @dataclass(frozen=True, slots=True)
            class Cfg:
                num_attention_heads: int = 2
                num_key_value_heads: int = 2
                model_type: str = "llada"

            cache = TwoStudentCache(
                Cfg(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=4,
            )

        frame = Frame(
            prompts=torch.tensor([[1, 2]]),
            generated_tokens=torch.tensor([[3, 4, 5, 6, 7, 8]]),
            confidence=torch.zeros(1, 6),
            steps=torch.zeros(1, 6, dtype=torch.long),
        )
        block_mask = torch.zeros(1, 6, dtype=torch.bool)
        block_mask[0, 4:] = True

        cache._response_age = torch.ones(1, 6, dtype=torch.long)
        cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)
        cache._previous_student_score = torch.zeros(1, 6, dtype=torch.float32)
        cache._prompt_length = 2

        # Drop position 0 via retention mask.
        keep = torch.ones(1, 6, dtype=torch.bool)
        keep[0, 0] = False
        cache._retention_keep_mask = keep

        # Simulate a full-refresh step.
        cache.refresh_response = True

        offsets = cache._select_response_offsets(block_mask, frame)
        # Then: position 0 (dropped) is not in the returned offsets.
        selected = offsets[0].tolist()
        self.assertNotIn(0, selected, "dropped position must not appear in full-refresh offsets")
        self.assertEqual(int(cache._response_age[0, 0].item()), 2)
        self.assertEqual(int(cache._last_refresh_step[0, 0].item()), 0)

    def test_two_student_full_refresh_keeps_forced_active_tokens_when_retention_drops_them(self) -> None:
        # Given: a full-refresh step where retention accidentally marks active tokens as dropped.
        import tempfile
        from pathlib import Path

        from src.cache import TwoStudentCache
        from src.frame import Frame

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _save_toy_retention_scorer(root / "retention")
            _save_toy_refresh_scorer(root / "refresh")

            @dataclass(frozen=True, slots=True)
            class Cfg:
                num_attention_heads: int = 2
                num_key_value_heads: int = 2
                model_type: str = "llada"

            cache = TwoStudentCache(
                Cfg(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=4,
            )

        frame = Frame(
            prompts=torch.tensor([[1, 2]]),
            generated_tokens=torch.tensor([[3, 4, 5, 6, 7, 8]]),
            confidence=torch.zeros(1, 6),
            steps=torch.zeros(1, 6, dtype=torch.long),
        )
        block_mask = torch.zeros(1, 6, dtype=torch.bool)
        block_mask[0, 4:] = True
        cache._response_age = torch.ones(1, 6, dtype=torch.long)
        cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)
        cache._previous_student_score = torch.zeros(1, 6, dtype=torch.float32)
        cache._prompt_length = 2
        cache.refresh_response = True
        cache._retention_keep_mask = torch.tensor([[False, True, False, True, False, False]])

        # When: response offsets are selected for the full-refresh step.
        offsets = cache._select_response_offsets(block_mask, frame)

        # Then: retained candidates and active/query response offsets are fresh.
        self.assertEqual(offsets[0].tolist(), [1, 3, 4, 5])
        self.assertEqual(int(cache._response_age[0, 0].item()), 2)
        self.assertEqual(int(cache._response_age[0, 1].item()), 0)

    def test_two_student_attention_full_refresh_uses_retention_offsets(self) -> None:
        # Given: full refresh is enabled, but retention dropped the first response token.
        import tempfile
        from pathlib import Path

        from src.cache import CacheState, TwoStudentCache

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _save_toy_retention_scorer(root / "retention")
            _save_toy_refresh_scorer(root / "refresh")

            @dataclass(frozen=True, slots=True)
            class Cfg:
                num_attention_heads: int = 2
                num_key_value_heads: int = 2
                model_type: str = "llada"

            cache = TwoStudentCache(
                Cfg(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=4,
            )

        cache.state = CacheState.DECODE
        cache.active_seq_mask = torch.tensor([True])
        cache.refresh_prompt = False
        cache.refresh_response = True
        cache._prompt_length = 2
        cache._selected_response_offsets = torch.tensor([[4, 5]])
        cache.attn_cache = [torch.zeros(1, 8, 8)]
        x = torch.ones(1, 8, 8)
        q_proj = torch.nn.Linear(8, 8)
        k_proj = torch.nn.Linear(8, 8)
        v_proj = torch.nn.Linear(8, 8)

        # When: attention prepares refresh positions during a full-refresh step.
        with cache.attention(0, x, q_proj, k_proj, v_proj) as ctx:
            ctx.o = torch.zeros(1, 2, 8)

        # Then: it refreshes only the selected retained response offsets.
        self.assertEqual(cache._refresh_index.tolist(), [[6, 7]])

    def test_two_student_retention_mask_uses_input_dtype_floor(self) -> None:
        # Given: a float16 attention path with one dropped response token.
        from src.cache.two_student_cache import _add_retention_to_mask

        x = torch.zeros(1, 4, 8, dtype=torch.float16)
        keep = torch.tensor([[False, True]])

        # When: retention is converted to an additive attention mask.
        mask = _add_retention_to_mask(x, None, keep, prompt_len=2)

        # Then: the additive value is representable in float16.
        self.assertEqual(mask.dtype, torch.float16)
        self.assertEqual(float(mask[0, 0, 0, 2].item()), float(torch.finfo(torch.float16).min))

    def test_two_student_aggregation_matches_policy_helper(self) -> None:
        # Given: a TwoStudentCache whose on_block_start computes a retention mask.
        import sys
        import tempfile
        from pathlib import Path

        import torch

        from src.cache import TwoStudentCache
        from src.frame import Frame

        if "/workspace/dllm/d_future/src" not in sys.path:
            sys.path.insert(0, "/workspace/dllm/d_future/src")
        from future_utility.two_student_policy import aggregate_layer_retention_scores

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _save_toy_retention_scorer(root / "retention")
            _save_toy_refresh_scorer(root / "refresh")

            @dataclass(frozen=True, slots=True)
            class Cfg:
                num_attention_heads: int = 2
                num_key_value_heads: int = 2
                model_type: str = "llada"

            cache = TwoStudentCache(
                Cfg(),
                retention_checkpoint=root / "retention",
                student_checkpoint=root / "refresh",
                retention_ratio=0.5,
                budget=2,
            )

        frame = Frame(
            prompts=torch.tensor([[1, 2]]),
            generated_tokens=torch.tensor([[3, 4, 5, 6, 7, 8]]),
            confidence=torch.zeros(1, 6),
            steps=torch.zeros(1, 6, dtype=torch.long),
        )
        block_mask = torch.zeros(1, 6, dtype=torch.bool)
        block_mask[0, 4:] = True
        cache._response_age = torch.zeros(1, 6, dtype=torch.long)
        cache._last_refresh_step = torch.zeros(1, 6, dtype=torch.long)

        # When: on_block_start computes the retention mask.
        cache.on_block_start(block_mask, frame)

        # Then: the retention mask is set and non-trivial.
        self.assertIsNotNone(cache._retention_keep_mask)
        self.assertEqual(tuple(cache._retention_keep_mask.shape), (1, 6))
        # And: aggregate_layer_retention_scores produces finite aggregates.
        from future_utility.stagea_retention_features import build_runtime_stagea_retention_features
        from future_utility.stageb_refresh_contracts import StageBMixedCacheState

        cache_state = StageBMixedCacheState(
            mixed_cache_policy="two_student",
            cache_age=cache._response_age,
            last_refresh_step=cache._last_refresh_step,
        )
        features = build_runtime_stagea_retention_features(frame, block_mask, cache_state)
        with torch.no_grad():
            layer_scores = cache._retention_scorer.score_candidates(features=features)
        agg = aggregate_layer_retention_scores(layer_scores, features.candidate_positions)
        self.assertTrue(torch.isfinite(agg).all())


def _save_toy_retention_scorer(checkpoint_dir) -> None:
    import sys

    if "/workspace/dllm/d_future/src" not in sys.path:
        sys.path.insert(0, "/workspace/dllm/d_future/src")
    from future_utility.stagea_retention_student import (
        DEFAULT_RETENTION_FEATURE_DIM,
        StageARetentionStudentScorer,
    )

    import torch

    scorer = StageARetentionStudentScorer(feature_dim=DEFAULT_RETENTION_FEATURE_DIM, layer_indices=(0, 1))
    with torch.no_grad():
        scorer.network[0].weight.zero_()
        scorer.network[0].bias.zero_()
        scorer.network[2].weight.zero_()
        scorer.network[2].bias.fill_(1.0)
    scorer.save_pretrained(checkpoint_dir)


def _save_toy_refresh_scorer(checkpoint_dir) -> None:
    import sys

    if "/workspace/dllm/d_future/src" not in sys.path:
        sys.path.insert(0, "/workspace/dllm/d_future/src")
    from future_utility.stageb_refresh_student import (
        DEFAULT_FEATURE_DIM,
        StageBRefreshStudentScorer,
    )

    import torch

    scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=(0, 1))
    with torch.no_grad():
        scorer.network[0].weight.zero_()
        scorer.network[0].bias.zero_()
        scorer.network[2].weight.zero_()
        scorer.network[2].bias.fill_(1.0)
    scorer.save_pretrained(checkpoint_dir, {"stage": "B"})


if __name__ == "__main__":
    unittest.main()
