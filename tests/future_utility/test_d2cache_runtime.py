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


if __name__ == "__main__":
    unittest.main()
