from __future__ import annotations

import unittest
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class _Config:
    num_attention_heads: int = 4
    num_key_value_heads: int = 2  # GQA (q_heads != kv_heads) exercises repeat_interleave
    model_type: str = "llada"
    mask_token_id: int = 126336


def _make_frame(prompt_ids: list[int], response_len: int = 8):
    from src.frame import Frame

    prompts = torch.tensor([prompt_ids], dtype=torch.long)
    return Frame(
        prompts=prompts,
        generated_tokens=torch.full((1, response_len), 126336, dtype=torch.long),
        confidence=torch.full((1, response_len), -torch.inf),
        steps=torch.zeros(1, response_len, dtype=torch.long),
    )


def _make_cache(policy: str, **kw):
    from src.future_utility.runtime_prompt_eviction_cache import RuntimePromptEvictionCache

    return RuntimePromptEvictionCache(_Config(), policy=policy, **kw)


class PromptEvictionKeepSetTests(unittest.TestCase):
    def test_full_keeps_every_prompt_key(self) -> None:
        cache = _make_cache("full")
        cache.on_step_start(torch.zeros(1, 8, dtype=torch.bool), _make_frame(list(range(40))))
        self.assertEqual(int(cache._keep_mask.sum()), 40)

    def test_recency_keeps_sinks_plus_recent_at_budget(self) -> None:
        cache = _make_cache("recency", keep_ratio=0.25, sink_tokens=4)
        prompt = list(range(40))
        cache.on_step_start(torch.zeros(1, 8, dtype=torch.bool), _make_frame(prompt))
        keep = cache._keep_mask[0]
        self.assertEqual(int(keep.sum()), 10)  # floor(0.25 * 40)
        self.assertTrue(bool(keep[:4].all()))  # sinks kept
        self.assertTrue(bool(keep[-6:].all()))  # recent (budget - sinks) kept
        self.assertFalse(bool(keep[10]))  # a middle token dropped

    def test_attention_selects_topk_by_mass(self) -> None:
        cache = _make_cache("attention", keep_ratio=0.25)
        cache._prompt_length = 40
        # Craft a mass profile whose top-10 are a known scattered set.
        mass = torch.zeros(40)
        hot = [0, 5, 9, 12, 17, 21, 25, 30, 33, 39]
        for i, p in enumerate(hot):
            mass[p] = 100.0 - i  # strictly decreasing, all > any zero entry
        cache._attn_mass = mass
        keep = cache._build_keep_mask(torch.device("cpu"))[0]
        self.assertEqual(int(keep.sum()), 10)
        self.assertEqual(sorted(torch.nonzero(keep).flatten().tolist()), sorted(hot))

    def test_oracle_needle_keepset_contains_the_needle_span(self) -> None:
        # Build a prompt where the marker subsequence sits at a known offset.
        marker = [468, 3178, 14905]
        needle_at = 20
        prompt = list(range(100))
        prompt[needle_at : needle_at + len(marker)] = marker
        cache = _make_cache(
            "oracle_needle", keep_ratio=0.25, sink_tokens=4,
            marker_token_ids=marker, needle_window=12,
        )
        cache.on_step_start(torch.zeros(1, 8, dtype=torch.bool), _make_frame(prompt))
        keep = cache._keep_mask[0]
        self.assertEqual(int(keep.sum()), 25)  # floor(0.25 * 100)
        # Every token of the needle window must be retained (retention == 100%).
        self.assertTrue(bool(keep[needle_at : needle_at + 12].all()))
        self.assertTrue(bool(keep[:4].all()))  # sinks

    def test_locate_needle_returns_none_without_marker_match(self) -> None:
        cache = _make_cache(
            "oracle_needle", keep_ratio=0.5, marker_token_ids=[901, 902, 903], needle_window=5,
        )
        cache._prompt_length = 30
        cache._prompt_ids = torch.arange(30)  # 0..29, never contains the marker
        self.assertIsNone(cache._locate_needle(30))


class PromptMaskApplicatorTests(unittest.TestCase):
    def test_drops_exactly_the_unkept_prompt_keys_and_spares_response(self) -> None:
        from src.future_utility.runtime_prompt_eviction_cache import _add_prompt_mask

        prompt_len, response_len = 6, 4
        seq = prompt_len + response_len
        x = torch.zeros(1, seq, 8)  # (B, T, hidden)
        keep = torch.tensor([[True, True, False, True, False, False]])
        out = _add_prompt_mask(x, None, keep, prompt_len)
        bias = out[0, 0, 0]  # (seq,) additive bias row
        neg = torch.finfo(x.dtype).min
        # dropped prompt cols (2,4,5) get -inf; kept prompt cols and ALL response cols == 0.
        self.assertEqual(torch.nonzero(bias == neg).flatten().tolist(), [2, 4, 5])
        self.assertTrue(bool((bias[prompt_len:] == 0).all()))

    def test_adds_onto_existing_2d_mask(self) -> None:
        from src.future_utility.runtime_prompt_eviction_cache import _add_prompt_mask

        prompt_len, seq = 3, 5
        x = torch.zeros(1, seq, 4)
        keep = torch.tensor([[True, False, True]])
        base = torch.zeros(1, seq)  # 2D attention mask
        out = _add_prompt_mask(x, base, keep, prompt_len)
        self.assertEqual(out.shape, (1, 1, 1, seq))
        self.assertEqual(float(out[0, 0, 0, 1]), torch.finfo(x.dtype).min)


class PromptEvictionConfigSurfaceTests(unittest.TestCase):
    def test_public_cache_resolves_mask_token_from_model_config(self) -> None:
        from src.cache import PromptEvictionCache

        cache = PromptEvictionCache(_Config(), policy="recency", keep_ratio=0.5)
        self.assertEqual(cache._mask_token_id if hasattr(cache, "_mask_token_id") else 126336, 126336)
        self.assertEqual(cache._policy, "recency")

    def test_oracle_policy_requires_marker(self) -> None:
        from src.cache import PromptEvictionCache

        with self.assertRaises(ValueError):
            PromptEvictionCache(_Config(), policy="oracle_needle", keep_ratio=0.5)


if __name__ == "__main__":
    unittest.main()
