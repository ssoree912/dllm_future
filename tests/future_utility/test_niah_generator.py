from __future__ import annotations

import random
import unittest


class _FakeTokenizer:
    """Whitespace tokenizer: 1 token per space-separated word, stable ids by vocab.

    Deterministic and dependency-free so the generator's token-budget / span logic can
    be unit-tested on CPU without downloading the LLaDA tokenizer.
    """

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def _id(self, tok: str) -> int:
        return self._vocab.setdefault(tok, len(self._vocab) + 1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._id(t) for t in text.split()]


class NiahGeneratorTests(unittest.TestCase):
    def setUp(self) -> None:
        from tasks.ruler_niah.gen_niah import build_sample

        self._build_sample = build_sample
        self._tok = _FakeTokenizer()

    def test_needle_char_span_slices_the_needle_text(self) -> None:
        # The recorded char span must carve exactly the needle sentence out of the prompt.
        sample = self._build_sample(
            sample_id="t0",
            tokenizer=self._tok,
            target_ctx=400,
            depth=0.5,
            rng=random.Random(1),
        )
        lo, hi = sample.needle_char_span
        self.assertEqual(sample.prompt[lo:hi], sample.needle_text)

    def test_needle_token_span_is_consistent_and_nonempty(self) -> None:
        sample = self._build_sample(
            sample_id="t1",
            tokenizer=self._tok,
            target_ctx=400,
            depth=0.1,
            rng=random.Random(2),
        )
        lo, hi = sample.needle_token_span
        self.assertLess(lo, hi)
        self.assertLessEqual(hi, sample.prompt_token_len)

    def test_depth_controls_needle_position(self) -> None:
        # A deeper needle must start later in the prompt than a shallow one.
        shallow = self._build_sample(
            sample_id="s", tokenizer=self._tok, target_ctx=800, depth=0.1,
            rng=random.Random(3),
        )
        deep = self._build_sample(
            sample_id="d", tokenizer=self._tok, target_ctx=800, depth=0.9,
            rng=random.Random(3),
        )
        self.assertLess(shallow.needle_char_span[0], deep.needle_char_span[0])

    def test_answer_appears_only_once_in_prompt_body(self) -> None:
        # The magic number must be unique so exact-match / needle-recall is unambiguous.
        sample = self._build_sample(
            sample_id="u", tokenizer=self._tok, target_ctx=600, depth=0.5,
            rng=random.Random(4),
        )
        self.assertEqual(sample.prompt.count(sample.answer), 1)

    def test_marker_ids_are_a_prefix_subsequence_of_the_needle(self) -> None:
        # The runtime locator matches marker_token_ids inside the prompt token stream;
        # they must equal the encoding of " The special magic" and sit at the needle start.
        from tasks.ruler_niah.gen_niah import marker_token_ids

        marker = marker_token_ids(self._tok)
        sample = self._build_sample(
            sample_id="m", tokenizer=self._tok, target_ctx=500, depth=0.5,
            rng=random.Random(5),
        )
        ids = self._tok.encode(sample.prompt, add_special_tokens=False)
        # marker must occur as a contiguous subsequence somewhere in the prompt tokens.
        found = any(ids[i : i + len(marker)] == marker for i in range(len(ids)))
        self.assertTrue(found)


if __name__ == "__main__":
    unittest.main()
