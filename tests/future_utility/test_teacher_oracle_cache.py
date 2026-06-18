from __future__ import annotations

import unittest

import torch


class TeacherOracleCacheTests(unittest.TestCase):
    def test_prompt_keep_mask_selects_teacher_top_count(self) -> None:
        # Given: teacher scores favor prompt candidates 1 and 3.
        from future_utility.teacher_oracle_cache import prompt_keep_mask

        teacher_norm = torch.tensor([[0.1, 0.9, 0.2, 0.8]], dtype=torch.float32)
        candidate_indices = torch.arange(4, dtype=torch.long)

        # When: two oracle cache slots are available.
        keep_mask = prompt_keep_mask(
            teacher_norm=teacher_norm,
            candidate_indices=candidate_indices,
            prompt_len=4,
            keep_count=2,
        )

        # Then: only the top teacher positions are visible as prompt keys.
        self.assertEqual(keep_mask.tolist(), [False, True, False, True])

    def test_prompt_key_mask_preserves_response_keys(self) -> None:
        # Given: an attention mask for five keys where only prompt key 1 survives.
        from future_utility.teacher_oracle_cache import apply_prompt_key_mask

        attention_mask = torch.zeros((1, 1, 5, 5), dtype=torch.float32)
        keep_mask = torch.tensor([[False, True, False]], dtype=torch.bool)

        # When: the prompt key mask is applied.
        masked = apply_prompt_key_mask(
            attention_mask=attention_mask,
            prompt_keep_mask=keep_mask,
            seq_len=5,
            query_len=5,
            dtype=torch.float32,
        )

        # Then: evicted prompt keys are masked and response keys remain visible.
        self.assertLess(masked[0, 0, 0, 0].item(), -1e20)
        self.assertEqual(masked[0, 0, 0, 1].item(), 0.0)
        self.assertLess(masked[0, 0, 0, 2].item(), -1e20)
        self.assertEqual(masked[0, 0, 0, 3].item(), 0.0)
        self.assertEqual(masked[0, 0, 0, 4].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
