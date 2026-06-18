from __future__ import annotations

import unittest

import torch


class CacheBudgetTests(unittest.TestCase):
    def test_topk_keep_indices_by_count_caps_at_candidate_width(self) -> None:
        # Given: d2Cache's default keep count is larger than the candidate width.
        from future_utility.cache_budget import topk_keep_indices_by_count

        scores = torch.tensor([[0.1, 0.9, 0.2]], dtype=torch.float32)

        # When: keep-count top-k is computed.
        keep = topk_keep_indices_by_count(scores, keep_count=32)

        # Then: all candidates are kept in sorted index order.
        self.assertEqual(keep.tolist(), [[0, 1, 2]])

    def test_topk_keep_indices_by_count_selects_highest_scores(self) -> None:
        # Given: five candidates with utility concentrated on positions 1 and 4.
        from future_utility.cache_budget import topk_keep_indices_by_count

        scores = torch.tensor([[0.1, 0.9, 0.2, 0.3, 0.8]], dtype=torch.float32)

        # When: only two cache slots are available.
        keep = topk_keep_indices_by_count(scores, keep_count=2)

        # Then: the top-scoring candidates are kept and returned in sequence order.
        self.assertEqual(keep.tolist(), [[1, 4]])

    def test_topk_keep_indices_by_count_rejects_non_positive_budget(self) -> None:
        # Given: a positive-width score tensor and an invalid d2Cache budget.
        from future_utility.cache_budget import CacheBudgetError, topk_keep_indices_by_count

        scores = torch.tensor([[0.1, 0.9]], dtype=torch.float32)

        # When / Then: the budget is rejected at the boundary.
        with self.assertRaises(CacheBudgetError):
            topk_keep_indices_by_count(scores, keep_count=0)


if __name__ == "__main__":
    unittest.main()
