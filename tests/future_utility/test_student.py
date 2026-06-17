from __future__ import annotations

import unittest

import torch


class FutureUtilityStudentLossTests(unittest.TestCase):
    def test_pairwise_ranking_loss_is_zero_for_uniform_teacher_labels(self) -> None:
        # Given: a teacher row with no preference between candidates.
        from future_utility.student import pairwise_ranking_loss

        pred = torch.full((1, 4), 0.25, dtype=torch.float32, requires_grad=True)
        target = torch.full((1, 4), 0.25, dtype=torch.float32)

        # When: ranking loss is computed.
        loss = pairwise_ranking_loss(pred, target)
        loss.backward()

        # Then: no artificial margin is imposed on tied labels.
        self.assertEqual(float(loss.item()), 0.0)
        self.assertTrue(torch.allclose(pred.grad, torch.zeros_like(pred)))

    def test_distillation_loss_handles_single_candidate_without_rank_penalty(self) -> None:
        # Given: an eviction set with one candidate.
        from future_utility.student import distillation_loss, pairwise_ranking_loss

        pred_scores = torch.zeros((1, 1), dtype=torch.float32)
        target = torch.ones((1, 1), dtype=torch.float32)

        # When: ranking and full distillation losses are computed.
        rank_loss = pairwise_ranking_loss(torch.ones_like(target), target)
        loss = distillation_loss(pred_scores, target)

        # Then: ranking contributes zero and the perfect one-candidate distribution is free.
        self.assertEqual(float(rank_loss.item()), 0.0)
        self.assertEqual(float(loss.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
