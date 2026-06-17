from __future__ import annotations

import unittest

import torch


class FutureUtilityTeacherTests(unittest.TestCase):
    def test_all_teachers_normalize_labels_and_rank_consistently(self) -> None:
        # Given: three teacher signal tensors over the same four prefix candidates.
        from future_utility.teachers import (
            TeacherName,
            build_attention_teacher,
            build_gradient_teacher,
            build_loo_teacher,
            topk_keep_indices,
        )

        candidates = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        token_weights = torch.tensor([1.0, 2.0], dtype=torch.float32)
        attention = torch.tensor(
            [
                [
                    [[0.1, 0.6, 0.2, 0.1], [0.0, 0.5, 0.4, 0.1]],
                    [[0.2, 0.1, 0.6, 0.1], [0.3, 0.1, 0.5, 0.1]],
                ]
            ],
            dtype=torch.float32,
        )
        key_grads = torch.zeros((1, 2, 4, 2), dtype=torch.float32)
        value_grads = torch.zeros_like(key_grads)
        key_grads[0, :, 2, :] = 2.0
        value_grads[0, :, 1, :] = 1.0
        loo_divergence = torch.tensor(
            [[[0.0, 0.3, 0.7, 0.1], [0.0, 0.1, 0.9, 0.2]]],
            dtype=torch.float32,
        )

        # When: labels are built for all three teachers.
        labels = [
            build_attention_teacher(attention, candidates, token_weights=token_weights),
            build_gradient_teacher(
                key_grads,
                value_grads,
                candidates,
                token_weights=token_weights,
            ),
            build_loo_teacher(loo_divergence, candidates, token_weights=token_weights),
        ]

        # Then: every teacher returns the same normalized shape and top candidate.
        self.assertEqual([label.teacher for label in labels], list(TeacherName))
        for label in labels:
            self.assertEqual(tuple(label.normalized.shape), (1, 4))
            self.assertTrue(torch.allclose(label.normalized.sum(dim=-1), torch.ones(1)))
            self.assertEqual(topk_keep_indices(label.normalized, retention=0.25).tolist(), [[2]])

    def test_zero_teacher_scores_fall_back_to_uniform_distribution(self) -> None:
        # Given: a layer where the teacher signal is all zeros.
        from future_utility.teachers import normalize_scores

        raw = torch.zeros((2, 3), dtype=torch.float32)

        # When: scores are normalized.
        normalized = normalize_scores(raw)

        # Then: labels remain finite and distribute mass uniformly.
        expected = torch.full((2, 3), 1.0 / 3.0, dtype=torch.float32)
        self.assertTrue(torch.allclose(normalized, expected))

    def test_topk_keep_indices_uses_ceil_and_stable_index_ties(self) -> None:
        # Given: tied scores and a retention ratio that requires ceiling.
        from future_utility.teachers import topk_keep_indices

        scores = torch.tensor([[0.1, 0.7, 0.7, 0.2]], dtype=torch.float32)

        # When: the retention count is computed and ties are ranked.
        keep_indices = topk_keep_indices(scores, retention=0.26)

        # Then: two candidates are kept, sorted by index after lower-index tie break.
        self.assertEqual(keep_indices.tolist(), [[1, 2]])


if __name__ == "__main__":
    unittest.main()
