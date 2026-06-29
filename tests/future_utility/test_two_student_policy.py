from __future__ import annotations

import unittest

import torch


class TwoStudentPolicyTests(unittest.TestCase):
    def test_aggregates_retention_scores_by_finite_masked_mean(self) -> None:
        # Given: per-layer retention scores with non-finite unobserved entries.
        from future_utility.two_student_policy import aggregate_layer_retention_scores

        retention_scores = torch.tensor(
            [
                [1.0, float("nan"), -1.0],
                [3.0, 4.0, float("inf")],
                [float("-inf"), 8.0, float("nan")],
            ],
            dtype=torch.float32,
        )

        # When: token-level candidate scores are aggregated.
        candidate_scores = aggregate_layer_retention_scores(retention_scores, torch.tensor([2, 4, 6]))

        # Then: each candidate score is the mean over only observed finite layers.
        self.assertTrue(torch.allclose(candidate_scores, torch.tensor([2.0, 6.0, -1.0])))

    def test_selects_top_retention_scores_and_scatters_keep_mask(self) -> None:
        # Given: four response candidates and separate prompt/active protection.
        from future_utility.two_student_policy import TwoStudentPolicyConfig, select_retention_keep_mask

        config = TwoStudentPolicyConfig(
            batch_size=2,
            prompt_length=2,
            response_length=6,
            retention_keep_count=2,
            refresh_budget=1,
            active_query_positions=(4,),
        )
        retention_scores = torch.tensor(
            [
                [0.1, 0.9, float("nan"), 0.3],
                [0.2, 0.7, float("nan"), 0.5],
            ],
            dtype=torch.float32,
        )

        # When: the retention policy selects candidates to keep.
        decision = select_retention_keep_mask(retention_scores, torch.tensor([2, 3, 5, 7]), config)

        # Then: top retained candidates preserve original candidate order in the response mask.
        self.assertEqual(decision.kept_candidate_positions, (3, 7))
        self.assertEqual(decision.dropped_candidate_positions, (2, 5))
        self.assertEqual(
            decision.keep_mask.tolist(),
            [
                [False, True, True, False, False, True],
                [False, True, True, False, False, True],
            ],
        )

    def test_retention_ratio_uses_floor_count_and_drops_unobserved_candidates(self) -> None:
        # Given: a ratio budget and one non-protected candidate with no observed finite score.
        from future_utility.two_student_policy import TwoStudentPolicyConfig, select_retention_keep_mask

        config = TwoStudentPolicyConfig(
            batch_size=1,
            prompt_length=1,
            response_length=5,
            retention_ratio=0.5,
            refresh_budget=1,
            active_query_positions=(),
        )
        retention_scores = torch.tensor(
            [
                [float("nan"), 0.7, 0.8, 0.2],
                [float("inf"), 0.9, 0.4, 0.3],
            ],
            dtype=torch.float32,
        )

        # When: the keep count is derived from the ratio.
        decision = select_retention_keep_mask(retention_scores, torch.tensor([1, 2, 3, 4]), config)

        # Then: the unobserved candidate fails closed and only the top observed candidates are retained.
        self.assertEqual(decision.kept_candidate_positions, (2, 3))
        self.assertEqual(decision.dropped_candidate_positions, (1, 4))
        self.assertEqual(decision.keep_mask.tolist(), [[False, True, True, False, False]])

    def test_refresh_picks_only_kept_positive_scores(self) -> None:
        # Given: retained candidates and refresh scores where only kept positives are eligible.
        from future_utility.two_student_policy import (
            TwoStudentPolicyConfig,
            select_refresh_mask_after_retention,
            select_retention_keep_mask,
        )

        config = TwoStudentPolicyConfig(
            batch_size=1,
            prompt_length=2,
            response_length=5,
            retention_keep_count=2,
            refresh_budget=1,
            refresh_threshold=0.0,
            active_query_positions=(5,),
        )
        decision = select_retention_keep_mask(
            torch.tensor([[0.1, 0.9, 0.2]], dtype=torch.float32),
            torch.tensor([2, 3, 6]),
            config,
        )

        # When: refresh runs after retention.
        refreshed = select_refresh_mask_after_retention(
            torch.tensor([-0.2, 0.6, -0.1], dtype=torch.float32),
            decision,
        )

        # Then: the refresh mask is a subset of the keep mask and uses the original candidate positions.
        self.assertEqual(refreshed.refreshed_candidate_positions, (3,))
        self.assertEqual(refreshed.refresh_mask.tolist(), [[False, True, False, False, False]])
        self.assertTrue(torch.all(refreshed.refresh_mask <= refreshed.keep_mask))

    def test_rejects_duplicate_and_malformed_candidate_positions(self) -> None:
        # Given: otherwise valid policy inputs.
        from future_utility.records import RecordSchemaError
        from future_utility.two_student_policy import TwoStudentPolicyConfig, select_retention_keep_mask

        config = TwoStudentPolicyConfig(
            batch_size=1,
            prompt_length=1,
            response_length=3,
            retention_keep_count=1,
            refresh_budget=1,
        )
        scores = torch.tensor([[0.1, 0.2]], dtype=torch.float32)

        # When / Then: duplicate and out-of-range candidates are rejected at the boundary.
        with self.assertRaises(RecordSchemaError):
            select_retention_keep_mask(scores, torch.tensor([1, 1]), config)
        with self.assertRaises(RecordSchemaError):
            select_retention_keep_mask(scores, torch.tensor([[1, 2]]), config)
        with self.assertRaises(RecordSchemaError):
            select_retention_keep_mask(scores, torch.tensor([1, 4]), config)

    def test_rejects_invalid_budgets_and_threshold(self) -> None:
        # Given / When / Then: invalid policy config values are rejected immediately.
        from future_utility.records import RecordSchemaError
        from future_utility.two_student_policy import TwoStudentPolicyConfig

        with self.assertRaises(RecordSchemaError):
            TwoStudentPolicyConfig(
                batch_size=1,
                prompt_length=0,
                response_length=3,
                retention_keep_count=0,
                refresh_budget=1,
            )
        with self.assertRaises(RecordSchemaError):
            TwoStudentPolicyConfig(
                batch_size=1,
                prompt_length=0,
                response_length=3,
                retention_ratio=0.0,
                refresh_budget=1,
            )
        with self.assertRaises(RecordSchemaError):
            TwoStudentPolicyConfig(
                batch_size=1,
                prompt_length=0,
                response_length=3,
                retention_keep_count=1,
                refresh_budget=0,
            )
        with self.assertRaises(RecordSchemaError):
            TwoStudentPolicyConfig(
                batch_size=1,
                prompt_length=0,
                response_length=3,
                retention_keep_count=1,
                refresh_budget=1,
                refresh_threshold=float("nan"),
            )

    def test_rejects_refreshing_dropped_candidate(self) -> None:
        # Given: retention dropped a candidate before refresh scoring.
        from future_utility.records import RecordSchemaError
        from future_utility.two_student_policy import (
            TwoStudentPolicyConfig,
            select_refresh_mask_after_retention,
            select_retention_keep_mask,
        )

        config = TwoStudentPolicyConfig(
            batch_size=1,
            prompt_length=0,
            response_length=4,
            retention_keep_count=1,
            refresh_budget=1,
            refresh_threshold=0.0,
        )
        decision = select_retention_keep_mask(
            torch.tensor([[0.9, 0.1]], dtype=torch.float32),
            torch.tensor([1, 3]),
            config,
        )

        # When / Then: a positive refresh score for the dropped candidate is rejected.
        with self.assertRaises(RecordSchemaError):
            select_refresh_mask_after_retention(torch.tensor([-0.1, 0.8], dtype=torch.float32), decision)

    def test_rejects_malformed_score_tensors(self) -> None:
        # Given: a valid policy config.
        from future_utility.records import RecordSchemaError
        from future_utility.two_student_policy import (
            TwoStudentPolicyConfig,
            aggregate_layer_retention_scores,
            select_refresh_mask_after_retention,
            select_retention_keep_mask,
        )

        config = TwoStudentPolicyConfig(
            batch_size=1,
            prompt_length=0,
            response_length=3,
            retention_keep_count=1,
            refresh_budget=1,
        )

        # When / Then: tensor rank and width mismatches are rejected.
        with self.assertRaises(RecordSchemaError):
            aggregate_layer_retention_scores(torch.tensor([0.1, 0.2]), torch.tensor([1, 2]))
        with self.assertRaises(RecordSchemaError):
            select_retention_keep_mask(torch.tensor([[0.1]], dtype=torch.float32), torch.tensor([1, 2]), config)
        decision = select_retention_keep_mask(torch.tensor([[0.1]], dtype=torch.float32), torch.tensor([1]), config)
        with self.assertRaises(RecordSchemaError):
            select_refresh_mask_after_retention(torch.tensor([[0.1]], dtype=torch.float32), decision)


if __name__ == "__main__":
    unittest.main()
