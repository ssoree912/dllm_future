from __future__ import annotations

import unittest

import torch


class BudgetAblationTests(unittest.TestCase):
    def test_teacher_keep_indices_by_count_uses_mean_layer_policy(self) -> None:
        # Given: two layers disagree, but the mean score favors candidate 2.
        from future_utility.evaluate_budget_ablation import teacher_keep_indices_by_count
        from future_utility.evaluate_ablation import LayerPolicy

        teacher_norm = torch.tensor(
            [
                [0.0, 0.9, 0.1],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        # When: one d2Cache slot is available under the default mean policy.
        keep = teacher_keep_indices_by_count(
            teacher_norm,
            keep_count=1,
            layer_policy=LayerPolicy.MEAN,
        )

        # Then: the candidate with the highest mean future utility is selected.
        self.assertEqual(keep.tolist(), [2])

    def test_budget_summary_json_records_keep_count(self) -> None:
        # Given: a budgeted ablation summary.
        from future_utility.evaluate_budget_ablation import BudgetAblationSummary

        summary = BudgetAblationSummary(
            method="loo",
            keep_count=32,
            samples=3,
            avg_kept_candidates=32.0,
            avg_effective_retention=0.5,
            kl_full_to_ablated=0.1,
            target_logprob_drop=0.2,
            argmax_flip_rate=0.3,
            confirmed_argmax_match_rate=0.7,
        )

        # When: the summary is serialized for CLI output.
        payload = summary.to_jsonable()

        # Then: the fixed d2Cache budget is explicit in the output.
        self.assertEqual(payload["keep_count"], 32)
        self.assertEqual(payload["method"], "loo")


if __name__ == "__main__":
    unittest.main()
