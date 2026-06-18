from __future__ import annotations

import unittest


class GenerationMetricsTests(unittest.TestCase):
    def test_flexible_match_uses_last_numeric_answer(self) -> None:
        # Given: a generation with intermediate arithmetic and a final answer.
        from future_utility.generation_metrics import score_prediction

        prediction = "We compute 10 + 5 = 15. Therefore the answer is 25."

        # When: the prediction is scored against the GSM8K gold answer.
        score = score_prediction(prediction=prediction, target="#### 25")

        # Then: flexible extraction matches the final numeric answer.
        self.assertTrue(score.flexible_exact_match)
        self.assertFalse(score.strict_exact_match)

    def test_strict_match_requires_hash_answer(self) -> None:
        # Given: a generation in GSM8K strict answer format.
        from future_utility.generation_metrics import score_prediction

        prediction = "Reasoning.\n#### 1,600"

        # When: punctuation-normalized strict scoring is applied.
        score = score_prediction(prediction=prediction, target="#### 1600")

        # Then: both strict and flexible exact match pass.
        self.assertTrue(score.strict_exact_match)
        self.assertTrue(score.flexible_exact_match)


if __name__ == "__main__":
    unittest.main()
