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

    def test_math_metric_matches_boxed_fraction(self) -> None:
        # Given: a MATH-style generation with a boxed final fraction.
        from future_utility.generation_metrics import score_prediction

        prediction = "Solving gives the ratio $-2/3$, so the final answer is $\\boxed{-\\frac{2}{3}}$."

        # When: the prediction is scored with the MATH answer metric.
        score = score_prediction(prediction=prediction, target="-\\frac{2}{3}", metric="math")

        # Then: boxed answer extraction and symbolic verification both match.
        self.assertTrue(score.strict_exact_match)
        self.assertTrue(score.flexible_exact_match)
        self.assertTrue(score.math_verify)

    def test_math_metric_extracts_last_boxed_answer(self) -> None:
        # Given: a generation with an intermediate boxed value and a later final answer.
        from future_utility.generation_metrics import score_prediction

        prediction = "First try: $\\boxed{3}$. Correcting the algebra gives $\\boxed{5}$."

        # When: the prediction is scored with the MATH answer metric.
        score = score_prediction(prediction=prediction, target="5", metric="math")

        # Then: exact extraction uses the last boxed expression.
        self.assertTrue(score.strict_exact_match)
        self.assertTrue(score.flexible_exact_match)

    def test_math_metric_preserves_left_right_delimiters(self) -> None:
        # Given: a MATH answer using LaTeX left/right delimiters.
        from future_utility.generation_metrics import score_prediction

        prediction = "Therefore, the polar coordinates are $\\boxed{(3, \\frac{\\pi}{2})}$."

        # When: the target includes equivalent left/right wrappers.
        score = score_prediction(prediction=prediction, target="\\left( 3, \\frac{\\pi}{2} \\right)", metric="math")

        # Then: normalization does not corrupt "\\left" while removing the wrappers.
        self.assertEqual(score.target, "(3,\\frac{\\pi}{2})")
        self.assertTrue(score.strict_exact_match)
        self.assertTrue(score.flexible_exact_match)


if __name__ == "__main__":
    unittest.main()
