from __future__ import annotations

from dataclasses import replace
import unittest

import torch


class StageAGradientTeacherTests(unittest.TestCase):
    def test_gate_or_gradxkv_labels_are_finite_nonuniform_and_clear_parameter_grads(self) -> None:
        # Given: a deterministic toy replay with post-cache K/V and visibility tensors.
        from future_utility.stagea_gradient import (
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=13)

        # When: the Stage-A gradient teacher is built from confirmed-token log-probability.
        label = build_gradient_teacher_label(replay.record, replay.capture, model=replay.model)

        # Then: the visibility-backed primary signal is a finite non-uniform gate-gradient label.
        self.assertEqual(label.teacher_name, "gate_grad")
        self.assertEqual(tuple(label.utility_raw.shape), (2, 3))
        self.assertTrue(torch.isfinite(label.utility_raw).all())
        self.assertGreater(float(label.utility_raw.max()), float(label.utility_raw.min()))
        self.assertTrue(torch.allclose(label.utility_normalized.sum(dim=1), torch.ones(2)))
        self.assertEqual(label.cost_metadata["primary_signal"], label.teacher_name)
        self.assertEqual(label.cost_metadata["objective"], "dense_confirmed_token_logprob_sum")
        self.assertEqual(label.cost_metadata["parameter_grads_accumulated"], False)
        self.assertTrue(all(parameter.grad is None for parameter in replay.model.parameters()))

    def test_missing_post_cache_kv_raises_and_leaves_parameter_grads_none(self) -> None:
        # Given: a deterministic toy replay with the required post-cache K tensor removed.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_gradient import (
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=17)
        malformed = replace(replay.capture, post_cache_keys=None)

        # When / Then: the typed schema boundary rejects the capture before backward.
        with self.assertRaises(RecordSchemaError) as caught:
            build_gradient_teacher_label(replay.record, malformed, model=replay.model)
        self.assertIn("post_cache_kv", str(caught.exception))
        self.assertTrue(all(parameter.grad is None for parameter in replay.model.parameters()))

    def test_raw_grad_norm_is_auxiliary_not_primary_teacher_name(self) -> None:
        # Given: a deterministic toy replay whose raw gradient norm diagnostic is available.
        from future_utility.stagea_gradient import (
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=23)

        # When: the Stage-A gradient teacher is built.
        label = build_gradient_teacher_label(replay.record, replay.capture, model=replay.model)

        # Then: raw grad norm is metadata only, not the Stage-A primary teacher.
        self.assertNotEqual(label.teacher_name, "raw_grad_norm")
        self.assertEqual(label.teacher_name, "gate_grad")
        self.assertIn("raw_grad_norm_aux_mean", label.cost_metadata)
        self.assertIn("raw_grad_norm_aux_max", label.cost_metadata)
        self.assertGreaterEqual(float(label.cost_metadata["raw_grad_norm_aux_max"]), 0.0)

    def test_gradxkv_fallback_records_distinct_primary_signal(self) -> None:
        # Given: post-cache K/V plus explicit K/V gradients, but no visibility gate tensor.
        from future_utility.stagea_gradient import (
            StageAGradientCapture,
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=29)
        key_grads = torch.full_like(replay.capture.post_cache_keys, 0.25)
        value_grads = torch.linspace(0.1, 0.9, steps=replay.capture.post_cache_values.numel()).reshape_as(
            replay.capture.post_cache_values,
        )
        fallback = StageAGradientCapture(
            post_cache_keys=replay.capture.post_cache_keys,
            post_cache_values=replay.capture.post_cache_values,
            visibility_logits=None,
            active_query_positions=replay.capture.active_query_positions,
            key_grads=key_grads,
            value_grads=value_grads,
        )

        # When: visibility-gate capture is unavailable but gradxKV replay inputs are present.
        label = build_gradient_teacher_label(replay.record, fallback, model=replay.model)

        # Then: fallback is explicit and raw grad norm remains auxiliary.
        self.assertEqual(label.teacher_name, "gradxkv")
        self.assertEqual(label.cost_metadata["primary_signal"], "gradxkv")
        self.assertEqual(label.cost_metadata["capture_mode"], "post_cache_gradxkv")
        self.assertEqual(label.cost_metadata["raw_grad_primary"], False)

    def test_gradxkv_fallback_empty_active_query_positions_raise_schema_error(self) -> None:
        # Given: fallback gradxKV capture with no active query positions for the action.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_gradient import (
            StageAGradientCapture,
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=47)
        fallback = StageAGradientCapture(
            post_cache_keys=replay.capture.post_cache_keys,
            post_cache_values=replay.capture.post_cache_values,
            visibility_logits=None,
            active_query_positions=(),
            key_grads=torch.ones_like(replay.capture.post_cache_keys),
            value_grads=torch.ones_like(replay.capture.post_cache_values),
        )

        # When / Then: fallback label construction rejects the malformed action.
        with self.assertRaises(RecordSchemaError) as caught:
            build_gradient_teacher_label(replay.record, fallback, model=replay.model)
        self.assertIn("active_query_positions", str(caught.exception))

    def test_nonfinite_gate_inputs_raise_schema_error(self) -> None:
        # Given: visibility-backed captures with nonfinite tensors at each gate replay boundary.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_gradient import (
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=31)
        nonfinite_values = replay.capture.post_cache_values.clone()
        nonfinite_values[0, 0, 0] = float("nan")
        nonfinite_visibility = replay.capture.visibility_logits.clone()
        nonfinite_visibility[0, 0, 3, 2] = float("inf")
        nonfinite_projection = replay.capture.output_projection.clone()
        nonfinite_projection[0, 0] = float("nan")
        malformed_captures = (
            replace(replay.capture, post_cache_values=nonfinite_values),
            replace(replay.capture, visibility_logits=nonfinite_visibility),
            replace(replay.capture, output_projection=nonfinite_projection),
        )

        # When / Then: every nonfinite gate replay input is rejected at the schema boundary.
        for malformed in malformed_captures:
            with self.subTest(field=malformed):
                with self.assertRaises(RecordSchemaError):
                    build_gradient_teacher_label(replay.record, malformed, model=replay.model)

    def test_nonfinite_gradxkv_fallback_gradients_raise_schema_error(self) -> None:
        # Given: fallback gradxKV capture with a nonfinite gradient tensor.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_gradient import (
            StageAGradientCapture,
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=37)
        key_grads = torch.full_like(replay.capture.post_cache_keys, 0.25)
        key_grads[0, 0, 0] = float("nan")
        fallback = StageAGradientCapture(
            post_cache_keys=replay.capture.post_cache_keys,
            post_cache_values=replay.capture.post_cache_values,
            visibility_logits=None,
            active_query_positions=replay.capture.active_query_positions,
            key_grads=key_grads,
            value_grads=torch.ones_like(replay.capture.post_cache_values),
        )

        # When / Then: nonfinite fallback gradients are rejected predictably.
        with self.assertRaises(RecordSchemaError):
            build_gradient_teacher_label(replay.record, fallback, model=replay.model)

    def test_finite_extreme_gradxkv_fallback_rejects_nonfinite_metadata(self) -> None:
        # Given: finite fallback tensors whose raw values can overflow naive metadata means.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_gradient import (
            StageAGradientCapture,
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=202)
        max_float = torch.finfo(replay.capture.post_cache_keys.dtype).max
        fallback = StageAGradientCapture(
            post_cache_keys=torch.full_like(replay.capture.post_cache_keys, max_float),
            post_cache_values=torch.zeros_like(replay.capture.post_cache_values),
            visibility_logits=None,
            active_query_positions=replay.capture.active_query_positions,
            key_grads=torch.full_like(replay.capture.post_cache_keys, 0.25),
            value_grads=torch.zeros_like(replay.capture.post_cache_values),
        )

        # When / Then: no label is constructed with Inf/NaN JSON metadata.
        with self.assertRaises(RecordSchemaError) as caught:
            build_gradient_teacher_label(replay.record, fallback, model=replay.model)
        self.assertIn("metadata", str(caught.exception))

    def test_empty_active_query_positions_raise_schema_error(self) -> None:
        # Given: visibility-backed capture with no active query positions for the action.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_gradient import (
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=41)
        malformed = replace(replay.capture, active_query_positions=())

        # When / Then: the malformed action is rejected before objective construction.
        with self.assertRaises(RecordSchemaError) as caught:
            build_gradient_teacher_label(replay.record, malformed, model=replay.model)
        self.assertIn("active_query_positions", str(caught.exception))

    def test_wrong_post_cache_kv_shape_raises_schema_error(self) -> None:
        # Given: post-cache K/V tensors whose sequence dimensions do not match.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_gradient import (
            build_gradient_teacher_label,
            build_toy_gradient_replay,
        )

        replay = build_toy_gradient_replay(seed=43)
        malformed = replace(replay.capture, post_cache_values=replay.capture.post_cache_values[:, :-1, :])

        # When / Then: malformed K/V shape is rejected before gradient extraction.
        with self.assertRaises(RecordSchemaError) as caught:
            build_gradient_teacher_label(replay.record, malformed, model=replay.model)
        self.assertIn("post_cache_kv", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
