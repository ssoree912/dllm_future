from __future__ import annotations

from dataclasses import replace
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from tests.future_utility.test_stageb_refresh_records import _stageb_artifact


class StageBGradientTeacherTests(unittest.TestCase):
    def test_signed_dot_cache_delta_matches_first_order_loss_direction(self) -> None:
        # Given: deterministic cache/fresh tensors, matching cache gradients, and a finite teacher.
        from future_utility.stageb_gradient_teacher import (
            StageBCacheTensorBundle,
            StageBGradientTeacherCapture,
            build_gradient_cache_delta_label,
        )

        artifact = _stageb_artifact()
        cached = _bundle(fill=0.0)
        fresh = _bundle(fill=0.0)
        gradients = _bundle(fill=0.0)
        fresh.key_states[0, 2] = torch.tensor([2.0, -1.0, 0.5])
        gradients.key_states[0, 2] = torch.tensor([0.5, 1.0, -2.0])
        fresh.hidden_states[1, 6] = torch.tensor([-3.0, 1.0, 0.0])
        gradients.hidden_states[1, 6] = torch.tensor([1.0, -2.0, 0.5])
        finite_teacher = torch.tensor([[0.75, 0.0], [0.0, 4.75]], dtype=torch.float32)
        model = torch.nn.Linear(3, 2)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)

        # When: the Stage-B gradient teacher labels candidates with -<grad, fresh-cache>.
        result = build_gradient_cache_delta_label(
            artifact,
            StageBGradientTeacherCapture(
                cached_cache=cached,
                fresh_cache=fresh,
                cache_gradients=gradients,
                gradient_source="toy_linear_loss",
                finite_teacher_utility=finite_teacher,
            ),
            model=model,
        )

        # Then: signed G, diagnostics, finite residuals, and parameter grad metadata are exact.
        expected = torch.tensor([[1.0, -0.0], [-0.0, 5.0]], dtype=torch.float32)
        torch.testing.assert_close(result.artifact.utility_raw, expected)
        torch.testing.assert_close(result.signed_dot_product, expected)
        torch.testing.assert_close(result.cache_delta.key_states, fresh.key_states - cached.key_states)
        torch.testing.assert_close(result.first_order_residual, finite_teacher - expected)
        self.assertEqual(result.artifact.refresh_value_source, "signed_gradient_cache_delta")
        self.assertEqual(result.artifact.raw_metadata["cache_delta"], "fresh-cache")
        self.assertEqual(result.artifact.raw_metadata["gradient_source"], "toy_linear_loss")
        self.assertEqual(result.artifact.cost_metadata["primary_signal"], "signed_gradient_cache_delta")
        self.assertEqual(result.artifact.cost_metadata["norm_product_primary"], False)
        self.assertEqual(result.artifact.cost_metadata["parameter_grads_accumulated"], False)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertGreater(float(result.raw_gradient_norm[0, 0]), 0.0)
        self.assertGreater(float(result.cache_delta_norm[1, 1]), 0.0)
        self.assertLess(float(result.cosine_alignment[0, 0]), 0.0)

    def test_rejects_norm_product_as_primary_teacher(self) -> None:
        # Given: an artifact that tries to pass magnitude-only norm product as the primary label.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_gradient_teacher import validate_signed_gradient_label

        artifact = replace(
            _stageb_artifact(),
            refresh_value_source="gradient_norm_product",
            raw_metadata={"gradient_source": "toy", "cache_delta": "fresh-cache"},
            cost_metadata={
                "primary_signal": "gradient_norm_product",
                "norm_product_primary": True,
                "parameter_grads_accumulated": False,
            },
        )

        # When / Then: primary norm-product labels are rejected instead of accepted as G.
        with self.assertRaises(RecordSchemaError) as caught:
            validate_signed_gradient_label(artifact)
        self.assertIn("norm_product_primary", str(caught.exception))

    def test_missing_fresh_or_cache_tensors_fail_fast(self) -> None:
        # Given: a gradient capture with the fresh cache tensor missing.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_gradient_teacher import (
            StageBGradientTeacherCapture,
            build_gradient_cache_delta_label,
        )

        # When / Then: malformed replay input fails before a misleading label is produced.
        with self.assertRaises(RecordSchemaError) as caught:
            build_gradient_cache_delta_label(
                _stageb_artifact(),
                StageBGradientTeacherCapture(
                    cached_cache=_bundle(fill=0.0),
                    fresh_cache=None,
                    cache_gradients=_bundle(fill=1.0),
                    gradient_source="toy",
                ),
            )
        self.assertIn("fresh_cache", str(caught.exception))

    def test_cli_label_gradient_writes_signed_gradient_labels(self) -> None:
        # Given: a Stage-B trace artifact on disk.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            trace_dir = Path(tmp_dir) / "trace"
            out_dir = Path(tmp_dir) / "labels"
            trace_dir.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), trace_dir / "record.pt")

            # When: the public label-gradient command writes labels.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "label-gradient",
                    "--trace",
                    str(trace_dir),
                    "--out",
                    str(out_dir),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: CLI JSON reports Stage-B gradient labels and the file exists.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["stage"], "B")
            self.assertEqual(payload["label_count"], 1)
            self.assertLessEqual(payload["signed_min"], payload["signed_max"])
            self.assertEqual(payload["norm_product_primary"], False)
            self.assertEqual(payload["parameter_grads_accumulated"], False)
            self.assertEqual(len(tuple(out_dir.glob("*.pt"))), 1)


def _bundle(*, fill: float) -> "StageBCacheTensorBundle":
    from future_utility.stageb_gradient_teacher import StageBCacheTensorBundle

    shape = (2, 7, 3)
    return StageBCacheTensorBundle(
        key_states=torch.full(shape, fill, dtype=torch.float32),
        value_states=torch.full(shape, fill, dtype=torch.float32),
        attention_outputs=torch.full(shape, fill, dtype=torch.float32),
        ffn_outputs=torch.full(shape, fill, dtype=torch.float32),
        hidden_states=torch.full(shape, fill, dtype=torch.float32),
    )


if __name__ == "__main__":
    unittest.main()
