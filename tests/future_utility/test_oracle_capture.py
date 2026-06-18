from __future__ import annotations

import unittest

import torch


class FutureUtilityOracleCaptureTests(unittest.TestCase):
    def test_capture_records_post_cache_kv_with_positions(self) -> None:
        # Given: post-RoPE/post-cache key and value tensors for one layer.
        from future_utility.oracle_capture import OracleCapture, OracleCaptureConfig

        capture = OracleCapture(OracleCaptureConfig(retain_grad=False))
        key_states = torch.arange(1 * 2 * 4 * 3, dtype=torch.float32).reshape(1, 2, 4, 3)
        value_states = key_states + 100.0
        cache_positions = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        # When: the hook records post-cache K/V states.
        capture.record_post_cache_kv(
            layer_idx=3,
            key_states=key_states,
            value_states=value_states,
            cache_positions=cache_positions,
        )

        # Then: the snapshot is layer-addressable and preserves cache positions.
        snapshot = capture.latest_post_cache_kv(layer_idx=3)
        self.assertTrue(torch.equal(snapshot.key_states, key_states))
        self.assertTrue(torch.equal(snapshot.value_states, value_states))
        self.assertTrue(torch.equal(snapshot.cache_positions, cache_positions))

    def test_method_patch_restores_original_after_exception(self) -> None:
        # Given: an object method patched for oracle capture.
        from future_utility.oracle_capture import method_patch

        class Target:
            def forward(self) -> str:
                return "original"

        target = Target()

        # When: the patched context exits through an exception.
        with self.assertRaises(RuntimeError):
            with method_patch(target, "forward", lambda: "patched"):
                self.assertEqual(target.forward(), "patched")
                raise RuntimeError("boom")

        # Then: the original method is restored.
        self.assertEqual(target.forward(), "original")

    def test_retain_grad_keeps_live_tensors_for_gradient_teacher(self) -> None:
        # Given: differentiable post-cache K/V tensors.
        from future_utility.oracle_capture import OracleCapture, OracleCaptureConfig

        capture = OracleCapture(OracleCaptureConfig(retain_grad=True))
        key_states = torch.ones((1, 1, 2, 2), dtype=torch.float32, requires_grad=True)
        value_states = torch.ones((1, 1, 2, 2), dtype=torch.float32, requires_grad=True)

        # When: the capture records them and a downstream objective is backpropagated.
        capture.record_post_cache_kv(
            layer_idx=0,
            key_states=key_states,
            value_states=value_states,
            cache_positions=torch.tensor([0, 1], dtype=torch.long),
        )
        snapshot = capture.latest_post_cache_kv(layer_idx=0)
        (snapshot.key_states.sum() + snapshot.value_states.sum()).backward()

        # Then: gradients are available on the captured live tensors.
        self.assertIsNotNone(snapshot.key_states.grad)
        self.assertIsNotNone(snapshot.value_states.grad)

    def test_capture_context_records_llada_hook_tensors(self) -> None:
        # Given: an active oracle capture context for LLaDA attention internals.
        from future_utility.oracle_capture import (
            OracleCapture,
            OracleCaptureConfig,
            oracle_capture_context,
            record_llada_attention_weights,
            record_llada_post_cache_kv,
        )

        capture = OracleCapture(OracleCaptureConfig(capture_attention=True))
        key_states = torch.ones((1, 2, 3, 4), dtype=torch.float32)
        value_states = key_states + 1.0
        attention = torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3)

        # When: LLaDA hook helpers are called inside the capture context.
        with oracle_capture_context(capture):
            record_llada_post_cache_kv(
                layer_idx=2,
                key_states=key_states,
                value_states=value_states,
                cache_positions=None,
            )
            record_llada_attention_weights(layer_idx=2, attention_weights=attention)

        # Then: both post-cache K/V and attention weights are stored by layer.
        kv_snapshot = capture.latest_post_cache_kv(layer_idx=2)
        attention_snapshot = capture.latest_attention(layer_idx=2)
        self.assertTrue(torch.equal(kv_snapshot.key_states, key_states))
        self.assertTrue(torch.equal(kv_snapshot.cache_positions, torch.tensor([0, 1, 2])))
        self.assertTrue(torch.equal(attention_snapshot.attention_weights, attention))

    def test_attention_capture_rejects_missing_eager_weights(self) -> None:
        # Given: attention capture is enabled for a LLaDA oracle run.
        from future_utility.oracle_capture import (
            OracleCapture,
            OracleCaptureConfig,
            oracle_capture_context,
            record_llada_attention_weights,
        )
        from future_utility.records import RecordSchemaError

        capture = OracleCapture(OracleCaptureConfig(capture_attention=True))

        # When / Then: missing eager attention weights are rejected.
        with self.assertRaises(RecordSchemaError):
            with oracle_capture_context(capture):
                record_llada_attention_weights(layer_idx=0, attention_weights=None)

    def test_llada_hook_helpers_are_noops_without_capture_context(self) -> None:
        # Given: hook tensors arrive during normal generation without oracle capture.
        from future_utility.oracle_capture import record_llada_attention_weights, record_llada_post_cache_kv

        key_states = torch.ones((1, 1, 2, 2), dtype=torch.float32)
        value_states = torch.ones((1, 1, 2, 2), dtype=torch.float32)
        attention = torch.ones((1, 1, 2, 2), dtype=torch.float32)

        # When / Then: helper calls are no-ops and do not disrupt normal inference.
        record_llada_post_cache_kv(
            layer_idx=0,
            key_states=key_states,
            value_states=value_states,
            cache_positions=None,
        )
        record_llada_attention_weights(layer_idx=0, attention_weights=attention)

    def test_llada_model_source_contains_oracle_hook_calls(self) -> None:
        # Given: the local LLaDA model implementation.
        from pathlib import Path

        source_path = Path(__file__).resolve().parents[2] / "src/models/llada/modeling_llada.py"

        # When: the source is inspected without importing the model stack.
        source = source_path.read_text()

        # Then: the exact oracle capture hook helpers are wired into attention.
        self.assertIn("record_llada_post_cache_kv(", source)
        self.assertIn("record_llada_attention_weights(", source)
        self.assertIn("cache_positions=cache_positions", source)


if __name__ == "__main__":
    unittest.main()
