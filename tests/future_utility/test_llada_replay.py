from __future__ import annotations

import unittest

import torch


class LLaDAGradReplayTests(unittest.TestCase):
    def test_grad_replay_returns_post_cache_kv_gradients(self) -> None:
        # Given: a toy replay that records differentiable post-cache K/V tensors.
        from future_utility.llada_replay import run_grad_enabled_replay
        from future_utility.oracle_capture import OracleCapture, record_llada_post_cache_kv

        def replay(capture: OracleCapture) -> torch.Tensor:
            key_states = torch.ones((1, 1, 2, 2), dtype=torch.float32, requires_grad=True)
            value_states = torch.full((1, 1, 2, 2), 2.0, dtype=torch.float32, requires_grad=True)
            record_llada_post_cache_kv(
                layer_idx=0,
                key_states=key_states,
                value_states=value_states,
                cache_positions=torch.tensor([0, 1], dtype=torch.long),
            )
            return (key_states * 3.0 + value_states * 5.0).sum()

        # When: the replay is executed under the grad-enabled boundary.
        result = run_grad_enabled_replay(replay, layer_indices=(0,))

        # Then: captured K/V gradients are finite and layer-addressable.
        self.assertEqual(tuple(result.key_grads[0].shape), (1, 1, 2, 2))
        self.assertTrue(torch.allclose(result.key_grads[0], torch.full((1, 1, 2, 2), 3.0)))
        self.assertTrue(torch.allclose(result.value_grads[0], torch.full((1, 1, 2, 2), 5.0)))

    def test_grad_replay_clears_parameter_grads_after_replay(self) -> None:
        # Given: a module parameter that participates in the replay expression.
        from future_utility.llada_replay import run_grad_enabled_replay
        from future_utility.oracle_capture import OracleCapture, record_llada_post_cache_kv

        parameter = torch.nn.Parameter(torch.tensor([7.0], dtype=torch.float32))

        def replay(capture: OracleCapture) -> torch.Tensor:
            key_states = torch.ones((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
            value_states = torch.ones((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
            record_llada_post_cache_kv(
                layer_idx=0,
                key_states=key_states,
                value_states=value_states,
                cache_positions=torch.tensor([0], dtype=torch.long),
            )
            return (key_states + value_states + parameter).sum()

        # When: the replay runs with the parameter registered for cleanup.
        result = run_grad_enabled_replay(replay, layer_indices=(0,), parameters=(parameter,))

        # Then: K/V gradients exist but no parameter gradient leaks.
        self.assertIn(0, result.key_grads)
        self.assertTrue(torch.allclose(result.key_grads[0], torch.ones((1, 1, 1, 1))))
        self.assertTrue(torch.allclose(result.value_grads[0], torch.ones((1, 1, 1, 1))))
        self.assertIsNone(parameter.grad)
        self.assertEqual(parameter.requires_grad, True)

    def test_grad_replay_rejects_missing_kv_gradients(self) -> None:
        # Given: a replay that produces an objective without capturing K/V tensors.
        from future_utility.llada_replay import run_grad_enabled_replay
        from future_utility.oracle_capture import OracleCapture
        from future_utility.records import RecordSchemaError

        def replay(capture: OracleCapture) -> torch.Tensor:
            return torch.tensor(1.0, dtype=torch.float32, requires_grad=True)

        # When / Then: missing K/V gradients are rejected.
        with self.assertRaises(RecordSchemaError):
            run_grad_enabled_replay(replay, layer_indices=(0,))


if __name__ == "__main__":
    unittest.main()
