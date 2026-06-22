from __future__ import annotations

import unittest
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from future_utility.oracle_capture import OracleCapture


class StageALLaDACapturePayloadTests(unittest.TestCase):
    def test_builds_attention_payload_from_capture_snapshots(self) -> None:
        # Given: two captured LLaDA layers with decision and horizon attention snapshots.
        from future_utility.stagea_llada_capture import (
            StageALLaDAAttentionPayloadRequest,
            build_stagea_llada_attention_payload,
        )

        capture = _toy_capture()
        request = StageALLaDAAttentionPayloadRequest(
            layer_indices=(0, 2),
            decision_query_positions=torch.tensor([0, 1], dtype=torch.long),
            horizon_query_positions=torch.tensor([0, 1], dtype=torch.long),
        )

        # When: the capture is adapted for the Stage-A attention teacher payload.
        payload = build_stagea_llada_attention_payload(capture, request)

        # Then: heads are averaged away and the Stage-A rank-3 contract is satisfied.
        self.assertEqual(payload["decision_attention_weights"].shape, (2, 2, 4))
        self.assertEqual(payload["horizon_attention_weights"].shape, (2, 2, 4))
        self.assertEqual(payload["decision_attention_query_positions"].dtype, torch.long)
        self.assertEqual(payload["horizon_attention_query_positions"].dtype, torch.long)
        self.assertEqual(payload["value_norms"].shape, (2, 4))
        self.assertTrue(torch.allclose(payload["decision_attention_weights"], _expected_decision_weights()))
        self.assertTrue(torch.allclose(payload["horizon_attention_weights"], _expected_horizon_weights()))
        self.assertTrue(torch.allclose(payload["value_norms"], _expected_value_norms()))

    def test_rejects_missing_horizon_query_rows(self) -> None:
        # Given: a capture whose horizon snapshot has only two query rows.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_llada_capture import (
            StageALLaDAAttentionPayloadRequest,
            build_stagea_llada_attention_payload,
        )

        request = StageALLaDAAttentionPayloadRequest(
            layer_indices=(0, 2),
            decision_query_positions=torch.tensor([0, 1], dtype=torch.long),
            horizon_query_positions=torch.tensor([0, 1, 2], dtype=torch.long),
        )

        # When / Then: incomplete horizon query coverage is rejected before a payload is created.
        with self.assertRaises(RecordSchemaError):
            build_stagea_llada_attention_payload(_toy_capture(), request)

    def test_selects_attention_rows_by_absolute_query_positions(self) -> None:
        # Given: a full-sequence attention snapshot whose row values encode absolute query positions.
        from future_utility.stagea_llada_capture import (
            StageALLaDAAttentionPayloadRequest,
            build_stagea_llada_attention_payload,
        )

        capture = _absolute_row_capture(seq_len=5)
        request = StageALLaDAAttentionPayloadRequest(
            layer_indices=(0,),
            decision_query_positions=torch.tensor([2, 4], dtype=torch.long),
            horizon_query_positions=torch.tensor([1, 3], dtype=torch.long),
        )

        # When: non-contiguous absolute query positions are adapted into Stage-A rows.
        payload = build_stagea_llada_attention_payload(capture, request)

        # Then: selected rows match the advertised absolute query positions, not the first N rows.
        self.assertTrue(torch.equal(payload["decision_attention_weights"][0, :, 0], torch.tensor([2.0, 4.0])))
        self.assertTrue(torch.equal(payload["horizon_attention_weights"][0, :, 0], torch.tensor([1.0, 3.0])))

    def test_does_not_mutate_capture_snapshots(self) -> None:
        # Given: immutable expectations for the existing OracleCapture snapshot tensors.
        from future_utility.stagea_llada_capture import (
            StageALLaDAAttentionPayloadRequest,
            build_stagea_llada_attention_payload,
        )

        capture = _toy_capture()
        original_attention = capture.attention[0][0].attention_weights.clone()
        original_values = capture.post_cache_kv[0][0].value_states.clone()
        request = StageALLaDAAttentionPayloadRequest(
            layer_indices=(0, 2),
            decision_query_positions=torch.tensor([0, 1], dtype=torch.long),
            horizon_query_positions=torch.tensor([0, 1], dtype=torch.long),
        )

        # When: the adapter builds a payload and the returned tensors are modified by a caller.
        payload = build_stagea_llada_attention_payload(capture, request)
        payload["decision_attention_weights"].zero_()
        payload["value_norms"].zero_()

        # Then: the captured snapshots remain unchanged.
        self.assertTrue(torch.equal(capture.attention[0][0].attention_weights, original_attention))
        self.assertTrue(torch.equal(capture.post_cache_kv[0][0].value_states, original_values))

    def test_rejects_wrong_attention_tensor_rank(self) -> None:
        # Given: a malformed capture object containing a rank-3 attention snapshot.
        from future_utility.oracle_capture import AttentionSnapshot
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_llada_capture import (
            StageALLaDAAttentionPayloadRequest,
            build_stagea_llada_attention_payload,
        )

        capture = _toy_capture()
        capture.attention[0][0] = AttentionSnapshot(
            layer_idx=0,
            attention_weights=torch.ones((2, 2, 4), dtype=torch.float32),
        )
        request = StageALLaDAAttentionPayloadRequest(
            layer_indices=(0, 2),
            decision_query_positions=torch.tensor([0, 1], dtype=torch.long),
            horizon_query_positions=torch.tensor([0, 1], dtype=torch.long),
        )

        # When / Then: malformed snapshot rank is rejected by the adapter boundary.
        with self.assertRaises(RecordSchemaError):
            build_stagea_llada_attention_payload(capture, request)


def _toy_capture() -> OracleCapture:
    from future_utility.oracle_capture import OracleCapture, OracleCaptureConfig

    capture = OracleCapture(OracleCaptureConfig(capture_attention=True))
    for layer_idx in (0, 2):
        capture.record_attention(layer_idx=layer_idx, attention_weights=_decision_attention(layer_idx))
        capture.record_attention(layer_idx=layer_idx, attention_weights=_horizon_attention(layer_idx))
        values = _value_states(layer_idx)
        capture.record_post_cache_kv(
            layer_idx=layer_idx,
            key_states=values + 100.0,
            value_states=values,
            cache_positions=torch.tensor([0, 1, 2, 3], dtype=torch.long),
        )
    return capture


def _absolute_row_capture(*, seq_len: int) -> OracleCapture:
    from future_utility.oracle_capture import OracleCapture, OracleCaptureConfig

    capture = OracleCapture(OracleCaptureConfig(capture_attention=True))
    values = torch.ones((1, 1, seq_len, 1), dtype=torch.float32)
    capture.record_attention(layer_idx=0, attention_weights=_row_index_attention(seq_len))
    capture.record_attention(layer_idx=0, attention_weights=_row_index_attention(seq_len))
    capture.record_post_cache_kv(
        layer_idx=0,
        key_states=values,
        value_states=values,
        cache_positions=torch.arange(seq_len, dtype=torch.long),
    )
    return capture


def _row_index_attention(seq_len: int) -> torch.Tensor:
    rows = torch.arange(seq_len, dtype=torch.float32).reshape(1, 1, seq_len, 1)
    return rows.expand(1, 2, seq_len, seq_len).clone()


def _decision_attention(layer_idx: int) -> torch.Tensor:
    offset = float(layer_idx)
    return torch.tensor(
        [
            [
                [[0.0, 0.2, 0.6, 0.2], [0.1, 0.1, 0.7, 0.1]],
                [[0.0, 0.4, 0.4, 0.2], [0.2, 0.2, 0.2, 0.4]],
            ]
        ],
        dtype=torch.float32,
    ) + offset


def _horizon_attention(layer_idx: int) -> torch.Tensor:
    offset = float(layer_idx * 2)
    return torch.tensor(
        [
            [
                [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]],
                [[5.0, 6.0, 7.0, 8.0], [6.0, 7.0, 8.0, 9.0]],
            ]
        ],
        dtype=torch.float32,
    ) + offset


def _value_states(layer_idx: int) -> torch.Tensor:
    return torch.arange(1, 1 + (1 * 2 * 4 * 3), dtype=torch.float32).reshape(1, 2, 4, 3) + float(layer_idx)


def _expected_decision_weights() -> torch.Tensor:
    layer_zero = torch.tensor(
        [[0.0, 0.3, 0.5, 0.2], [0.15, 0.15, 0.45, 0.25]],
        dtype=torch.float32,
    )
    return torch.stack((layer_zero, layer_zero + 2.0))


def _expected_horizon_weights() -> torch.Tensor:
    layer_zero = torch.tensor(
        [[3.0, 4.0, 5.0, 6.0], [4.0, 5.0, 6.0, 7.0]],
        dtype=torch.float32,
    )
    return torch.stack((layer_zero, layer_zero + 4.0))


def _expected_value_norms() -> torch.Tensor:
    return torch.stack((_value_norm_row(0), _value_norm_row(2)))


def _value_norm_row(layer_idx: int) -> torch.Tensor:
    values = _value_states(layer_idx)[0].transpose(0, 1).reshape(4, -1)
    return torch.linalg.vector_norm(values, dim=1)


if __name__ == "__main__":
    unittest.main()
