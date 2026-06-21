from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from tests.future_utility.test_stagea_records import FixturePayloadValue, _v2_payload


class StageARecordMalformedPayloadTests(unittest.TestCase):
    def test_rejects_malformed_payload_dtypes_and_negative_indices(self) -> None:
        # Given: v2-shaped payloads with malformed scalar and tensor fields.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import load_stagea_label_artifact

        malformed_cases: tuple[tuple[str, str, str, FixturePayloadValue], ...] = (
            (
                "input_ids",
                "input_ids",
                "input_ids",
                torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32),
            ),
            (
                "protected_prompt_positions",
                "protected_prompt_positions",
                "protected_prompt_positions",
                torch.tensor([0.0, 1.0], dtype=torch.float32),
            ),
            ("utility_raw", "utility_raw", "utility_raw", torch.ones((2, 2), dtype=torch.long)),
            (
                "utility_normalized_int64",
                "utility_normalized",
                "utility_normalized",
                torch.ones((2, 2), dtype=torch.long),
            ),
            (
                "utility_normalized_bool",
                "utility_normalized",
                "utility_normalized",
                torch.ones((2, 2), dtype=torch.bool),
            ),
            (
                "decision_protocol",
                "decision_delay",
                "decision_protocol",
                (True, "once_per_block", "until_block_end", "next_block_refresh_only"),
            ),
            ("prompt_len", "prompt_len", "prompt_len", -1),
            ("layer_indices", "layer_indices", "layer_indices", (-1, 1)),
        )

        # When / Then: every malformed payload is rejected by the Stage-A load path.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for case_name, expected_error, field_name, value in malformed_cases:
                with self.subTest(case_name=case_name):
                    payload = _v2_payload()
                    payload[field_name] = value
                    path = root / f"{case_name}.pt"
                    torch.save(payload, path)
                    with self.assertRaises(RecordSchemaError) as caught:
                        load_stagea_label_artifact(path)
                    self.assertIn(expected_error, str(caught.exception))

    def test_rejects_extra_malformed_payload_boundaries(self) -> None:
        # Given: v2-shaped payloads with malformed Stage-A boundary contracts.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_records import load_stagea_label_artifact

        malformed_cases: tuple[tuple[str, str, dict[str, FixturePayloadValue]], ...] = (
            ("negative_block_index", "block_index", {"block_index": -1}),
            ("negative_decision_step", "decision_step", {"decision_step": -1}),
            ("prompt_len_past_input", "prompt_len", {"prompt_len": 7}),
            (
                "incomplete_prompt_protection",
                "protected_prompt_positions",
                {
                    "candidate_positions": ((1, "decoded_prefix"), (5, "masked_suffix")),
                    "protected_prompt_positions": torch.tensor([0], dtype=torch.long),
                },
            ),
            ("non_json_metadata", "metadata", {"cost_metadata": {"bad": (1, 2)}}),
            ("duplicate_layer_indices", "layer_indices", {"layer_indices": (0, 0)}),
            (
                "unsupported_prefix_scope",
                "candidate_scope",
                {
                    "candidate_scope": "prefix_only",
                    "candidate_positions": ((2, "decoded_prefix"), (5, "decoded_prefix")),
                },
            ),
        )

        # When / Then: every malformed boundary case is rejected by the Stage-A load path.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for case_name, expected_error, updates in malformed_cases:
                with self.subTest(case_name=case_name):
                    payload = _v2_payload()
                    payload.update(updates)
                    path = root / f"{case_name}.pt"
                    torch.save(payload, path)
                    with self.assertRaises(RecordSchemaError) as caught:
                        load_stagea_label_artifact(path)
                    self.assertIn(expected_error, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
