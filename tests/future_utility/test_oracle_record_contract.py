from __future__ import annotations

import unittest

import torch


class OracleRecordContractTests(unittest.TestCase):
    def test_record_contract_requires_explicit_oracle_backend_metadata(self) -> None:
        # Given: an otherwise valid oracle record whose backend marker was stripped.
        from dataclasses import replace

        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.records import RecordSchemaError

        record = build_synthetic_oracle_record(
            {"unique_id": "missing-backend", "question": "A B", "answer": "C"},
            index=0,
            config=OracleDecodeConfig(),
        )
        metadata = dict(record.metadata)
        metadata.pop("oracle_backend")

        # When / Then: the schema rejects the ambiguous backend instead of assuming synthetic.
        with self.assertRaises(RecordSchemaError) as caught:
            replace(record, metadata=metadata)
        self.assertIn("oracle_backend", str(caught.exception))

    def test_real_record_contract_requires_index_semantics_metadata(self) -> None:
        # Given: a real-backend record with ambiguous index semantics.
        from future_utility.oracle_records import OracleRecord
        from future_utility.records import RecordSchemaError

        # When / Then: construction rejects the ambiguous real artifact.
        with self.assertRaises(RecordSchemaError) as caught:
            OracleRecord(
                sample_id="real-1",
                dataset_name="gsm8k",
                split="train",
                model_name="llada",
                decoding_config_hash="abc",
                input_ids=torch.tensor([1, 2, 3], dtype=torch.long),
                prompt_len=2,
                confirmed_token_ids=torch.tensor([3], dtype=torch.long),
                decision_step=0,
                block_index=0,
                active_seq_idx=torch.tensor([0], dtype=torch.long),
                active_seq_mask=torch.tensor([True], dtype=torch.bool),
                active_q_mask=torch.tensor([[True, True, True]], dtype=torch.bool),
                candidate_indices=torch.tensor([0, 1], dtype=torch.long),
                decode_indices=torch.tensor([2], dtype=torch.long),
                layer_indices=(0,),
                hidden_states=torch.zeros((1, 2, 4), dtype=torch.float32),
                logits_full=torch.zeros((1, 8), dtype=torch.float32),
                attention=torch.zeros((1, 1, 1, 3), dtype=torch.float32),
                key_states=torch.zeros((1, 1, 3, 4), dtype=torch.float32),
                value_states=torch.zeros((1, 1, 3, 4), dtype=torch.float32),
                token_weights=torch.ones(1, dtype=torch.float32),
                metadata={"oracle_backend": "llada", "full_kv_oracle": True},
            )
        self.assertIn("candidate_index_semantics", str(caught.exception))

    def test_real_record_contract_rejects_decode_alignment_mismatch(self) -> None:
        # Given: a real-backend record whose confirmed token count and decode rows disagree.
        from future_utility.oracle_records import OracleRecord
        from future_utility.records import RecordSchemaError

        metadata = {
            "oracle_backend": "llada",
            "full_kv_oracle": True,
            "candidate_index_semantics": "absolute_input_positions",
            "decode_index_semantics": "absolute_input_positions",
            "attention_impl": "eager",
        }

        # When / Then: construction rejects the mismatched decode event alignment.
        with self.assertRaises(RecordSchemaError) as caught:
            OracleRecord(
                sample_id="real-1",
                dataset_name="gsm8k",
                split="train",
                model_name="llada",
                decoding_config_hash="abc",
                input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                prompt_len=2,
                confirmed_token_ids=torch.tensor([3, 4], dtype=torch.long),
                decision_step=0,
                block_index=0,
                active_seq_idx=torch.tensor([0], dtype=torch.long),
                active_seq_mask=torch.tensor([True], dtype=torch.bool),
                active_q_mask=torch.tensor([[True, True, True, True]], dtype=torch.bool),
                candidate_indices=torch.tensor([0, 1], dtype=torch.long),
                decode_indices=torch.tensor([2], dtype=torch.long),
                layer_indices=(0,),
                hidden_states=torch.zeros((1, 2, 4), dtype=torch.float32),
                logits_full=torch.zeros((1, 1, 8), dtype=torch.float32).squeeze(0),
                attention=torch.zeros((1, 1, 1, 4), dtype=torch.float32),
                key_states=torch.zeros((1, 1, 4, 4), dtype=torch.float32),
                value_states=torch.zeros((1, 1, 4, 4), dtype=torch.float32),
                token_weights=torch.ones(1, dtype=torch.float32),
                metadata=metadata,
            )
        self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_record_contract_rejects_malformed_confirmed_token_ids_before_cast(self) -> None:
        # Given: a valid synthetic record with malformed confirmed token ids injected.
        from dataclasses import replace

        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.records import RecordSchemaError

        record = build_synthetic_oracle_record(
            {"unique_id": "fractional-target", "question": "A B", "answer": "C"},
            index=0,
            config=OracleDecodeConfig(max_decode_tokens=1),
        )
        invalid_ids = {
            "integer-valued-float": torch.tensor([1.0], dtype=torch.float32),
            "fractional": torch.tensor([1.7], dtype=torch.float32),
            "nan": torch.tensor([float("nan")], dtype=torch.float32),
            "inf": torch.tensor([float("inf")], dtype=torch.float32),
            "bool": torch.tensor([True], dtype=torch.bool),
            "complex": torch.tensor([1 + 0j], dtype=torch.complex64),
            "negative": torch.tensor([-1], dtype=torch.long),
            "out-of-vocab": torch.tensor([record.logits_full.size(-1)], dtype=torch.long),
        }

        # When / Then: the schema rejects each malformed id before any later cast can truncate.
        for case_name, confirmed_token_ids in invalid_ids.items():
            with self.subTest(case_name=case_name):
                with self.assertRaises(RecordSchemaError) as caught:
                    replace(record, confirmed_token_ids=confirmed_token_ids)
                self.assertIn("confirmed_token_ids", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
