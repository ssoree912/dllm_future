from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from future_utility.records import TeacherLabelArtifact


def _teacher_artifact() -> TeacherLabelArtifact:
    from future_utility.records import TeacherLabelArtifact
    from future_utility.teachers import TeacherName

    return TeacherLabelArtifact(
        sample_id="gsm8k-train-000001",
        dataset_name="gsm8k",
        split="train",
        model_name="llada-smoke",
        decoding_config_hash="decode-sha",
        input_ids=torch.tensor([11, 12, 13, 14], dtype=torch.long),
        prompt_len=2,
        confirmed_token_ids=torch.tensor([1, 2], dtype=torch.long),
        decision_step=1,
        block_index=0,
        active_seq_idx=torch.tensor([0], dtype=torch.long),
        active_seq_mask=torch.tensor([True], dtype=torch.bool),
        active_q_mask=torch.tensor([[True, True, False, False]], dtype=torch.bool),
        candidate_indices=torch.tensor([0, 1, 2], dtype=torch.long),
        decode_indices=torch.tensor([2, 3], dtype=torch.long),
        layer_indices=(0, 1),
        hidden_states=torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
        logits_full=torch.randn(2, 8),
        token_weights=torch.tensor([1.0, 0.5], dtype=torch.float32),
        teacher_name=TeacherName.ATTENTION,
        teacher_raw=torch.ones((2, 3), dtype=torch.float32),
        teacher_norm=torch.full((2, 3), 1.0 / 3.0, dtype=torch.float32),
        metadata={"group_size": 1, "uses_attention_at_inference": False},
    )


class FutureUtilityRecordTests(unittest.TestCase):
    def test_teacher_artifact_roundtrip_preserves_schema_and_labels(self) -> None:
        # Given: a normalized attention teacher artifact over two layers and three candidates.
        from future_utility.records import TeacherLabelArtifact, load_teacher_artifact, save_teacher_artifact
        from future_utility.teachers import TeacherName

        raw = torch.tensor([[1.0, 2.0, 3.0], [0.0, 4.0, 0.0]], dtype=torch.float32)
        normalized = torch.tensor(
            [[1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        artifact = TeacherLabelArtifact(
            sample_id="gsm8k-train-000001",
            dataset_name="gsm8k",
            split="train",
            model_name="llada-smoke",
            decoding_config_hash="decode-sha",
            input_ids=torch.tensor([11, 12, 13, 14], dtype=torch.long),
            prompt_len=2,
            confirmed_token_ids=torch.tensor([1, 2], dtype=torch.long),
            decision_step=1,
            block_index=0,
            active_seq_idx=torch.tensor([0], dtype=torch.long),
            active_seq_mask=torch.tensor([True], dtype=torch.bool),
            active_q_mask=torch.tensor([[True, True, False, False]], dtype=torch.bool),
            candidate_indices=torch.tensor([0, 1, 2], dtype=torch.long),
            decode_indices=torch.tensor([2, 3], dtype=torch.long),
            layer_indices=(0, 1),
            hidden_states=torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
            logits_full=torch.randn(2, 8),
            token_weights=torch.tensor([1.0, 0.5], dtype=torch.float32),
            teacher_name=TeacherName.ATTENTION,
            teacher_raw=raw,
            teacher_norm=normalized,
            metadata={"group_size": 1, "uses_attention_at_inference": False},
        )

        # When: the artifact is saved and loaded from disk.
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "teacher.pt"
            save_teacher_artifact(artifact, path)
            loaded = load_teacher_artifact(path)

        # Then: tensor shapes, metadata, and normalized row sums survive the roundtrip.
        self.assertEqual(loaded.schema_version, 1)
        self.assertEqual(loaded.sample_id, artifact.sample_id)
        self.assertEqual(loaded.teacher_name, TeacherName.ATTENTION)
        self.assertEqual(tuple(loaded.teacher_raw.shape), (2, 3))
        self.assertTrue(torch.allclose(loaded.teacher_norm.sum(dim=-1), torch.ones(2)))
        self.assertEqual(loaded.metadata["group_size"], 1)
        self.assertEqual(loaded.metadata["uses_attention_at_inference"], False)

    def test_teacher_artifact_loader_rejects_malformed_confirmed_token_ids(self) -> None:
        # Given: saved teacher payloads whose confirmed ids would otherwise cast or compare incorrectly.
        from future_utility.records import RecordSchemaError, load_teacher_artifact

        valid_payload = _teacher_artifact().to_payload()
        invalid_ids = {
            "integer-valued-float": torch.tensor([1.0, 2.0], dtype=torch.float32),
            "fractional": torch.tensor([1.7, 2.0], dtype=torch.float32),
            "nan": torch.tensor([float("nan"), 2.0], dtype=torch.float32),
            "inf": torch.tensor([float("inf"), 2.0], dtype=torch.float32),
            "bool": torch.tensor([True, False], dtype=torch.bool),
            "complex": torch.tensor([1 + 0j, 2 + 0j], dtype=torch.complex64),
            "negative": torch.tensor([-1, 2], dtype=torch.long),
            "out-of-vocab": torch.tensor([8, 2], dtype=torch.long),
        }

        # When / Then: the public loader rejects every malformed target before callers consume it.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for case_name, confirmed_token_ids in invalid_ids.items():
                with self.subTest(case_name=case_name):
                    path = root / f"{case_name}.pt"
                    payload = dict(valid_payload)
                    payload["confirmed_token_ids"] = confirmed_token_ids
                    torch.save(payload, path)
                    with self.assertRaises(RecordSchemaError) as caught:
                        load_teacher_artifact(path)
                    self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_teacher_artifact_rejects_integer_valued_float_confirmed_token_ids(self) -> None:
        # Given: an artifact whose confirmed ids are float32 despite holding integral values.
        from dataclasses import replace

        from future_utility.records import RecordSchemaError

        artifact = _teacher_artifact()

        # When / Then: construction rejects the dtype before later metric code can cast it.
        with self.assertRaises(RecordSchemaError) as caught:
            replace(
                artifact,
                confirmed_token_ids=torch.tensor([1.0, 2.0], dtype=torch.float32),
            )
        self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_teacher_artifact_rejects_misaligned_teacher_width(self) -> None:
        # Given: teacher labels whose candidate width does not match candidate_indices.
        from future_utility.records import RecordSchemaError, TeacherLabelArtifact
        from future_utility.teachers import TeacherName

        # When / Then: construction rejects the inconsistent schema.
        with self.assertRaises(RecordSchemaError):
            TeacherLabelArtifact(
                sample_id="bad",
                dataset_name="gsm8k",
                split="train",
                model_name="llada-smoke",
                decoding_config_hash="decode-sha",
                input_ids=torch.tensor([1, 2], dtype=torch.long),
                prompt_len=1,
                confirmed_token_ids=torch.tensor([2], dtype=torch.long),
                decision_step=0,
                block_index=0,
                active_seq_idx=torch.tensor([0], dtype=torch.long),
                active_seq_mask=torch.tensor([True], dtype=torch.bool),
                active_q_mask=torch.tensor([[True, False]], dtype=torch.bool),
                candidate_indices=torch.tensor([0, 1, 2], dtype=torch.long),
                decode_indices=torch.tensor([1], dtype=torch.long),
                layer_indices=(0,),
                hidden_states=torch.zeros((1, 3, 4), dtype=torch.float32),
                logits_full=torch.zeros((1, 5), dtype=torch.float32),
                token_weights=torch.ones(1, dtype=torch.float32),
                teacher_name=TeacherName.LOO,
                teacher_raw=torch.zeros((1, 2), dtype=torch.float32),
                teacher_norm=torch.zeros((1, 2), dtype=torch.float32),
                metadata={},
            )


if __name__ == "__main__":
    unittest.main()
