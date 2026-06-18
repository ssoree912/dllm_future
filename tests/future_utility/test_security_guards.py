from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class UnsafeMarker:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        expression = f"__import__('pathlib').Path({str(self.marker)!r}).write_text('executed')"
        return eval, (expression,)


class FakeTokenizer:
    def add_special_tokens(self, tokens) -> None:
        del tokens


class FakeLLaDAModel:
    def to(self, device) -> FakeLLaDAModel:
        del device
        return self

    def eval(self) -> None:
        return None


class ArtifactSafeLoadTests(unittest.TestCase):
    def test_teacher_artifact_loader_rejects_pickle_global_without_executing_it(self) -> None:
        # Given: a .pt payload that would execute code if loaded through unrestricted pickle.
        from future_utility.records import RecordSchemaError, load_teacher_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            payload_path = root / "teacher.pt"
            marker_path = root / "unsafe-marker"
            torch.save(UnsafeMarker(marker_path), payload_path)

            # When: the public teacher artifact loader reads the file.
            with self.assertRaises((RecordSchemaError, TypeError)) as caught:
                load_teacher_artifact(payload_path)

            # Then: the load fails closed before the pickle global is executed.
            self.assertFalse(marker_path.exists())
            self.assertIsInstance(caught.exception, RecordSchemaError)

    def test_oracle_record_loader_rejects_pickle_global_without_executing_it(self) -> None:
        # Given: a .pt payload that would execute code if loaded through unrestricted pickle.
        from future_utility.oracle_records import load_oracle_record
        from future_utility.records import RecordSchemaError

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            payload_path = root / "oracle.pt"
            marker_path = root / "unsafe-marker"
            torch.save(UnsafeMarker(marker_path), payload_path)

            # When: the public oracle record loader reads the file.
            with self.assertRaises((RecordSchemaError, TypeError)) as caught:
                load_oracle_record(payload_path)

            # Then: the load fails closed before the pickle global is executed.
            self.assertFalse(marker_path.exists())
            self.assertIsInstance(caught.exception, RecordSchemaError)

    def test_existing_payload_shapes_still_roundtrip_through_safe_loaders(self) -> None:
        # Given: valid oracle and teacher artifacts in the current internal payload schema.
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.oracle_records import load_oracle_record, save_oracle_record
        from future_utility.records import TeacherLabelArtifact, load_teacher_artifact, save_teacher_artifact
        from future_utility.teachers import TeacherName

        oracle = build_synthetic_oracle_record(
            {"unique_id": "safe-roundtrip", "question": "A B", "answer": "C"},
            index=0,
            config=OracleDecodeConfig(layer_indices=(0,), max_decode_tokens=1),
        )
        teacher = TeacherLabelArtifact(
            sample_id=oracle.sample_id,
            dataset_name=oracle.dataset_name,
            split=oracle.split,
            model_name=oracle.model_name,
            decoding_config_hash=oracle.decoding_config_hash,
            input_ids=oracle.input_ids,
            prompt_len=oracle.prompt_len,
            confirmed_token_ids=oracle.confirmed_token_ids,
            decision_step=oracle.decision_step,
            block_index=oracle.block_index,
            active_seq_idx=oracle.active_seq_idx,
            active_seq_mask=oracle.active_seq_mask,
            active_q_mask=oracle.active_q_mask,
            candidate_indices=oracle.candidate_indices,
            decode_indices=oracle.decode_indices,
            layer_indices=oracle.layer_indices,
            hidden_states=oracle.hidden_states,
            logits_full=oracle.logits_full,
            token_weights=oracle.token_weights,
            teacher_name=TeacherName.ATTENTION,
            teacher_raw=torch.ones((len(oracle.layer_indices), int(oracle.candidate_indices.numel()))),
            teacher_norm=torch.ones((len(oracle.layer_indices), int(oracle.candidate_indices.numel()))),
            metadata={"uses_attention_at_inference": False},
        )

        # When: both artifacts are saved and reloaded through public helpers.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            oracle_path = root / "oracle.pt"
            teacher_path = root / "teacher.pt"
            save_oracle_record(oracle, oracle_path)
            save_teacher_artifact(teacher, teacher_path)
            loaded_oracle = load_oracle_record(oracle_path)
            loaded_teacher = load_teacher_artifact(teacher_path)

        # Then: valid tensor payloads still load and validate.
        self.assertEqual(loaded_oracle.sample_id, "safe-roundtrip")
        self.assertEqual(loaded_teacher.teacher_name, TeacherName.ATTENTION)
        self.assertEqual(tuple(loaded_teacher.teacher_raw.shape), (1, 2))


class LLaDARemoteCodeTrustTests(unittest.TestCase):
    def test_remote_code_decision_requires_explicit_opt_in(self) -> None:
        # Given: an arbitrary CLI-supplied model path and no opt-in environment.
        from future_utility.llada_remote_code import LLADA_REMOTE_CODE_ENV, should_trust_remote_code

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(LLADA_REMOTE_CODE_ENV, None)

            # When / Then: remote code trust is disabled by default.
            self.assertFalse(should_trust_remote_code("org/untrusted-model"))

        # When / Then: an explicit opt-in enables trust for intentional LLaDA runs.
        with patch.dict(os.environ, {LLADA_REMOTE_CODE_ENV: "1"}, clear=False):
            self.assertTrue(should_trust_remote_code("GSAI-ML/LLaDA-8B-Base"))

    def test_model_loader_passes_false_for_untrusted_path_without_opt_in(self) -> None:
        # Given: the oracle LLaDA loader is called with an arbitrary model path.
        from future_utility.llada_backend import _load_model_and_tokenizer
        from future_utility.llada_remote_code import LLADA_REMOTE_CODE_ENV
        from future_utility.oracle_decode import OracleDecodeConfig

        calls: list[tuple[str, bool | None]] = []

        def tokenizer_from_pretrained(*args, **kwargs) -> FakeTokenizer:
            del args
            calls.append(("tokenizer", kwargs.get("trust_remote_code")))
            return FakeTokenizer()

        def model_from_pretrained(*args, **kwargs) -> FakeLLaDAModel:
            del args
            calls.append(("model", kwargs.get("trust_remote_code")))
            return FakeLLaDAModel()

        # When: no explicit remote-code opt-in is present.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(LLADA_REMOTE_CODE_ENV, None)
            with patch(
                "future_utility.llada_backend.AutoTokenizer.from_pretrained",
                side_effect=tokenizer_from_pretrained,
            ), patch("src.models.LLaDAModelLM.from_pretrained", side_effect=model_from_pretrained):
                _load_model_and_tokenizer(
                    model_path="org/untrusted-model",
                    config=OracleDecodeConfig(
                        backend="llada",
                        model_path="org/untrusted-model",
                        device="cpu",
                    ),
                )

        # Then: neither tokenizer nor model load receives trust_remote_code=True.
        self.assertEqual(calls, [("tokenizer", False), ("model", False)])

    def test_gradient_loader_passes_false_for_metadata_path_without_opt_in(self) -> None:
        # Given: gradient replay loads a metadata-derived model path.
        from future_utility.llada_gradient import load_gradient_replay_model
        from future_utility.llada_remote_code import LLADA_REMOTE_CODE_ENV

        calls: list[bool | None] = []

        def model_from_pretrained(*args, **kwargs) -> FakeLLaDAModel:
            del args
            calls.append(kwargs.get("trust_remote_code"))
            return FakeLLaDAModel()

        # When: CUDA is available but no explicit remote-code opt-in is present.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(LLADA_REMOTE_CODE_ENV, None)
            with patch("torch.cuda.is_available", return_value=True), patch(
                "src.models.LLaDAModelLM.from_pretrained",
                side_effect=model_from_pretrained,
            ):
                load_gradient_replay_model("org/untrusted-model")

        # Then: the metadata path does not silently enable remote code.
        self.assertEqual(calls, [False])


if __name__ == "__main__":
    unittest.main()
