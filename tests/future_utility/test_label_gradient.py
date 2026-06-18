from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch


class FutureUtilityGradientLabelTests(unittest.TestCase):
    def test_build_gradient_labels_uses_real_replay_metadata_and_post_cache_grads(self) -> None:
        # Given: an oracle record and a tiny replay model that captures post-cache K/V.
        from future_utility.label_gradient import build_gradient_label
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.teachers import TeacherName, topk_keep_indices

        record = build_synthetic_oracle_record(
            {"unique_id": "sample", "question": "alpha beta gamma", "answer": "delta"},
            index=0,
            config=OracleDecodeConfig(layer_indices=(0,), max_decode_tokens=1, hidden_dim=2),
        )
        model = _ToyGradientReplayModel()

        # When: gradient labels are built through the real grad-enabled replay path.
        label = build_gradient_label(record, model=model)

        # Then: labels come from post-cache K/V gradients, not synthetic replay metadata.
        self.assertEqual(label.teacher_name, TeacherName.GRADIENT)
        self.assertEqual(tuple(label.teacher_norm.shape), (1, 3))
        self.assertTrue(torch.allclose(label.teacher_norm.sum(dim=-1), torch.ones(1)))
        self.assertGreater(float(label.teacher_raw.max().item()), float(label.teacher_raw.min().item()))
        self.assertEqual(label.metadata["gradient_objective"], "real_llada_confirmed_logprob")
        self.assertEqual(label.metadata["gradient_capture"], "post_cache_kv")
        self.assertEqual(model.forward_calls, int(record.decode_indices.numel()))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))
        self.assertEqual(topk_keep_indices(label.teacher_norm, retention=1 / 3).shape, (1, 1))

    def test_gradient_signal_tensors_replay_post_cache_shape_when_multiple_decode_tokens(self) -> None:
        # Given: a multi-token oracle record and a replay model with post-cache K/V hooks.
        from future_utility.label_gradient import gradient_signal_tensors
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record

        record = build_synthetic_oracle_record(
            {"unique_id": "sample", "question": "alpha beta gamma", "answer": "delta epsilon"},
            index=0,
            config=OracleDecodeConfig(layer_indices=(0,), max_decode_tokens=2, hidden_dim=2),
        )
        model = _ToyGradientReplayModel()

        # When: the gradients are replayed from confirmed-token logprob objectives.
        key_grads, value_grads = gradient_signal_tensors(record, model=model)

        # Then: the replay preserves [layers, decode_count, seq_len, hidden_dim] and real signal.
        expected_shape = (
            len(record.layer_indices),
            int(record.decode_indices.numel()),
            int(record.input_ids.numel()),
            2,
        )
        self.assertEqual(tuple(key_grads.shape), expected_shape)
        self.assertEqual(tuple(value_grads.shape), expected_shape)
        self.assertFalse(torch.allclose(key_grads[0, 0], key_grads[0, 1]))
        self.assertGreater(float(value_grads.abs().sum().item()), 0.0)
        self.assertEqual(model.forward_calls, int(record.decode_indices.numel()))

    def test_gradient_replay_rejects_fractional_confirmed_token_id_before_truncation(self) -> None:
        # Given: a replay record whose fractional confirmed id would truncate into vocabulary.
        from dataclasses import replace

        from future_utility.llada_gradient import _confirmed_target
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.records import RecordSchemaError

        record = build_synthetic_oracle_record(
            {"unique_id": "fractional-target", "question": "alpha beta", "answer": "gamma"},
            index=0,
            config=OracleDecodeConfig(max_decode_tokens=1),
        )
        # When / Then: the target path rejects the malformed id before any int cast can truncate.
        with self.assertRaises(RecordSchemaError) as caught:
            malformed = replace(record, confirmed_token_ids=torch.tensor([1.7], dtype=torch.float32))
            _confirmed_target(malformed, 0, vocab_size=int(record.logits_full.size(-1)))
        self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_confirmed_target_rejects_integer_valued_float_confirmed_token_id(self) -> None:
        # Given: a replay record mutated after construction with a float32 confirmed id.
        from future_utility.llada_gradient import _confirmed_target
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.records import RecordSchemaError

        record = build_synthetic_oracle_record(
            {"unique_id": "integer-float-target", "question": "alpha beta", "answer": "gamma"},
            index=0,
            config=OracleDecodeConfig(max_decode_tokens=1),
        )
        object.__setattr__(record, "confirmed_token_ids", torch.tensor([1.0], dtype=torch.float32))

        # When / Then: the replay target path rejects the dtype before its int cast.
        with self.assertRaises(RecordSchemaError) as caught:
            _confirmed_target(record, 0, vocab_size=int(record.logits_full.size(-1)))
        self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_label_gradient_records_reuses_loaded_model_for_shared_model_path(self) -> None:
        # Given: two oracle records with the same model path on disk.
        from future_utility.label_gradient import label_gradient_records
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.oracle_records import save_oracle_record

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            oracle_dir = root / "oracle"
            label_dir = root / "labels"
            config = OracleDecodeConfig(
                model_path="toy://gradient",
                model_name="toy-gradient",
                layer_indices=(0,),
                max_decode_tokens=1,
                hidden_dim=2,
            )
            records = [
                build_synthetic_oracle_record(
                    {"unique_id": "sample-a", "question": "A B C", "answer": "D"},
                    index=0,
                    config=config,
                ),
                build_synthetic_oracle_record(
                    {"unique_id": "sample-b", "question": "E F G", "answer": "H"},
                    index=1,
                    config=config,
                ),
            ]
            for index, record in enumerate(records):
                save_oracle_record(record, oracle_dir / f"{index:06d}-{record.sample_id}.pt")
            calls: list[str] = []
            model = _ToyGradientReplayModel()

            def model_factory(model_path: str) -> _ToyGradientReplayModel:
                calls.append(model_path)
                return model

            # When: the records directory is labelled.
            paths = label_gradient_records(
                oracle_dir,
                label_dir,
                model_factory=model_factory,
            )

            # Then: one model load serves both records and artifacts record real metadata.
            self.assertEqual(calls, ["toy://gradient"])
            self.assertEqual(len(paths), 2)
            self.assertEqual(len(list(label_dir.glob("*.pt"))), 2)
            self.assertEqual(model.forward_calls, 2)


class _ToyGradientOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _ToyGradientReplayModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(128, 2)
        self.output = torch.nn.Linear(2, 128, bias=False)
        self.forward_calls = 0
        with torch.no_grad():
            token_values = torch.arange(256, dtype=torch.float32).reshape(128, 2)
            self.embedding.weight.copy_(token_values / 97.0)
            vocab_values = torch.arange(128, dtype=torch.float32).unsqueeze(1)
            self.output.weight.copy_(torch.cat((vocab_values + 1.0, 128.0 - vocab_values), dim=1) / 128.0)

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.embedding

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> _ToyGradientOutput:
        del attention_mask, output_hidden_states, output_attentions, use_cache
        from future_utility.oracle_capture import record_llada_post_cache_kv

        self.forward_calls += 1
        if inputs_embeds is None:
            if input_ids is None:
                raise AssertionError("toy replay requires ids or embeds")
            hidden = self.embedding(input_ids)
        else:
            hidden = inputs_embeds
        key_states = hidden.unsqueeze(1)
        value_states = (hidden * hidden).unsqueeze(1)
        record_llada_post_cache_kv(
            layer_idx=0,
            key_states=key_states,
            value_states=value_states,
            cache_positions=torch.arange(hidden.size(1), dtype=torch.long, device=hidden.device),
        )
        positions = torch.arange(1, hidden.size(1) + 1, dtype=hidden.dtype, device=hidden.device).view(1, -1, 1)
        mixed = key_states.squeeze(1) + value_states.squeeze(1)
        context = (mixed * positions).sum(dim=1, keepdim=True) / float(hidden.size(1))
        logits = self.output(mixed + context)
        return _ToyGradientOutput(logits=logits)


if __name__ == "__main__":
    unittest.main()
