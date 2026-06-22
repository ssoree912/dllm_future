from __future__ import annotations

import unittest

import torch
from transformers import PretrainedConfig, PreTrainedModel

from src.cache import dCache


class StageALLaDAGenerationCaptureTests(unittest.TestCase):
    def test_capture_path_requests_output_attentions(self) -> None:
        # Given: a Stage-A oracle capture asks vanilla generation for eager attention.
        from future_utility.oracle_capture import OracleCapture, OracleCaptureConfig
        from src.generation import generate

        model = _ToyGenerationModel()
        capture = OracleCapture(OracleCaptureConfig(capture_attention=True, layer_indices=(0,)))
        input_ids = torch.tensor([[3, 4]], dtype=torch.long)

        # When: generation runs through the public strategy seam.
        generate(
            model,
            input_ids=input_ids,
            strategy="vanilla",
            max_new_tokens=1,
            block_length=1,
            num_transfer_tokens=1,
            mask_token_id=99,
            oracle_capture=capture,
            ignore_unknown_args="forbid",
        )

        # Then: the model forward was explicitly asked for attention and the hook recorded it.
        self.assertEqual(model.output_attention_requests, [True])
        attention = capture.latest_attention(layer_idx=0).attention_weights
        self.assertEqual(tuple(attention.shape), (1, 1, 3, 3))

    def test_non_capture_generation_does_not_force_attentions(self) -> None:
        # Given: normal vanilla generation with no Stage-A capture request.
        from src.generation import generate

        model = _ToyGenerationModel()
        input_ids = torch.tensor([[3, 4]], dtype=torch.long)

        # When: generation runs through the public strategy seam.
        generate(
            model,
            input_ids=input_ids,
            strategy="vanilla",
            max_new_tokens=1,
            block_length=1,
            num_transfer_tokens=1,
            mask_token_id=99,
            ignore_unknown_args="forbid",
        )

        # Then: the baseline path omits or leaves false output_attentions.
        self.assertEqual(len(model.output_attention_requests), 1)
        self.assertIn(model.output_attention_requests[0], (None, False))


class _ToyGenerationConfig(PretrainedConfig):
    model_type = "toy_stagea_generation"

    def __init__(self) -> None:
        super().__init__()
        self.vocab_size = 128


class _ToyGenerationOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.hidden_states: tuple[torch.Tensor, ...] = tuple()


class _ToyGenerationModel(PreTrainedModel):
    config_class = _ToyGenerationConfig

    def __init__(self) -> None:
        super().__init__(_ToyGenerationConfig())
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.output_attention_requests: list[bool | None] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        past_key_values: dCache | None = None,
        use_cache: bool = False,
        output_attentions: bool | None = None,
    ) -> _ToyGenerationOutput:
        del attention_mask, position_ids, output_hidden_states, past_key_values, use_cache
        from future_utility.oracle_capture import (
            record_llada_attention_weights,
            record_llada_post_cache_kv,
        )

        self.output_attention_requests.append(output_attentions)
        key_states = input_ids.to(dtype=torch.float32).unsqueeze(1).unsqueeze(-1)
        value_states = key_states + 1.0
        record_llada_post_cache_kv(
            layer_idx=0,
            key_states=key_states,
            value_states=value_states,
            cache_positions=torch.arange(
                input_ids.size(1),
                dtype=torch.long,
                device=input_ids.device,
            ),
        )
        if output_attentions:
            seq_len = input_ids.size(1)
            attention = torch.eye(seq_len, dtype=torch.float32, device=input_ids.device)
            record_llada_attention_weights(
                layer_idx=0,
                attention_weights=attention.reshape(1, 1, seq_len, seq_len),
            )
        logits = torch.zeros(
            (input_ids.size(0), input_ids.size(1), self.config.vocab_size),
            dtype=torch.float32,
            device=input_ids.device,
        )
        logits[..., 7] = 10.0
        return _ToyGenerationOutput(logits=logits)


if __name__ == "__main__":
    unittest.main()
