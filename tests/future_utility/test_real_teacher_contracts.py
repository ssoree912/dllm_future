from __future__ import annotations

import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import torch


REAL_GRADIENT_OBJECTIVE: Final = "real_llada_confirmed_logprob"
REAL_GRADIENT_CAPTURE: Final = "post_cache_kv"
REAL_LOO_MODE: Final = "real_teacher_forced_grouped_ablation"
REAL_KL_DIRECTION: Final = "full||ablated"
TOY_GRADIENT_MODEL_PATH: Final = "toy://gradient-contract"
SCAFFOLD_METADATA_MARKERS: Final = (
    "logprob_confirmed_token_synthetic_replay",
    "synthetic",
    "closed_form",
    "scaffold",
)


class FutureUtilityRealTeacherContractTests(unittest.TestCase):
    def test_gradient_artifact_metadata_requires_real_teacher_contract(self) -> None:
        # Given: a fresh oracle record with no pre-existing label artifacts.
        from future_utility.label_gradient import label_gradient_records
        from future_utility.records import load_teacher_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            oracle_dir = _write_synthetic_oracle_record(root)
            label_dir = root / "labels_gradient"
            model = _ToyGradientReplayModel()
            loaded_model_paths: list[str] = []

            def model_factory(model_path: str) -> _ToyGradientReplayModel:
                loaded_model_paths.append(model_path)
                return model

            # When: gradient labels are generated and reloaded through the artifact surface.
            paths = label_gradient_records(oracle_dir, label_dir, model_factory=model_factory)
            artifact = load_teacher_artifact(paths[0])

        # Then: scaffold replay metadata is rejected in favor of the real teacher contract.
        self.assertEqual(loaded_model_paths, [TOY_GRADIENT_MODEL_PATH])
        self.assertEqual(artifact.metadata.get("teacher"), "gradient")
        self.assertEqual(artifact.metadata.get("gradient_objective"), REAL_GRADIENT_OBJECTIVE)
        self.assertEqual(artifact.metadata.get("gradient_capture"), REAL_GRADIENT_CAPTURE)
        _assert_no_scaffold_metadata(self, artifact.metadata)

    def test_loo_artifact_metadata_requires_real_grouped_ablation_contract(self) -> None:
        # Given: a fresh oracle record with no pre-existing label artifacts.
        from future_utility.label_loo import label_loo_records
        from future_utility.records import load_teacher_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            oracle_dir = _write_synthetic_oracle_record(root)
            label_dir = root / "labels_loo"

            # When: grouped LOO labels are generated and reloaded through the artifact surface.
            paths = label_loo_records(oracle_dir, label_dir, group_size=2)
            artifact = load_teacher_artifact(paths[0])

        # Then: closed-form scaffold metadata is rejected in favor of real ablation metadata.
        self.assertEqual(artifact.metadata.get("teacher"), "loo")
        self.assertEqual(artifact.metadata.get("loo_mode"), REAL_LOO_MODE)
        self.assertEqual(artifact.metadata.get("kl_direction"), REAL_KL_DIRECTION)
        self.assertEqual(artifact.metadata.get("loo_group_size"), 2)
        _assert_no_scaffold_metadata(self, artifact.metadata)


def _assert_no_scaffold_metadata(
    test_case: unittest.TestCase,
    metadata: Mapping[str, bool | float | int | str],
) -> None:
    values = tuple(str(value) for value in metadata.values())
    for marker in SCAFFOLD_METADATA_MARKERS:
        test_case.assertFalse(
            any(marker in value for value in values),
            f"metadata still contains scaffold marker {marker!r}: {metadata}",
        )


def _write_synthetic_oracle_record(root: Path) -> Path:
    from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
    from future_utility.oracle_records import save_oracle_record

    oracle_dir = root / "oracle"
    record = build_synthetic_oracle_record(
        {"unique_id": "sample", "question": "alpha beta gamma", "answer": "delta epsilon"},
        index=0,
        config=OracleDecodeConfig(
            model_name="toy-gradient-contract",
            model_path=TOY_GRADIENT_MODEL_PATH,
            layer_indices=(0,),
            max_decode_tokens=2,
            hidden_dim=2,
        ),
    )
    save_oracle_record(record, oracle_dir / "000000-sample.pt")
    return oracle_dir


class _ToyGradientOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _ToyGradientReplayModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(128, 2)
        self.output = torch.nn.Linear(2, 128, bias=False)
        with torch.no_grad():
            token_values = torch.arange(256, dtype=torch.float32).reshape(128, 2)
            vocab_values = torch.arange(128, dtype=torch.float32).unsqueeze(1)
            self.embedding.weight.copy_(token_values / 97.0)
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

        if inputs_embeds is None:
            if input_ids is None:
                raise AssertionError("toy replay requires input_ids or inputs_embeds")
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
