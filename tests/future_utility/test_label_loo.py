from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class ToyForwardOutput:
    logits: torch.Tensor


class CountingToyLooModel:
    device = torch.device("cpu")

    def __init__(self, *, candidate_count: int, vocab_size: int = 5) -> None:
        self.candidate_count = candidate_count
        self.vocab_size = vocab_size
        self.forwarded_inputs: list[list[int]] = []

    @property
    def call_count(self) -> int:
        return len(self.forwarded_inputs)

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool,
        output_attentions: bool,
        use_cache: bool,
    ) -> ToyForwardOutput:
        del attention_mask, output_hidden_states, output_attentions, use_cache
        self.forwarded_inputs.extend(input_ids.detach().cpu().tolist())
        return ToyForwardOutput(
            logits=_toy_logits(
                input_ids.to(torch.long),
                candidate_count=self.candidate_count,
                vocab_size=self.vocab_size,
            )
        )


def _toy_logits(input_ids: torch.Tensor, *, candidate_count: int, vocab_size: int) -> torch.Tensor:
    batch, seq_len = input_ids.shape
    weights = torch.arange(1, candidate_count + 1, dtype=torch.float32, device=input_ids.device)
    signal = (input_ids[:, :candidate_count].to(torch.float32) * weights).sum(dim=-1)
    offsets = torch.arange(seq_len, dtype=torch.float32, device=input_ids.device) * 0.05
    logits = torch.zeros((batch, seq_len, vocab_size), dtype=torch.float32, device=input_ids.device)
    logits[:, :, 0] = -signal[:, None]
    logits[:, :, 1] = signal[:, None] + offsets[None, :]
    logits[:, :, 2] = signal[:, None] * 0.25
    return logits


def _toy_record(*, decode_count: int = 2):
    from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record

    record = build_synthetic_oracle_record(
        {"unique_id": "sample", "question": "A B C D", "answer": "E F"},
        index=0,
        config=OracleDecodeConfig(layer_indices=(0, 1), max_decode_tokens=decode_count),
    )
    model = CountingToyLooModel(candidate_count=int(record.candidate_indices.numel()))
    full_logits = _toy_logits(
        record.input_ids.unsqueeze(0),
        candidate_count=model.candidate_count,
        vocab_size=model.vocab_size,
    )[0, record.decode_indices]
    return replace(
        record,
        logits_full=full_logits,
        confirmed_token_ids=torch.arange(1, decode_count + 1, dtype=torch.long),
    )


def _expected_kl(record, *, group_offsets: range, mask_token_id: int) -> torch.Tensor:
    masked = record.input_ids.detach().clone()
    positions = record.candidate_indices[list(group_offsets)].to(torch.long)
    masked[positions] = mask_token_id
    ablated = _toy_logits(
        masked.unsqueeze(0),
        candidate_count=int(record.candidate_indices.numel()),
        vocab_size=int(record.logits_full.shape[-1]),
    )[0, record.decode_indices]
    full_log_probs = F.log_softmax(record.logits_full.to(torch.float32), dim=-1)
    ablated_log_probs = F.log_softmax(ablated.to(torch.float32), dim=-1)
    return (full_log_probs.exp() * (full_log_probs - ablated_log_probs)).sum(dim=-1)


class FutureUtilityLooLabelTests(unittest.TestCase):
    def test_build_loo_labels_from_oracle_record(self) -> None:
        # Given: an oracle record and a teacher-forced model whose logits depend on prefix tokens.
        from future_utility.label_loo import build_loo_label
        from future_utility.teachers import TeacherName

        record = _toy_record()
        model = CountingToyLooModel(candidate_count=int(record.candidate_indices.numel()))

        # When: grouped LOO labels are built from teacher-forced ablation forwards.
        label = build_loo_label(record, group_size=2, model=model, mask_token_id=0)

        # Then: labels are normalized and the artifact records the real grouped-ablation contract.
        self.assertEqual(label.teacher_name, TeacherName.LOO)
        self.assertEqual(tuple(label.teacher_norm.shape), (2, int(record.candidate_indices.numel())))
        self.assertTrue(torch.allclose(label.teacher_norm.sum(dim=-1), torch.ones(2)))
        self.assertEqual(label.metadata["loo_mode"], "real_teacher_forced_grouped_ablation")
        self.assertEqual(label.metadata["loo_group_size"], 2)
        self.assertEqual(label.metadata["loo_grouping_policy"], "contiguous")
        self.assertEqual(label.metadata["kl_direction"], "full||ablated")
        self.assertEqual(label.metadata["loo_group_count"], 2)
        self.assertNotIn("closed_form", set(label.metadata.values()))

    def test_oracle_cli_label_loo_writes_teacher_artifact(self) -> None:
        # Given: one collected oracle record on disk.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "data.jsonl"
            oracle_dir = root / "oracle"
            label_dir = root / "labels"
            dataset.write_text(
                json.dumps({"unique_id": "sample", "question": "A B C", "answer": "D"})
                + "\n"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"
            collect = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "collect-oracle",
                    "--dataset",
                    str(dataset),
                    "--limit",
                    "1",
                    "--out",
                    str(oracle_dir),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(collect.returncode, 0, collect.stderr)

            # When: the LOO teacher label command runs.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "label",
                    "--teacher",
                    "loo",
                    "--records",
                    str(oracle_dir),
                    "--out",
                    str(label_dir),
                    "--loo-group-size",
                    "2",
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: one LOO teacher artifact is written.
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("wrote 1 loo label", result.stdout)
            artifacts = list(label_dir.glob("*.pt"))
            self.assertEqual(len(artifacts), 1)
            from future_utility.records import load_teacher_artifact

            artifact = load_teacher_artifact(artifacts[0])
            self.assertEqual(artifact.metadata["loo_mode"], "real_teacher_forced_grouped_ablation")
            self.assertEqual(artifact.metadata["loo_group_size"], 2)

    def test_loo_divergence_broadcasts_contiguous_group_kl(self) -> None:
        from future_utility.label_loo import loo_divergence

        record = _toy_record()
        model = CountingToyLooModel(candidate_count=int(record.candidate_indices.numel()))

        divergence = loo_divergence(record, group_size=2, model=model, mask_token_id=0)
        first_group = _expected_kl(record, group_offsets=range(0, 2), mask_token_id=0)
        second_group = _expected_kl(record, group_offsets=range(2, 4), mask_token_id=0)

        self.assertEqual(model.call_count, 2)
        self.assertTrue(torch.allclose(divergence[:, :, 0], first_group.expand(2, -1), atol=1e-6))
        self.assertTrue(torch.allclose(divergence[:, :, 1], first_group.expand(2, -1), atol=1e-6))
        self.assertTrue(torch.allclose(divergence[:, :, 2], second_group.expand(2, -1), atol=1e-6))
        self.assertTrue(torch.allclose(divergence[:, :, 3], second_group.expand(2, -1), atol=1e-6))
        self.assertTrue(torch.count_nonzero(divergence[:, :, record.decode_indices]).item() == 0)

    def test_loo_group_size_changes_teacher_forced_forward_count(self) -> None:
        from future_utility.label_loo import loo_divergence

        record = _toy_record()
        singleton_model = CountingToyLooModel(candidate_count=int(record.candidate_indices.numel()))
        grouped_model = CountingToyLooModel(candidate_count=int(record.candidate_indices.numel()))

        loo_divergence(record, group_size=1, model=singleton_model, mask_token_id=0)
        loo_divergence(record, group_size=2, model=grouped_model, mask_token_id=0)

        self.assertEqual(singleton_model.call_count, 4)
        self.assertEqual(grouped_model.call_count, 2)

    def test_loo_group_size_must_be_positive(self) -> None:
        from future_utility.label_loo import loo_divergence
        from future_utility.records import RecordSchemaError

        record = _toy_record()
        model = CountingToyLooModel(candidate_count=int(record.candidate_indices.numel()))

        with self.assertRaises(RecordSchemaError):
            loo_divergence(record, group_size=0, model=model, mask_token_id=0)

    def test_default_loo_bundle_requires_explicit_oracle_backend_metadata(self) -> None:
        from future_utility.loo_ablation import default_loo_model_bundle
        from future_utility.records import RecordSchemaError

        # Given: a synthetic record whose backend marker was stripped after load.
        record = _toy_record()
        metadata = record.metadata
        if not isinstance(metadata, dict):
            self.fail(f"test fixture metadata must be mutable, got {type(metadata).__name__}")
        metadata.pop("oracle_backend")

        # When / Then: default bundle resolution rejects the ambiguous backend.
        with self.assertRaises(RecordSchemaError) as caught:
            default_loo_model_bundle(record)
        self.assertIn("oracle_backend", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
