from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from future_utility.records import ArtifactValue


def _attention_payload() -> dict[str, ArtifactValue]:
    from future_utility.records import TeacherLabelArtifact
    from future_utility.teachers import TeacherName

    return TeacherLabelArtifact(
        sample_id="full-origin-malformed-id",
        dataset_name="gsm8k",
        split="train",
        model_name="llada-smoke",
        decoding_config_hash="decode-sha",
        input_ids=torch.tensor([10, 11], dtype=torch.long),
        prompt_len=1,
        confirmed_token_ids=torch.tensor([1], dtype=torch.long),
        decision_step=0,
        block_index=0,
        active_seq_idx=torch.tensor([0], dtype=torch.long),
        active_seq_mask=torch.tensor([True], dtype=torch.bool),
        active_q_mask=torch.tensor([[True, True]], dtype=torch.bool),
        candidate_indices=torch.tensor([0], dtype=torch.long),
        decode_indices=torch.tensor([1], dtype=torch.long),
        layer_indices=(0,),
        hidden_states=torch.zeros((1, 1, 2), dtype=torch.float32),
        logits_full=torch.tensor([[0.0, 4.0]], dtype=torch.float32),
        token_weights=torch.ones(1, dtype=torch.float32),
        teacher_name=TeacherName.ATTENTION,
        teacher_raw=torch.ones((1, 1), dtype=torch.float32),
        teacher_norm=torch.ones((1, 1), dtype=torch.float32),
        metadata={"uses_attention_at_inference": False},
    ).to_payload()


class FutureUtilityAblationEvalTests(unittest.TestCase):
    def test_masked_input_replaces_evicted_candidates_only(self) -> None:
        # Given: three prefix candidates where two are selected for retention.
        from future_utility.evaluate_ablation import masked_input_for_keep_indices

        input_ids = torch.tensor([10, 11, 12, 20, 21], dtype=torch.long)
        candidates = torch.tensor([0, 1, 2], dtype=torch.long)
        keep = torch.tensor([0, 2], dtype=torch.long)

        # When: the unselected candidate is ablated with the mask token.
        masked = masked_input_for_keep_indices(
            input_ids=input_ids,
            candidate_indices=candidates,
            keep_indices=keep,
            mask_token_id=99,
        )

        # Then: only candidate position 1 changes and decode tokens are untouched.
        self.assertEqual(masked.tolist(), [10, 99, 12, 20, 21])

    def test_compare_logits_reports_target_drop_and_argmax_flip(self) -> None:
        # Given: full logits predict the confirmed token and ablated logits flip away from it.
        from future_utility.evaluate_ablation import compare_logits

        full = torch.tensor([[0.0, 4.0], [3.0, 0.0]], dtype=torch.float32)
        ablated = torch.tensor([[4.0, 0.0], [3.0, 0.0]], dtype=torch.float32)
        targets = torch.tensor([1, 0], dtype=torch.long)

        # When: logits are compared against the full origin.
        result = compare_logits(full_logits=full, ablated_logits=ablated, confirmed_token_ids=targets)

        # Then: the metric captures one argmax flip and a positive target logprob drop.
        self.assertGreater(result.kl_full_to_ablated, 0.0)
        self.assertGreater(result.target_logprob_drop, 0.0)
        self.assertEqual(result.argmax_flip_rate, 0.5)
        self.assertEqual(result.confirmed_argmax_match_rate, 0.5)

    def test_compare_logits_rejects_confirmed_token_ids_outside_vocab(self) -> None:
        # Given: logits with a two-token vocabulary and an impossible confirmed id.
        from future_utility.evaluate_ablation import compare_logits
        from future_utility.records import RecordSchemaError

        full = torch.tensor([[0.0, 4.0]], dtype=torch.float32)
        ablated = torch.tensor([[4.0, 0.0]], dtype=torch.float32)
        targets = torch.tensor([2], dtype=torch.long)

        # When / Then: comparison surfaces the schema mismatch instead of wrapping the id.
        with self.assertRaises(RecordSchemaError) as caught:
            compare_logits(full_logits=full, ablated_logits=ablated, confirmed_token_ids=targets)
        self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_compare_logits_rejects_fractional_confirmed_token_ids(self) -> None:
        # Given: logits with a fractional token id that would truncate into the vocabulary.
        from future_utility.evaluate_ablation import compare_logits
        from future_utility.records import RecordSchemaError

        full = torch.tensor([[0.0, 4.0]], dtype=torch.float32)
        ablated = torch.tensor([[4.0, 0.0]], dtype=torch.float32)
        targets = torch.tensor([1.7], dtype=torch.float32)

        # When / Then: comparison rejects the fractional id before integer casting.
        with self.assertRaises(RecordSchemaError) as caught:
            compare_logits(full_logits=full, ablated_logits=ablated, confirmed_token_ids=targets)
        self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_compare_logits_rejects_integer_valued_float_confirmed_token_ids(self) -> None:
        # Given: logits with float32 token ids that numerically look integral.
        from future_utility.evaluate_ablation import compare_logits
        from future_utility.records import RecordSchemaError

        full = torch.tensor([[0.0, 4.0]], dtype=torch.float32)
        ablated = torch.tensor([[4.0, 0.0]], dtype=torch.float32)
        targets = torch.tensor([1.0], dtype=torch.float32)

        # When / Then: comparison rejects the dtype before casting targets to long.
        with self.assertRaises(RecordSchemaError) as caught:
            compare_logits(full_logits=full, ablated_logits=ablated, confirmed_token_ids=targets)
        self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_full_origin_summary_rejects_malformed_confirmed_token_ids(self) -> None:
        # Given: full-origin label payloads with invalid confirmed ids at the loader boundary.
        from future_utility.evaluate_ablation import _full_origin_summary
        from future_utility.records import RecordSchemaError

        valid_payload = _attention_payload()
        invalid_ids = {
            "integer-valued-float": torch.tensor([1.0], dtype=torch.float32),
            "fractional": torch.tensor([1.7], dtype=torch.float32),
            "nan": torch.tensor([float("nan")], dtype=torch.float32),
            "inf": torch.tensor([float("inf")], dtype=torch.float32),
            "bool": torch.tensor([True], dtype=torch.bool),
            "complex": torch.tensor([1 + 0j], dtype=torch.complex64),
            "negative": torch.tensor([-1], dtype=torch.long),
            "out-of-vocab": torch.tensor([2], dtype=torch.long),
        }

        # When / Then: the summary path rejects malformed ids before metric computation.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels_dir = root / "labels_attention"
            labels_dir.mkdir()
            for case_name, confirmed_token_ids in invalid_ids.items():
                with self.subTest(case_name=case_name):
                    path = labels_dir / f"{case_name}.pt"
                    payload = dict(valid_payload)
                    payload["confirmed_token_ids"] = confirmed_token_ids
                    torch.save(payload, path)
                    with self.assertRaises(RecordSchemaError) as caught:
                        _full_origin_summary((path,), root, retention=1.0)
                    self.assertIn("confirmed_token_ids", str(caught.exception))

    def test_ablation_summary_json_records_layer_policy(self) -> None:
        # Given: an eval-ablation summary produced under the default layer policy.
        from future_utility.ablation_metrics import AblationSummary
        from future_utility.evaluate_ablation import LayerPolicy, ablation_summaries_to_jsonable

        summary = AblationSummary(
            method="attention",
            retention=0.5,
            samples=1,
            avg_kept_candidates=2.0,
            kl_full_to_ablated=0.0,
            target_logprob_drop=0.0,
            argmax_flip_rate=0.0,
            confirmed_argmax_match_rate=1.0,
        )

        # When: the CLI JSON payload is prepared.
        payload = ablation_summaries_to_jsonable([summary], layer_policy=LayerPolicy.MEAN)

        # Then: each result row records the keep-set layer policy explicitly.
        self.assertEqual(payload[0]["layer_policy"], "mean")

    def test_eval_ablation_help_displays_layer_policy_default(self) -> None:
        # Given: the real eval-ablation CLI surface.
        command = [sys.executable, "-m", "future_utility.oracle_cli", "eval-ablation", "--help"]

        # When: help text is requested.
        result = subprocess.run(command, check=True, capture_output=True, text=True)

        # Then: the policy choices and default sequence keep-set policy are visible.
        self.assertIn("--layer-policy {mean,last,per-layer-mean}", result.stdout)
        self.assertRegex(result.stdout, r"default:\s+mean")


if __name__ == "__main__":
    unittest.main()
