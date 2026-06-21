from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


class StageAEvaluationTests(unittest.TestCase):
    def test_rejects_legacy_prompt_ablation_summary(self) -> None:
        # Given: a legacy prompt-ablation JSON summary with v1 prompt-token metrics.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_eval import StageAEvalConfig, evaluate_stagea_signals

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            records_dir = root / "records"
            records_dir.mkdir()
            torch.save(_artifact("dense_trace").to_payload(), records_dir / "trace.pt")
            legacy = root / "legacy-summary.json"
            legacy.write_text(json.dumps({"avg_kept_prompt_tokens": 3.0}), encoding="utf-8")

            # When / Then: Stage-A eval rejects the legacy artifact instead of mixing it.
            with self.assertRaises(RecordSchemaError) as caught:
                evaluate_stagea_signals(
                    StageAEvalConfig(records=records_dir, labels_root=legacy, retention=0.5),
                )
            self.assertIn("legacy prompt ablation summary", str(caught.exception))

    def test_stagea_output_excludes_forbidden_memory_latency_keys(self) -> None:
        # Given: one dense trace plus current/future attention labels over the same candidates.
        from future_utility.stagea_eval import StageAEvalConfig, evaluate_stagea_signals

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            records_dir = root / "records"
            labels_dir = root / "labels"
            records_dir.mkdir()
            labels_dir.mkdir()
            torch.save(_artifact("dense_trace").to_payload(), records_dir / "trace.pt")
            torch.save(
                _artifact("current_attention_baseline", raw=torch.tensor([[4.0, 1.0, 0.5]])).to_payload(),
                labels_dir / "current.pt",
            )
            torch.save(
                _artifact("future_attention_teacher", raw=torch.tensor([[0.5, 5.0, 1.0]])).to_payload(),
                labels_dir / "future.pt",
            )

            # When: Stage-A signal evaluation is computed.
            payload = evaluate_stagea_signals(
                StageAEvalConfig(records=records_dir, labels_root=labels_dir, retention=0.5),
            )

            # Then: the JSON-ready report is Stage A only and contains no physical performance claims.
            forbidden = {"peak_allocated_gpu_memory", "TPS", "throughput", "latency", "physical_kv_bytes"}
            self.assertEqual(payload["stage"], "A")
            self.assertEqual(payload["bootstrap"], False)
            self.assertTrue(forbidden.isdisjoint(payload))
            self.assertIn(0.5, payload["retentions_evaluated"])
            self.assertEqual(payload["supported_retention_set"], [0.75, 0.5, 0.25])
            self.assertIn("candidate_retention", payload)
            self.assertIn("effective_total_retention", payload)
            self.assertEqual(payload["signals"]["future_attention"]["available"], True)
            for signal in payload["signals"].values():
                if signal["available"] is True:
                    self.assertNotIn("unavailable", str(signal["diagnostic"]))
            self.assertEqual(payload["signals"]["gradient"]["available"], False)
            self.assertIn("gate0", payload["gates"])
            self.assertGreaterEqual(payload["moving_saliency"]["resurrection_rate"], 0.0)

    def test_eval_reports_numeric_loo_kl_summary_from_saved_label(self) -> None:
        # Given: a saved sparse LOO label with a numeric secondary KL tensor.
        from future_utility.stagea_eval import StageAEvalConfig, evaluate_stagea_signals

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            records_dir = root / "records"
            labels_dir = root / "labels"
            records_dir.mkdir()
            labels_dir.mkdir()
            trace = _artifact("dense_trace")
            loo = _artifact(
                "loo_delta_nll_singleton",
                raw=torch.tensor([[1.0, float("nan"), 3.0]], dtype=torch.float32),
                utility_kl=torch.tensor([[0.25, float("nan"), 0.75]], dtype=torch.float32),
            )
            torch.save(trace.to_payload(), records_dir / "trace.pt")
            torch.save(loo.to_payload(), labels_dir / "loo.pt")

            # When: Stage-A eval consumes the saved label artifact.
            payload = evaluate_stagea_signals(
                StageAEvalConfig(records=records_dir, labels_root=labels_dir, retention=0.5),
            )

        # Then: fidelity summary exposes numeric KL fields over observed entries only.
        fidelity = payload["fidelity_summary"]
        self.assertEqual(fidelity["loo_kl_observed_count"], 2)
        self.assertEqual(fidelity["loo_kl_missing_count"], 0)
        self.assertAlmostEqual(fidelity["loo_kl_mean"], 0.5)
        self.assertAlmostEqual(fidelity["loo_kl_max"], 0.75)
        self.assertNotIsInstance(fidelity["kl"], str)

    def test_eval_marks_legacy_loo_kl_unavailable_without_fake_zeros(self) -> None:
        # Given: a saved LOO label from the legacy shape without a KL tensor.
        from future_utility.stagea_eval import StageAEvalConfig, evaluate_stagea_signals

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            records_dir = root / "records"
            labels_dir = root / "labels"
            records_dir.mkdir()
            labels_dir.mkdir()
            torch.save(_artifact("dense_trace").to_payload(), records_dir / "trace.pt")
            torch.save(
                _artifact("loo_delta_nll_singleton", raw=torch.tensor([[1.0, float("nan"), 3.0]], dtype=torch.float32)).to_payload(),
                labels_dir / "loo.pt",
            )

            # When: Stage-A eval consumes the legacy LOO label.
            payload = evaluate_stagea_signals(
                StageAEvalConfig(records=records_dir, labels_root=labels_dir, retention=0.5),
            )

        # Then: KL is explicitly unavailable and no numeric zero summary is fabricated.
        fidelity = payload["fidelity_summary"]
        self.assertEqual(fidelity["kl"]["available"], False)
        self.assertEqual(fidelity["loo_kl_missing_count"], 1)
        self.assertNotIn("loo_kl_mean", fidelity)

    def test_cli_eval_signals_writes_json(self) -> None:
        # Given: a dense trace directory and labels-root with unrelated evidence files.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            records_dir = root / "records"
            labels_root = root / "evidence"
            out_path = root / "eval.json"
            records_dir.mkdir()
            labels_root.mkdir()
            (labels_root / "task-log.txt").write_text("not a label", encoding="utf-8")
            torch.save(_artifact("dense_trace").to_payload(), records_dir / "trace.pt")
            torch.save(
                _artifact("future_attention_teacher", raw=torch.tensor([[0.5, 5.0, 1.0]])).to_payload(),
                labels_root / "future.pt",
            )

            # When: the real CLI command writes an eval-signals report.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stagea_cli",
                    "eval-signals",
                    "--records",
                    str(records_dir),
                    "--labels-root",
                    str(labels_root),
                    "--retention",
                    "0.5",
                    "--out",
                    str(out_path),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: the report is observable JSON with Stage-A retention fields.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["stage"], "A")
            self.assertIn("candidate_retention", payload)
            self.assertIn("effective_total_retention", payload)


def _artifact(teacher_name: str, *, raw: torch.Tensor | None = None, utility_kl: torch.Tensor | None = None):
    from future_utility.stagea_records import (
        StageACandidatePosition,
        StageADecisionProtocol,
        StageAHorizonEvent,
        StageATeacherLabelArtifact,
    )

    utility_raw = raw if raw is not None else torch.tensor([[1.0, 3.0, 2.0]], dtype=torch.float32)
    return StageATeacherLabelArtifact(
        sample_id="toy-0",
        dataset_name="toy",
        split="test",
        model_name="toy-model",
        decoding_config_hash="toy-hash",
        input_ids=torch.tensor([11, 12, 21, 22, 23, 24, 25], dtype=torch.long),
        prompt_len=2,
        block_index=0,
        decision_step=1,
        candidate_scope="response_nonactive",
        candidate_positions=(
            StageACandidatePosition(position=2, region="decoded_prefix"),
            StageACandidatePosition(position=5, region="masked_suffix"),
            StageACandidatePosition(position=6, region="masked_suffix"),
        ),
        protected_prompt_positions=torch.tensor([0, 1], dtype=torch.long),
        protected_active_positions=torch.tensor([3, 4], dtype=torch.long),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=(
            StageAHorizonEvent(position=3, token_id=1, event_step=1),
            StageAHorizonEvent(position=4, token_id=2, event_step=2),
        ),
        layer_indices=(0,),
        teacher_name=teacher_name,
        utility_raw=utility_raw,
        utility_normalized=torch.softmax(torch.nan_to_num(utility_raw, nan=-1.0), dim=1),
        observed_mask=torch.isfinite(utility_raw),
        valid_layer_flags=torch.ones((1,), dtype=torch.bool),
        raw_scale_summary={"min": 1.0, "max": 3.0, "mean": 2.0},
        cost_metadata={
            "oracle_mode": "dense_semi_ar_rollout",
            "backend": "toy",
            "uses_gold_teacher_input": False,
            "uses_physical_kv_deletion": False,
        },
        coverage_metadata={"observed_fraction": 1.0},
        utility_kl=utility_kl,
    )


if __name__ == "__main__":
    unittest.main()
