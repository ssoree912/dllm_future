from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


class StageACliTraceTests(unittest.TestCase):
    def test_collect_trace_synthetic_and_inspect_trace_emit_dense_json(self) -> None:
        # Given: a small local dataset and the real Stage-A CLI module.
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "data.jsonl"
            out_dir = Path(tmp_dir) / "trace"
            dataset_path.write_text('{"question":"Q?","answer":"unused"}\n', encoding="utf-8")

            # When: collection and inspection are driven through the CLI.
            collect = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stagea_cli",
                    "collect-trace",
                    "--backend",
                    "synthetic",
                    "--dataset",
                    str(dataset_path),
                    "--limit",
                    "1",
                    "--max-new-tokens",
                    "16",
                    "--block-length",
                    "8",
                    "--out",
                    str(out_dir),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(collect.returncode, 0, collect.stderr)
            paths = sorted(out_dir.glob("*.pt"))
            inspect_result = subprocess.run(
                [sys.executable, "-m", "future_utility.stagea_cli", "inspect-trace", *(str(path) for path in paths)],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: the observable JSON reports a dense semi-AR decision.
            self.assertEqual(inspect_result.returncode, 0, inspect_result.stderr)
            payload = json.loads(inspect_result.stdout)
            self.assertEqual(payload["oracle_mode"], "dense_semi_ar_rollout")
            self.assertGreaterEqual(payload["decision_count"], 1)

    def test_label_attention_teachers_write_stagea_artifacts(self) -> None:
        # Given: attention-bearing Stage-A trace payloads and the real CLI module.
        from tests.future_utility.test_stagea_attention import _attention_payload

        with tempfile.TemporaryDirectory() as tmp_dir:
            trace_dir = Path(tmp_dir) / "trace"
            out_dir = Path(tmp_dir) / "labels"
            trace_dir.mkdir()
            torch.save(_attention_payload(), trace_dir / "trace.pt")

            for teacher, signal in (
                ("current-attention", "current_attention_baseline"),
                ("future-attention", "future_attention_teacher"),
                ("future-attention-value-norm", "future_attention_value_norm"),
            ):
                # When: label generation is driven through the CLI.
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "future_utility.stagea_cli",
                        "label",
                        "--teacher",
                        teacher,
                        "--records",
                        str(trace_dir),
                        "--out",
                        str(out_dir / teacher),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )

                # Then: JSON output and the saved artifact expose the expected signal contract.
                self.assertEqual(result.returncode, 0, result.stderr)
                payload = json.loads(result.stdout)
                self.assertEqual(payload["labels_written"], 1)
                self.assertEqual(payload["signal"], signal)
                label_payload = torch.load(payload["paths"][0], map_location="cpu", weights_only=True)
                self.assertEqual(label_payload["teacher_name"], signal)
                self.assertEqual(label_payload["cost_metadata"]["uses_attention_at_inference"], False)

    def test_label_gradient_and_loo_teachers_write_synthetic_artifacts(self) -> None:
        # Given: synthetic Stage-A trace payloads collected through the public CLI.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_path = root / "data.jsonl"
            trace_dir = root / "trace"
            dataset_path.write_text('{"question":"Q?","answer":"unused"}\n', encoding="utf-8")
            collect = _run_stagea("collect-trace", "--backend", "synthetic", "--dataset", str(dataset_path), "--limit", "1", "--max-new-tokens", "16", "--block-length", "8", "--out", str(trace_dir))
            self.assertEqual(collect.returncode, 0, collect.stderr)

            for teacher, expected in (("gradient", "gradxkv"), ("loo", "loo_delta_nll_singleton")):
                # When: the Stage-A label CLI is asked for synthetic replay-backed labels.
                out_dir = root / "labels" / teacher
                result = _run_stagea("label", "--teacher", teacher, "--records", str(trace_dir), "--out", str(out_dir))

                # Then: a v2 label artifact is written with the expected primary teacher.
                self.assertEqual(result.returncode, 0, result.stderr)
                payload = json.loads(result.stdout)
                self.assertGreaterEqual(payload["labels_written"], 1)
                label_payload = torch.load(payload["paths"][0], map_location="cpu", weights_only=True)
                self.assertEqual(label_payload["teacher_name"], expected)

    def test_build_student_features_writes_explicit_hidden_artifacts(self) -> None:
        # Given: plain attention labels that are not directly trainable by the student.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_path = root / "data.jsonl"
            trace_dir = root / "trace"
            labels_dir = root / "labels"
            features_dir = root / "features"
            dataset_path.write_text('{"question":"Q?","answer":"unused"}\n', encoding="utf-8")
            self.assertEqual(
                _run_stagea("collect-trace", "--backend", "synthetic", "--dataset", str(dataset_path), "--limit", "1", "--max-new-tokens", "16", "--block-length", "8", "--out", str(trace_dir)).returncode,
                0,
            )
            self.assertEqual(
                _run_stagea("label", "--teacher", "future-attention", "--records", str(trace_dir), "--out", str(labels_dir)).returncode,
                0,
            )

            # When: the explicit student feature artifact is generated.
            result = _run_stagea("build-student-features", "--labels", str(labels_dir), "--out", str(features_dir), "--source", "synthetic-smoke")

            # Then: the generated artifact carries explicit current-state hidden tensors.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            feature_payload = torch.load(payload["paths"][0], map_location="cpu", weights_only=True)
            self.assertEqual(feature_payload["student_feature_schema"], "stagea_student_features_v1")
            self.assertIn("candidate_hidden", feature_payload)
            self.assertIn("active_summary", feature_payload)

    def test_llada_eager_attention_collection_blocks_before_writing_unusable_trace(self) -> None:
        # Given: the real LLaDA collect path is asked to support eager attention labels.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_path = root / "data.jsonl"
            out_dir = root / "trace"
            dataset_path.write_text('{"question":"Q?","answer":"unused"}\n', encoding="utf-8")

            # When: collection is invoked with eager attention.
            result = _run_stagea("collect-trace", "--backend", "llada", "--model-path", str(root / "missing-model"), "--attention-impl", "eager", "--dataset", str(dataset_path), "--limit", "1", "--max-new-tokens", "16", "--block-length", "8", "--out", str(out_dir))

            # Then: it emits a structured blocker and does not write partial records.
            self.assertEqual(result.returncode, 77)
            self.assertIn("llada attention capture", result.stdout)
            self.assertFalse(out_dir.exists())

def _run_stagea(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "future_utility.stagea_cli", *args], check=False, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
