from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TypeAlias

import torch

from future_utility.records import JsonValue
from tests.future_utility.stagea_cli_llada_fakes import (
    ATTENTION_PAYLOAD_KEYS,
    fake_generate_with_attention,
    fake_generate_without_attention,
    run_fake_llada_collect,
)

TestJsonNode: TypeAlias = JsonValue | list["TestJsonNode"] | dict[str, "TestJsonNode"]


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

    def test_eval_signals_reports_llada_attention_without_resource_keys(self) -> None:
        _assert_llada_attention_labels_eval_stage_a_without_resource_metrics(self)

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

    def test_llada_eager_attention_collection_writes_attention_payload_trace(self) -> None:
        # Given: a ready LLaDA runtime seam emits eager attention and post-cache values.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_path = root / "data.jsonl"
            out_dir = root / "trace"
            dataset_path.write_text('{"question":"Q?","answer":"unused"}\n', encoding="utf-8")

            # When: collection is invoked through the CLI with eager attention.
            result = run_fake_llada_collect(root, dataset_path, out_dir, fake_generate_with_attention)

            # Then: v2 trace artifacts include the attention payload required by labelers.
            self.assertEqual(result.returncode, 0, result.stdout)
            payload = json.loads(result.stdout)
            self.assertGreaterEqual(payload["written"], 1)
            paths = sorted(out_dir.glob("*.pt"))
            self.assertEqual(len(paths), payload["written"])
            trace_payload = torch.load(paths[0], map_location="cpu", weights_only=True)
            for key in ATTENTION_PAYLOAD_KEYS:
                self.assertIn(key, trace_payload)
            self.assertEqual(trace_payload["schema_version"], 2)
            self.assertEqual(trace_payload["cost_metadata"]["backend"], "llada")
            self.assertEqual(tuple(trace_payload["decision_attention_weights"].shape), (2, 8, 19))
            self.assertEqual(tuple(trace_payload["horizon_attention_weights"].shape), (2, 8, 19))
            self.assertEqual(tuple(trace_payload["value_norms"].shape), (2, 19))

    def test_llada_missing_attention_payload_blocks_without_writing_trace(self) -> None:
        # Given: a ready LLaDA runtime seam completes generation without eager weights.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_path = root / "data.jsonl"
            out_dir = root / "trace"
            dataset_path.write_text('{"question":"Q?","answer":"unused"}\n', encoding="utf-8")

            # When: collection cannot build a shape-valid attention payload.
            result = run_fake_llada_collect(root, dataset_path, out_dir, fake_generate_without_attention)

            # Then: it emits a structured blocker and writes no partial trace files.
            self.assertEqual(result.returncode, 77)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["status"], "blocked")
            self.assertEqual(payload["error"], "llada backend blocked")
            self.assertIn("decision_attention_weights", " ".join(payload["blockers"]))
            self.assertEqual(tuple(sorted(out_dir.glob("*.pt"))), tuple())


class StageACliEvalSignalTests(unittest.TestCase):
    def test_llada_attention_labels_eval_stage_a_without_resource_metrics(self) -> None:
        _assert_llada_attention_labels_eval_stage_a_without_resource_metrics(self)


def _run_stagea(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "future_utility.stagea_cli", *args], check=False, capture_output=True, text=True)


def _assert_llada_attention_labels_eval_stage_a_without_resource_metrics(test_case: unittest.TestCase) -> None:
    from tests.future_utility.test_stagea_attention import _llada_attention_payload

    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)
        trace_dir = root / "trace"
        labels_root = root / "labels"
        eval_path = root / "eval.json"
        trace_dir.mkdir()
        torch.save(_llada_attention_payload(), trace_dir / "trace.pt")

        for teacher in ("current-attention", "future-attention", "future-attention-value-norm"):
            label_result = _run_stagea(
                "label",
                "--teacher",
                teacher,
                "--records",
                str(trace_dir),
                "--out",
                str(labels_root / teacher),
            )
            test_case.assertEqual(label_result.returncode, 0, label_result.stderr)

        eval_result = _run_stagea(
            "eval-signals",
            "--records",
            str(trace_dir),
            "--labels-root",
            str(labels_root),
            "--retention",
            "0.5",
            "--out",
            str(eval_path),
        )

        test_case.assertEqual(eval_result.returncode, 0, eval_result.stderr)
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
        test_case.assertEqual(payload["stage"], "A")
        test_case.assertEqual(payload["signals"]["current_attention"]["available"], True)
        test_case.assertEqual(payload["signals"]["future_attention"]["available"], True)
        test_case.assertEqual(payload["signals"]["gradient"]["available"], False)
        test_case.assertEqual(payload["signals"]["loo"]["available"], False)
        test_case.assertEqual(payload["gates"]["gate1"]["status"], "pass")
        test_case.assertTrue(
            {
                "TPS",
                "throughput",
                "latency",
                "peak_allocated_gpu_memory",
                "physical_kv_bytes",
            }.isdisjoint(_json_keys(payload))
        )


def _json_keys(value: TestJsonNode) -> set[str]:
    if isinstance(value, dict):
        keys = set(value.keys())
        for item in value.values():
            keys.update(_json_keys(item))
        return keys
    if isinstance(value, list):
        keys: set[str] = set()
        for item in value:
            keys.update(_json_keys(item))
        return keys
    return set()


if __name__ == "__main__":
    unittest.main()
