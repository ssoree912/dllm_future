from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class StageBRefreshTraceTests(unittest.TestCase):
    def test_collects_synthetic_mixed_cache_records(self) -> None:
        # Given: one synthetic dataset row and three off-policy cache policies.
        from future_utility.stageb_refresh_records import load_stageb_refresh_artifact
        from future_utility.stageb_refresh_trace import (
            StageBTraceConfig,
            collect_stageb_refresh_trace,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))
            out_dir = Path(tmp_dir) / "trace"

            # When: the Stage-B collector writes mixed-cache trace decisions.
            paths = collect_stageb_refresh_trace(
                StageBTraceConfig(
                    dataset_path=dataset,
                    out_dir=out_dir,
                    limit=1,
                    max_new_tokens=16,
                    block_length=8,
                    policies=("dense", "periodic", "random"),
                )
            )

            # Then: each record has Q_t, candidates, dense targets from generated frames,
            # and never marks gold/final answers as teacher input.
            self.assertGreaterEqual(len(paths), 3)
            records = tuple(load_stageb_refresh_artifact(path) for path in paths)
        policies = {record.mixed_cache_state.mixed_cache_policy for record in records}
        self.assertEqual(policies, {"dense", "periodic", "random"})
        first = records[0]
        self.assertGreater(len(first.active_query_positions), 0)
        self.assertGreater(len(first.candidate_positions), 0)
        self.assertEqual(first.base_refresh_set, first.active_query_positions)
        self.assertFalse(first.cost_metadata["uses_gold_teacher_input"])
        self.assertEqual(first.raw_metadata["teacher_target_source"], "dense_pseudo_targets")
        self.assertGreater(float(first.proxy_metadata["lagged_attention_mean"]), 0.0)
        for target in first.dense_pseudo_targets:
            self.assertEqual(target.token_id, int(first.input_ids[target.position]))

    def test_accepts_local_cache_policy_names(self) -> None:
        # Given: local dLLM/d2Cache policy names from the plan.
        from future_utility.stageb_refresh_records import load_stageb_refresh_artifact
        from future_utility.stageb_refresh_trace import (
            StageBTraceConfig,
            collect_stageb_refresh_trace,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))

            # When: synthetic collection uses the local baseline policy names.
            paths = collect_stageb_refresh_trace(
                StageBTraceConfig(
                    dataset_path=dataset,
                    out_dir=Path(tmp_dir) / "trace",
                    limit=1,
                    max_new_tokens=16,
                    block_length=8,
                    policies=("dllm-cache-local", "d2cache-local"),
                )
            )

            # Then: those names are preserved in the Stage-B mixed-cache state.
            policies = {
                load_stageb_refresh_artifact(path).mixed_cache_state.mixed_cache_policy
                for path in paths
            }
        self.assertEqual(policies, {"dllm-cache-local", "d2cache-local"})

    def test_inspect_reports_policy_distribution_and_candidate_counts(self) -> None:
        # Given: a synthetic trace directory with three policies.
        from future_utility.stageb_refresh_trace import (
            StageBTraceConfig,
            collect_stageb_refresh_trace,
            inspect_stageb_refresh_trace,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))
            paths = collect_stageb_refresh_trace(
                StageBTraceConfig(
                    dataset_path=dataset,
                    out_dir=Path(tmp_dir) / "trace",
                    limit=1,
                    max_new_tokens=16,
                    block_length=8,
                    policies=("dense", "periodic", "random"),
                )
            )

            # When: inspection reads the actual Stage-B artifacts.
            summary = inspect_stageb_refresh_trace(paths).to_jsonable()

        # Then: the observable summary is sufficient for QA assertions.
        self.assertEqual(summary["stage"], "B")
        self.assertGreater(summary["decision_count"], 0)
        self.assertEqual(summary["policies"], ["dense", "periodic", "random"])
        self.assertGreater(summary["candidate_count_total"], 0)
        self.assertGreater(summary["active_query_count_min"], 0)
        self.assertFalse(summary["uses_gold_teacher_input"])

    def test_rejects_gold_answer_teacher_targets(self) -> None:
        # Given: a caller tries to label teacher targets with gold/final answer text.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_trace import (
            StageBTraceConfig,
            collect_stageb_refresh_trace,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))
            config = StageBTraceConfig(
                dataset_path=dataset,
                out_dir=Path(tmp_dir) / "trace",
                limit=1,
                max_new_tokens=16,
                block_length=8,
                policies=("dense",),
                teacher_target_source="gold_answer",
            )

            # When / Then: collection fails before writing a misleading trace.
            with self.assertRaises(RecordSchemaError) as caught:
                collect_stageb_refresh_trace(config)
        self.assertIn("teacher_target_source", str(caught.exception))

    def test_rejects_malformed_collection_inputs(self) -> None:
        # Given: malformed collection boundaries from the adversarial matrix.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_trace import (
            StageBTraceConfig,
            collect_stageb_refresh_trace,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))
            base = {
                "dataset_path": dataset,
                "out_dir": Path(tmp_dir) / "trace",
                "limit": 1,
                "max_new_tokens": 16,
                "block_length": 8,
                "policies": ("dense",),
            }
            bad_configs = (
                StageBTraceConfig(**{**base, "policies": ("not-a-policy",)}),
                StageBTraceConfig(**{**base, "dataset_path": Path(tmp_dir) / "missing.jsonl"}),
                StageBTraceConfig(**{**base, "max_new_tokens": 8}),
                StageBTraceConfig(**{**base, "block_length": 0}),
            )

            # When / Then: each invalid boundary fails fast with a schema error.
            for config in bad_configs:
                with self.subTest(config=config):
                    with self.assertRaises(RecordSchemaError):
                        collect_stageb_refresh_trace(config)

    def test_cli_collect_and_inspect_trace(self) -> None:
        # Given: the public CLI surface requested by the plan.
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))
            out_dir = Path(tmp_dir) / "trace"

            # When: collect-trace and inspect-trace are invoked as binaries.
            collect = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "collect-trace",
                    "--backend",
                    "synthetic",
                    "--dataset",
                    str(dataset),
                    "--limit",
                    "1",
                    "--max-new-tokens",
                    "16",
                    "--block-length",
                    "8",
                    "--policies",
                    "dense",
                    "periodic",
                    "random",
                    "--out",
                    str(out_dir),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(collect.returncode, 0, collect.stderr)
            inspect = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "inspect-trace",
                    *[str(path) for path in sorted(out_dir.glob("*.pt"))],
                ],
                check=False,
                capture_output=True,
                text=True,
            )

        # Then: inspect emits parseable Stage-B JSON, not just log text.
        self.assertEqual(inspect.returncode, 0, inspect.stderr)
        payload = json.loads(inspect.stdout)
        self.assertEqual(payload["stage"], "B")
        self.assertEqual(payload["policies"], ["dense", "periodic", "random"])
        self.assertGreater(payload["decision_count"], 0)
        self.assertFalse(payload["uses_gold_teacher_input"])

    def test_cli_collects_llada_trace_records_when_backend_is_available(self) -> None:
        # Given: a ready LLaDA backend exposed through the public Stage-B collect-trace CLI.
        from future_utility import stageb_cli, stageb_refresh_trace
        from future_utility.stageb_refresh_records import load_stageb_refresh_artifact
        from tests.future_utility.stagea_cli_llada_fakes import (
            _FakeLLaDAModel,
            _FakeTokenizer,
            _ready_llada_report,
            fake_generate_with_attention,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))
            out_dir = Path(tmp_dir) / "llada-trace"
            args = (
                "collect-trace",
                "--backend",
                "llada",
                "--model-path",
                str(Path(tmp_dir) / "ready-model"),
                "--model-name",
                "LLaDA-8B-Base",
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--attention-impl",
                "eager",
                "--dataset",
                str(dataset),
                "--limit",
                "1",
                "--max-new-tokens",
                "16",
                "--block-length",
                "8",
                "--policies",
                "dense",
                "periodic",
                "--num-layers",
                "2",
                "--out",
                str(out_dir),
            )

            # When: Stage-B collection runs through the LLaDA backend path.
            with (
                patch.object(sys, "argv", ["future_utility.stageb_cli", *args]),
                patch.object(stageb_cli, "inspect_llada_environment", return_value=_ready_llada_report()),
                patch.object(stageb_refresh_trace, "_load_llada_runtime", return_value=(_FakeLLaDAModel(), _FakeTokenizer())),
                patch.object(stageb_refresh_trace, "_generate_vanilla", side_effect=fake_generate_with_attention),
            ):
                returncode = stageb_cli.main()

            paths = sorted(out_dir.glob("*.pt"))
            record = load_stageb_refresh_artifact(paths[0])

            # Then: real-backend wiring produces Stage-B refresh artifacts, not a backend-unavailable gate.
            self.assertEqual(returncode, 0)
            self.assertGreaterEqual(len(paths), 2)
            self.assertEqual(record.model_name, "LLaDA-8B-Base")
            self.assertEqual(record.cost_metadata["backend"], "llada")
            self.assertIsNotNone(record.finite_replay_payload)


def _dataset(root: Path) -> Path:
    path = root / "samples.jsonl"
    row = {"question": "What is 2 + 2?", "answer": "4"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    unittest.main()
