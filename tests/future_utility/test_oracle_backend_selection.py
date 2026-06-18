from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


class OracleBackendSelectionTests(unittest.TestCase):
    def test_collect_oracle_backend_synthetic_preserves_existing_record(self) -> None:
        # Given: a tiny JSONL dataset and an explicit synthetic backend.
        from future_utility.oracle_decode import OracleDecodeConfig, collect_oracle_records
        from future_utility.oracle_records import load_oracle_record

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "gsm8k.jsonl"
            dataset.write_text(json.dumps({"question": "A B", "answer": "C"}) + "\n")

            # When: records are collected through the backend selector.
            paths = collect_oracle_records(
                dataset_path=dataset,
                output_dir=root / "records",
                config=OracleDecodeConfig(backend="synthetic"),
                limit=1,
            )

            # Then: the synthetic artifact remains inspectable and labelled synthetic.
            record = load_oracle_record(paths[0])
            self.assertEqual(record.metadata["oracle_backend"], "synthetic")
            self.assertEqual(record.metadata["candidate_index_semantics"], "absolute_input_positions")
            self.assertEqual(record.metadata["decode_index_semantics"], "absolute_input_positions")

    def test_collect_oracle_backend_llada_fails_at_cuda_gate_without_fallback(self) -> None:
        if torch.cuda.is_available():
            self.skipTest("CUDA is available; llada backend no longer stops at the CUDA gate")
        # Given: a tiny JSONL dataset and a real LLaDA backend request.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "gsm8k.jsonl"
            out_dir = root / "records"
            dataset.write_text(json.dumps({"question": "A B", "answer": "C"}) + "\n")
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"

            # When: the CLI is run in this CPU/NVML-blocked environment.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "collect-oracle",
                    "--backend",
                    "llada",
                    "--dataset",
                    str(dataset),
                    "--limit",
                    "1",
                    "--out",
                    str(out_dir),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: the command reports the LLaDA gate and writes no synthetic fallback.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("llada backend blocked", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(list(out_dir.glob("*.pt")), [])

    def test_doctor_llada_cli_prints_json_report(self) -> None:
        # Given: the future utility CLI environment.
        env = os.environ.copy()
        env["PYTHONPATH"] = "src"

        # When: the LLaDA doctor command is invoked.
        result = subprocess.run(
            [sys.executable, "-m", "future_utility.oracle_cli", "doctor-llada"],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: it emits machine-readable environment status.
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertIn(payload["status"], {"ready", "blocked"})
        self.assertIn("cuda_available", payload)
        self.assertIn("model_cache_exists", payload)


if __name__ == "__main__":
    unittest.main()
