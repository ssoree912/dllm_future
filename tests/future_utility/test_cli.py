from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class FutureUtilityCliTests(unittest.TestCase):
    def test_cli_smoke_generates_scores_and_keep_indices(self) -> None:
        # Given: the text-only smoke command and a temporary output path.
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "smoke.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"

            # When: the CLI runs the attention teacher smoke path.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.cli",
                    "smoke",
                    "--teacher",
                    "attention",
                    "--retention",
                    "0.5",
                    "--out",
                    str(out_path),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: it exits successfully and emits usable keep indices.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(out_path.read_text())
            self.assertEqual(payload["teacher"], "attention")
            self.assertEqual(payload["retention"], 0.5)
            self.assertTrue(payload["keep_indices"])
            self.assertEqual(payload["scorer_roundtrip"], True)
            self.assertEqual(payload["uses_attention_at_inference"], False)

    def test_cli_rejects_invalid_retention(self) -> None:
        # Given: an invalid retention ratio above one.
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "bad.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"

            # When: the CLI validates arguments.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.cli",
                    "smoke",
                    "--teacher",
                    "gradient",
                    "--retention",
                    "1.5",
                    "--out",
                    str(out_path),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: the command fails before writing output.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("retention must be in (0, 1]", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(out_path.exists())

    def test_cli_inspect_reports_missing_file_without_traceback(self) -> None:
        # Given: a missing smoke artifact path.
        env = os.environ.copy()
        env["PYTHONPATH"] = "src"

        # When: the inspect command is pointed at that path.
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "future_utility.cli",
                "inspect",
                "/tmp/future-utility-missing-artifact.json",
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: argparse reports the missing file without a traceback.
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("artifact not found", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
