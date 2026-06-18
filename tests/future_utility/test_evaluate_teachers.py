from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class FutureUtilityTeacherEvaluationTests(unittest.TestCase):
    def test_evaluate_teacher_artifact_beats_prefix_baseline(self) -> None:
        # Given: an attention teacher artifact with utility concentrated at the last candidate.
        from future_utility.evaluate_teachers import evaluate_teacher_artifact
        from future_utility.label_attention import build_attention_label
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record

        record = build_synthetic_oracle_record(
            {"unique_id": "sample", "question": "alpha beta gamma", "answer": "delta"},
            index=0,
            config=OracleDecodeConfig(max_decode_tokens=1),
        )
        artifact = build_attention_label(record)

        # When: teacher top-k retention is compared with prefix-first retention.
        result = evaluate_teacher_artifact(artifact, retention=1 / 3)

        # Then: teacher retention keeps more normalized utility than the baseline.
        self.assertEqual(result.teacher, "attention")
        self.assertGreater(result.teacher_retained_mass, result.prefix_retained_mass)
        self.assertEqual(result.beats_prefix, True)

    def test_oracle_cli_eval_teacher_reports_metrics(self) -> None:
        # Given: one attention teacher artifact on disk.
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
            for command in (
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
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "label",
                    "--teacher",
                    "attention",
                    "--records",
                    str(oracle_dir),
                    "--out",
                    str(label_dir),
                ],
            ):
                result = subprocess.run(
                    command,
                    cwd=Path(__file__).resolve().parents[2],
                    env=env,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

            # When: the teacher eval command runs.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "eval-teacher",
                    "--records",
                    str(label_dir),
                    "--retention",
                    "0.34",
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: JSON metrics report that teacher top-k beats prefix baseline.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["count"], 1)
            self.assertEqual(payload["beats_prefix_rate"], 1.0)

    def test_oracle_cli_eval_teacher_rejects_invalid_retention(self) -> None:
        # Given: an empty directory and an invalid retention ratio.
        with tempfile.TemporaryDirectory() as tmp_dir:
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"

            # When: the teacher eval command validates retention.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "eval-teacher",
                    "--records",
                    tmp_dir,
                    "--retention",
                    "1.5",
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: it fails without a traceback.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("retention must be in (0, 1]", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
