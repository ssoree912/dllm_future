from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class FutureUtilityStudentPipelineTests(unittest.TestCase):
    def test_train_and_evaluate_student_from_teacher_artifacts(self) -> None:
        # Given: one attention teacher artifact created from an oracle record.
        from future_utility.evaluate_student import evaluate_student_dir
        from future_utility.label_attention import build_attention_label
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.records import save_teacher_artifact
        from future_utility.train import StudentTrainConfig, train_student_from_dir

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "labels"
            ckpt = root / "student"
            labels.mkdir()
            record = build_synthetic_oracle_record(
                {"unique_id": "sample", "question": "alpha beta gamma", "answer": "delta"},
                index=0,
                config=OracleDecodeConfig(max_decode_tokens=1),
            )
            save_teacher_artifact(build_attention_label(record), labels / "sample.pt")

            # When: a student scorer is trained and evaluated from hidden states only.
            train_metrics = train_student_from_dir(
                labels,
                ckpt,
                config=StudentTrainConfig(steps=80, lr=0.05, scorer_dim=16),
            )
            eval_metrics = evaluate_student_dir(ckpt, labels, retention=1 / 3)

            # Then: the student checkpoint exists and inference uses no attention tensors.
            self.assertTrue((ckpt / "pytorch_model.bin").exists())
            self.assertLess(train_metrics["loss"], 0.1)
            self.assertEqual(eval_metrics["uses_attention_at_inference"], False)
            self.assertGreaterEqual(eval_metrics["avg_topk_overlap"], 1.0)

    def test_oracle_cli_train_and_eval_student_reports_metrics(self) -> None:
        # Given: one teacher artifact directory produced through the CLI.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "data.jsonl"
            oracle_dir = root / "oracle"
            label_dir = root / "labels"
            ckpt = root / "student"
            dataset.write_text(
                json.dumps({"unique_id": "sample", "question": "A B C", "answer": "D"})
                + "\n"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"
            commands = (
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
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "train-student",
                    "--labels",
                    str(label_dir),
                    "--out",
                    str(ckpt),
                    "--steps",
                    "80",
                ],
            )
            for command in commands:
                result = subprocess.run(
                    command,
                    cwd=Path(__file__).resolve().parents[2],
                    env=env,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

            # When: the trained student is evaluated through the CLI.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "eval-student",
                    "--checkpoint",
                    str(ckpt),
                    "--labels",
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

            # Then: metrics report attention-free inference and nonzero overlap.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["uses_attention_at_inference"], False)
            self.assertGreaterEqual(payload["avg_topk_overlap"], 1.0)


if __name__ == "__main__":
    unittest.main()
