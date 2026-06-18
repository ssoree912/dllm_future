from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


class FutureUtilityAttentionLabelTests(unittest.TestCase):
    def test_build_attention_labels_from_oracle_record(self) -> None:
        # Given: an oracle record whose attention tensor prefers the last prefix candidate.
        from future_utility.label_attention import build_attention_label
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.teachers import TeacherName, topk_keep_indices

        record = build_synthetic_oracle_record(
            {"unique_id": "sample", "question": "alpha beta gamma", "answer": "delta"},
            index=0,
            config=OracleDecodeConfig(layer_indices=(0, 1), max_decode_tokens=1),
        )

        # When: attention labels are built from the oracle record.
        label = build_attention_label(record)

        # Then: the label is normalized per layer and selects the strongest prefix candidate.
        self.assertEqual(label.teacher_name, TeacherName.ATTENTION)
        self.assertEqual(tuple(label.teacher_norm.shape), (2, 3))
        self.assertTrue(torch.allclose(label.teacher_norm.sum(dim=-1), torch.ones(2)))
        self.assertEqual(topk_keep_indices(label.teacher_norm, retention=1 / 3).tolist(), [[2], [2]])

    def test_oracle_cli_label_attention_writes_teacher_artifact(self) -> None:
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

            # When: the attention teacher label command runs.
            result = subprocess.run(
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
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: one teacher artifact is written.
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("wrote 1 attention label", result.stdout)
            self.assertEqual(len(list(label_dir.glob("*.pt"))), 1)

    def test_oracle_cli_label_attention_rejects_empty_records_dir(self) -> None:
        # Given: an empty oracle records directory.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            records = root / "empty"
            records.mkdir()
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"

            # When: the attention label command runs without input shards.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "label",
                    "--teacher",
                    "attention",
                    "--records",
                    str(records),
                    "--out",
                    str(root / "labels"),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: the command fails without pretending success.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("oracle records", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
