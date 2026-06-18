from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class FutureUtilityOracleDecodeTests(unittest.TestCase):
    def test_collect_oracle_records_writes_candidate_aligned_shard(self) -> None:
        # Given: a tiny GSM8K-like JSONL file.
        from future_utility.oracle_decode import OracleDecodeConfig, collect_oracle_records
        from future_utility.oracle_records import load_oracle_record

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "gsm8k.jsonl"
            dataset.write_text(
                json.dumps(
                    {
                        "unique_id": "gsm8k-train-1",
                        "question": "What is 2 plus 3?",
                        "answer": "5",
                        "split": "train",
                    }
                )
                + "\n"
            )

            # When: the deterministic oracle collector writes one shard.
            written = collect_oracle_records(
                dataset_path=dataset,
                output_dir=root / "oracle",
                config=OracleDecodeConfig(max_decode_tokens=2, layer_indices=(0, 1)),
                limit=1,
            )

            # Then: the shard has non-empty candidates and full-context oracle tensors.
            self.assertEqual(len(written), 1)
            record = load_oracle_record(written[0])
            self.assertEqual(record.sample_id, "gsm8k-train-1")
            self.assertGreater(record.candidate_indices.numel(), 0)
            self.assertGreater(record.decode_indices.numel(), 0)
            self.assertEqual(tuple(record.hidden_states.shape[:2]), (2, record.candidate_indices.numel()))
            self.assertEqual(record.attention.size(0), 2)
            self.assertEqual(record.logits_full.size(0), record.decode_indices.numel())
            self.assertEqual(record.metadata["full_kv_oracle"], True)
            self.assertEqual(record.metadata["model_path"], "synthetic://full-kv-oracle")
            self.assertIn('"max_decode_tokens": 2', str(record.metadata["generation_config_json"]))

    def test_oracle_cli_collect_oracle_writes_inspectable_record(self) -> None:
        # Given: a JSONL dataset path and output directory.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "gsm8k.jsonl"
            out_dir = root / "records"
            dataset.write_text(
                json.dumps({"unique_id": "sample-1", "question": "A B C", "answer": "D"})
                + "\n"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"

            # When: the oracle CLI collects one record.
            result = subprocess.run(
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
                    str(out_dir),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: the command exits successfully and reports the written shard.
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("wrote 1 oracle record", result.stdout)
            self.assertEqual(len(list(out_dir.glob("*.pt"))), 1)

    def test_oracle_cli_missing_dataset_fails_without_traceback(self) -> None:
        # Given: a missing JSONL dataset path.
        with tempfile.TemporaryDirectory() as tmp_dir:
            env = os.environ.copy()
            env["PYTHONPATH"] = "src"

            # When: the oracle CLI is run against the missing path.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.oracle_cli",
                    "collect-oracle",
                    "--dataset",
                    str(Path(tmp_dir) / "missing.jsonl"),
                    "--limit",
                    "1",
                    "--out",
                    str(Path(tmp_dir) / "records"),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: the CLI reports a concise input error.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("dataset not found", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_collect_oracle_records_stores_sampling_metadata(self) -> None:
        # Given: a JSONL file with easy and hard GSM8K-style rows.
        from future_utility.oracle_decode import OracleDecodeConfig, collect_oracle_records
        from future_utility.oracle_records import load_oracle_record

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "gsm8k.jsonl"
            dataset.write_text(
                json.dumps({"unique_id": "easy", "question": "short", "answer": "plain"})
                + "\n"
                + json.dumps(
                    {
                        "unique_id": "hard",
                        "question": " ".join(["long"] * 80),
                        "answer": "<<1+1=2>> <<2+2=4>> <<3+3=6>> <<4+4=8>> <<5+5=10>> <<6+6=12>>",
                    }
                )
                + "\n"
            )

            # When: oracle records are collected with balanced sampling.
            written = collect_oracle_records(
                dataset_path=dataset,
                output_dir=root / "oracle",
                config=OracleDecodeConfig(sampling_strategy="balanced", sampling_seed=11),
                limit=2,
            )

            # Then: each oracle record preserves the derived sampling labels.
            records = [load_oracle_record(path) for path in written]
            strata = {str(record.metadata["stratum_key"]) for record in records}
            self.assertEqual(len(records), 2)
            self.assertEqual({str(record.metadata["sampling_strategy"]) for record in records}, {"balanced"})
            self.assertGreaterEqual(len(strata), 2)


if __name__ == "__main__":
    unittest.main()
