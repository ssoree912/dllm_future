from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


def _dataset(root: Path) -> Path:
    dataset = root / "gsm8k.jsonl"
    dataset.write_text(
        json.dumps({"unique_id": "s-1", "question": "What is 2 plus 3?", "answer": "5", "split": "train"}) + "\n"
    )
    return dataset


class OracleStoragePolicyTests(unittest.TestCase):
    def test_compact_is_default_and_drops_kv_but_keeps_labelable_fields(self) -> None:
        # Given/When: a synthetic record is built with the default config.
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record

        config = OracleDecodeConfig(layer_indices=(0, 1), max_decode_tokens=2)
        self.assertEqual(config.storage, "compact")
        record = build_synthetic_oracle_record(
            {"unique_id": "s-1", "question": "A B C", "answer": "D"}, index=0, config=config
        )

        # Then: heavy K/V are dropped, but every field a labeler reads is present.
        self.assertIsNone(record.key_states)
        self.assertIsNone(record.value_states)
        self.assertEqual(record.metadata["storage"], "compact")
        self.assertEqual(record.hidden_states.dim(), 3)
        self.assertEqual(record.attention.dim(), 4)
        self.assertEqual(record.logits_full.dim(), 2)

    def test_compact_record_round_trips_without_kv_keys_on_disk(self) -> None:
        # Given: a compact record saved to disk.
        from future_utility.oracle_records import load_oracle_record, save_oracle_record
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rec.pt"
            record = build_synthetic_oracle_record(
                {"unique_id": "s-1", "question": "A B C", "answer": "D"},
                index=0,
                config=OracleDecodeConfig(),
            )
            save_oracle_record(record, path)

            # Then: the persisted payload omits the K/V keys entirely.
            payload = torch.load(path, weights_only=False)
            self.assertNotIn("key_states", payload)
            self.assertNotIn("value_states", payload)

            # And: it reloads with K/V as None and a valid contract.
            reloaded = load_oracle_record(path)
            self.assertIsNone(reloaded.key_states)
            self.assertIsNone(reloaded.value_states)
            self.assertEqual(reloaded.sample_id, "s-1")

    def test_full_storage_persists_kv_with_valid_shapes(self) -> None:
        # Given/When: storage="full" is requested.
        from future_utility.oracle_records import load_oracle_record, save_oracle_record
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record

        config = OracleDecodeConfig(storage="full", layer_indices=(0, 1), hidden_dim=8, num_heads=2)
        record = build_synthetic_oracle_record(
            {"unique_id": "s-1", "question": "A B C", "answer": "D"}, index=0, config=config
        )

        # Then: K/V are present, rank-4, and layer/seq aligned.
        self.assertIsNotNone(record.key_states)
        self.assertIsNotNone(record.value_states)
        assert record.key_states is not None and record.value_states is not None
        self.assertEqual(record.key_states.dim(), 4)
        self.assertEqual(record.key_states.size(0), len(config.layer_indices))
        self.assertEqual(record.key_states.size(2), record.input_ids.numel())
        self.assertEqual(record.metadata["storage"], "full")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rec.pt"
            save_oracle_record(record, path)
            payload = torch.load(path, weights_only=False)
            self.assertIn("key_states", payload)
            self.assertIn("value_states", payload)
            self.assertIsNotNone(load_oracle_record(path).key_states)

    def test_compact_record_is_still_labelable_by_attention_teacher(self) -> None:
        # Given: a compact record (no K/V).
        from future_utility.label_attention import build_attention_label
        from future_utility.oracle_decode import OracleDecodeConfig, build_synthetic_oracle_record
        from future_utility.teachers import TeacherName

        record = build_synthetic_oracle_record(
            {"unique_id": "s-1", "question": "A B C", "answer": "D"},
            index=0,
            config=OracleDecodeConfig(layer_indices=(0, 1)),
        )

        # When/Then: the attention teacher labels it without needing saved K/V.
        artifact = build_attention_label(record)
        self.assertEqual(artifact.teacher_name, TeacherName.ATTENTION)
        self.assertFalse(artifact.uses_attention_at_inference)
        self.assertEqual(artifact.teacher_raw.size(0), len(record.layer_indices))

    def test_compact_payload_is_smaller_than_full(self) -> None:
        # Given: the same sample collected under compact vs full storage.
        from future_utility.oracle_decode import OracleDecodeConfig, collect_oracle_records

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = _dataset(root)
            base = dict(layer_indices=(0, 1, 2), hidden_dim=16, num_heads=4, max_decode_tokens=2)
            compact = collect_oracle_records(
                dataset_path=dataset,
                output_dir=root / "compact",
                config=OracleDecodeConfig(storage="compact", **base),
                limit=1,
            )
            full = collect_oracle_records(
                dataset_path=dataset,
                output_dir=root / "full",
                config=OracleDecodeConfig(storage="full", **base),
                limit=1,
            )

            # Then: dropping K/V makes the compact shard materially smaller.
            self.assertLess(os.path.getsize(compact[0]), os.path.getsize(full[0]))

    def test_cli_defaults_to_compact_and_debug_flag_opts_into_full(self) -> None:
        # Given: a tiny dataset and the oracle CLI.
        from future_utility.oracle_records import load_oracle_record

        repo = Path(__file__).resolve().parents[2]
        env = os.environ.copy()
        env["PYTHONPATH"] = "src"

        def _run(out: Path, *extra: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    sys.executable, "-m", "future_utility.oracle_cli", "collect-oracle",
                    "--dataset", str(dataset), "--limit", "1", "--out", str(out), *extra,
                ],
                cwd=repo, env=env, check=False, capture_output=True, text=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = _dataset(root)

            default = _run(root / "default")
            self.assertEqual(default.returncode, 0, default.stderr)
            self.assertNotIn("warning:", default.stderr)
            record = load_oracle_record(next((root / "default").glob("*.pt")))
            self.assertIsNone(record.key_states)
            self.assertEqual(record.metadata["storage"], "compact")

            debug = _run(root / "debug", "--debug-save-activations")
            self.assertEqual(debug.returncode, 0, debug.stderr)
            self.assertIn("warning:", debug.stderr)
            full_record = load_oracle_record(next((root / "debug").glob("*.pt")))
            self.assertIsNotNone(full_record.key_states)
            self.assertEqual(full_record.metadata["storage"], "full")


if __name__ == "__main__":
    unittest.main()
