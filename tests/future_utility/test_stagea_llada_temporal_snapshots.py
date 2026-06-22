from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from tests.future_utility.stagea_cli_llada_fakes import (
    fake_generate_with_temporal_attention,
    run_fake_llada_collect,
)


class StageALLaDATemporalSnapshotTests(unittest.TestCase):
    def test_multi_block_attention_payload_uses_block_temporal_snapshots(self) -> None:
        # Given: a fake two-block LLaDA rollout whose attention weights encode decode step.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_path = root / "data.jsonl"
            out_dir = root / "trace"
            dataset_path.write_text('{"question":"Q?","answer":"unused"}\n', encoding="utf-8")

            # When: collection writes per-block Stage-A trace artifacts.
            result = run_fake_llada_collect(root, dataset_path, out_dir, fake_generate_with_temporal_attention)

            # Then: each block uses the decision and horizon snapshots from that block's own time span.
            self.assertEqual(result.returncode, 0, result.stdout)
            paths = sorted(out_dir.glob("*.pt"))
            self.assertEqual(len(paths), 2)
            first = torch.load(paths[0], map_location="cpu", weights_only=True)
            second = torch.load(paths[1], map_location="cpu", weights_only=True)
            self.assertEqual(float(first["decision_attention_weights"][0, 0, 0]), 0.0)
            self.assertEqual(float(first["horizon_attention_weights"][0, 0, 0]), 7.0)
            self.assertEqual(float(second["decision_attention_weights"][0, 0, 0]), 8.0)
            self.assertEqual(float(second["horizon_attention_weights"][0, 0, 0]), 15.0)


if __name__ == "__main__":
    unittest.main()
