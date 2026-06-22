from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


class StageBD2CacheMetricsTests(unittest.TestCase):
    def test_d2cache_results_json_maps_to_common_metric_row(self) -> None:
        # Given: d2Cache's eval.py results.json fields.
        from future_utility.stageb_d2cache_metrics import load_d2cache_metric_row

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "results.json"
            path.write_text(
                json.dumps(
                    {
                        "results": {"gsm8k": {"exact_match": 0.42}},
                        "throughput": 123.4,
                        "tps": 8.0,
                        "full_throughput": 150.0,
                        "full_tps": 10.0,
                        "latency": 3.5,
                        "total_time": 35.0,
                        "input_length": 96.0,
                        "peak_memory_allocated_GB": 16.25,
                    }
                ),
                encoding="utf-8",
            )

            # When: the official result is normalized for our comparison table.
            row = load_d2cache_metric_row(path)

            # Then: speed, quality, and memory fields are available under our schema.
            self.assertEqual(row["policy"], "d2cache-official")
            self.assertEqual(row["execution_status"], "external_results_json")
            self.assertEqual(row["accuracy"], 0.42)
            self.assertEqual(row["throughput"], 123.4)
            self.assertEqual(row["tokens_per_step"], 8.0)
            self.assertEqual(row["mean_latency_seconds"], 3.5)
            self.assertEqual(row["mean_cuda_peak_memory_bytes"], 17448304640.0)


if __name__ == "__main__":
    unittest.main()
