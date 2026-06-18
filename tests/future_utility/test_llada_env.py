from __future__ import annotations

import unittest
from pathlib import Path


class LLaDAEnvironmentTests(unittest.TestCase):
    def test_doctor_reports_cuda_status_without_requiring_gpu(self) -> None:
        # Given: the default local model and GSM8K paths.
        from future_utility.llada_env import LLaDADoctorConfig, inspect_llada_environment

        config = LLaDADoctorConfig(
            model_cache=Path("../.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base"),
            train_data=Path("../data/gsm8k/train.jsonl"),
            test_data=Path("../data/gsm8k/test.jsonl"),
        )

        # When: the doctor probes the environment.
        report = inspect_llada_environment(config)

        # Then: it returns structured status instead of raising on missing CUDA.
        self.assertIn(report.status, {"ready", "blocked"})
        self.assertEqual(report.model_cache_exists, True)
        self.assertEqual(report.train_data_exists, True)
        self.assertEqual(report.test_data_exists, True)
        self.assertIsInstance(report.cuda_available, bool)
        self.assertGreaterEqual(report.safetensor_shards, 1)
        self.assertIn("torch_version", report.to_jsonable())

    def test_doctor_reports_missing_cache_as_blocked(self) -> None:
        # Given: a missing model cache path.
        from future_utility.llada_env import LLaDADoctorConfig, inspect_llada_environment

        config = LLaDADoctorConfig(
            model_cache=Path("/tmp/future-utility-missing-llada-cache"),
            train_data=Path("../data/gsm8k/train.jsonl"),
            test_data=Path("../data/gsm8k/test.jsonl"),
        )

        # When: the doctor probes the environment.
        report = inspect_llada_environment(config)

        # Then: missing cache is reported as a blocker without a traceback.
        self.assertEqual(report.status, "blocked")
        self.assertEqual(report.model_cache_exists, False)
        self.assertIn("model cache missing", report.blockers)


if __name__ == "__main__":
    unittest.main()
