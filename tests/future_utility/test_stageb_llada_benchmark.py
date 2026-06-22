from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch


class StageBLLaDABenchmarkTests(unittest.TestCase):
    def test_blocked_doctor_writes_benchmark_artifact_without_loading_model(self) -> None:
        # Given: the real LLaDA doctor blocks the run before model loading.
        from future_utility.llada_env import LLaDADoctorReport
        from future_utility.stageb_llada_benchmark import benchmark_stageb_llada
        from future_utility.stageb_llada_benchmark_types import StageBLLaDABenchmarkConfig

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            out = root / "llada_benchmark.json"
            config = StageBLLaDABenchmarkConfig(
                dataset_path=root / "missing.jsonl",
                out=out,
                model_path=root / "missing-model",
                model_name="LLaDA-8B-Base",
                policies=("origin", "dllm-cache-local", "d2cache-local"),
                device="cuda:0",
                dtype="bfloat16",
                attention_impl="eager",
                limit=1,
                max_new_tokens=16,
                block_length=8,
            )
            doctor = LLaDADoctorReport(
                status="blocked",
                blockers=("model cache missing",),
                cuda_available=True,
                cuda_device_count=1,
                cuda_device_names=("GPU",),
                torch_version="test",
                torch_cuda_version="test",
                nvidia_smi_status="ok",
                python_executable="python",
                model_cache=str(config.model_path),
                model_cache_exists=False,
                safetensor_shards=0,
                train_data="train.jsonl",
                train_data_exists=True,
                test_data="test.jsonl",
                test_data_exists=True,
            )

            # When: the benchmark is invoked.
            with patch("future_utility.stageb_llada_benchmark.inspect_llada_environment", return_value=doctor):
                payload = benchmark_stageb_llada(config)

            # Then: a structured blocker is persisted instead of touching model runtime.
            written = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "blocked_by_doctor")
            self.assertEqual(written["doctor_status"], "blocked")

    def test_report_marks_missing_d2cache_result_as_not_run_and_eviction_disabled(self) -> None:
        # Given: one real origin result and a requested d2Cache policy with no sample result.
        from future_utility.stageb_llada_benchmark_report import build_stageb_llada_report
        from future_utility.stageb_llada_benchmark_types import (
            StageBLLaDABenchmarkConfig,
            StageBLLaDASampleResult,
        )

        config = StageBLLaDABenchmarkConfig(
            dataset_path=Path("gsm8k.jsonl"),
            out=Path("out.json"),
            model_path=Path("model"),
            model_name="LLaDA-8B-Base",
            policies=("origin", "d2cache-local"),
            device="cuda:0",
            dtype="bfloat16",
            attention_impl="sdpa",
            limit=1,
            max_new_tokens=16,
            block_length=8,
        )
        result = StageBLLaDASampleResult(
            sample_id="sample-0",
            policy="origin",
            prediction="#### 4",
            target="4",
            strict_exact_match=True,
            flexible_exact_match=True,
            latency_seconds=2.0,
            generated_tokens=16,
            tokens_per_second=8.0,
            cuda_peak_memory_bytes=1024,
            execution_status="real_generate",
            input_tokens=12,
            decoding_steps=8,
            transferred_tokens=16,
        )

        # When: the report is built.
        report = build_stageb_llada_report(config=config, samples=(), results=(result,))

        # Then: d2Cache-style performance columns are present without enabling eviction.
        rows = {str(row["policy"]): row for row in report["policies"]}
        self.assertEqual(rows["origin"]["execution_status"], "real_generate")
        self.assertEqual(rows["origin"]["accuracy"], 1.0)
        self.assertEqual(rows["origin"]["exact_match"], 1.0)
        self.assertEqual(rows["origin"]["throughput"], 8.0)
        self.assertEqual(rows["origin"]["tps"], 2.0)
        self.assertEqual(rows["origin"]["full_throughput"], 8.0)
        self.assertEqual(rows["origin"]["full_tps"], 2.0)
        self.assertEqual(rows["origin"]["latency"], 2.0)
        self.assertEqual(rows["origin"]["total_time"], 2.0)
        self.assertEqual(rows["origin"]["input_length"], 12.0)
        self.assertAlmostEqual(float(rows["origin"]["peak_memory_allocated_GB"]), 1024 / (1024.0**3))
        self.assertEqual(rows["d2cache-local"]["execution_status"], "not_run")
        self.assertEqual(rows["d2cache-local"]["throughput"], 0.0)
        self.assertEqual(rows["d2cache-local"]["tps"], 0.0)
        self.assertEqual(report["eviction_enabled"], False)

    def test_d2cache_local_routes_to_real_cache_class(self) -> None:
        # Given: the d2Cache benchmark policy is selected.
        from future_utility.stageb_llada_benchmark import _cache_cls
        from future_utility.stageb_llada_benchmark_types import StageBLLaDABenchmarkConfig
        from src.cache import d2Cache

        config = StageBLLaDABenchmarkConfig(
            dataset_path=Path("gsm8k.jsonl"),
            out=Path("out.json"),
            model_path=Path("model"),
            model_name="LLaDA-8B-Base",
            policies=("d2cache-local",),
            device="cuda:0",
            dtype="bfloat16",
            attention_impl="eager",
            limit=1,
            max_new_tokens=16,
            block_length=16,
        )

        # When: the policy is resolved for generation.
        cache_factory = _cache_cls("d2cache-local", config, mask_token_id=126336)

        # Then: it builds the actual d2Cache executor instead of a scheduler placeholder.
        cache = cache_factory(type("Config", (), {"num_attention_heads": 2, "num_key_value_heads": 2})())
        self.assertIsInstance(cache, d2Cache)

    def test_policy_parser_rejects_unknown_policy(self) -> None:
        # Given / When / Then: unsupported policy names fail before a run starts.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_llada_benchmark import parse_stageb_llada_policies

        with self.assertRaises(RecordSchemaError):
            parse_stageb_llada_policies(("origin", "unknown-cache"))

    def test_policy_parser_accepts_runtime_refresh_value_online(self) -> None:
        # Given / When: the runtime online proxy policy is requested from the benchmark CLI.
        from future_utility.stageb_llada_benchmark import parse_stageb_llada_policies

        policies = parse_stageb_llada_policies(("origin", "refresh-value-online"))

        # Then: the policy can be routed to a real generate cache implementation.
        self.assertEqual(policies, ("origin", "refresh-value-online"))

    def test_d2cache_local_requires_eager_attention(self) -> None:
        # Given: d2Cache is requested with an attention backend that cannot return weights.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_llada_benchmark import benchmark_stageb_llada
        from future_utility.stageb_llada_benchmark_types import StageBLLaDABenchmarkConfig

        config = StageBLLaDABenchmarkConfig(
            dataset_path=Path("gsm8k.jsonl"),
            out=Path("out.json"),
            model_path=Path("model"),
            model_name="LLaDA-8B-Base",
            policies=("d2cache-local",),
            device="cuda:0",
            dtype="bfloat16",
            attention_impl="sdpa",
            limit=1,
            max_new_tokens=16,
            block_length=16,
        )

        # When / Then: the benchmark rejects the run before model loading.
        with self.assertRaises(RecordSchemaError):
            benchmark_stageb_llada(config)

    def test_runtime_refresh_value_cache_selects_active_block_and_budget(self) -> None:
        # Given: a decode frame with one active block position and stale decoded context.
        import torch
        from future_utility.runtime_refresh_cache import RuntimeRefreshValueCache
        from src.cache.base import CacheState
        from src.frame import Frame

        @dataclass(frozen=True, slots=True)
        class Config:
            num_attention_heads: int = 2
            num_key_value_heads: int = 2

        cache = RuntimeRefreshValueCache(
            Config(),
            budget=2,
            full_refresh_period=16,
            mask_token_id=126336,
        )
        cache.state = CacheState.DECODE
        cache.active_seq_mask = torch.tensor([True])
        frame = Frame(
            prompts=torch.tensor([[1, 2]]),
            generated_tokens=torch.tensor([[10, 11, 126336, 13, 14]]),
            confidence=torch.tensor([[0.9, 0.2, -torch.inf, 0.1, 0.8]]),
            steps=torch.tensor([[0, 1, -1, 3, 4]]),
        )
        block_mask = torch.tensor([[False, False, True, False, False]])

        # When: a runtime refresh decision is made before model forward.
        cache.on_step_start(block_mask, frame)
        selected = cache.selected_response_offsets

        # Then: the active query is forced fresh and budgeted context positions are added.
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertIn(2, selected[0].tolist())
        self.assertEqual(selected.size(1), 3)


if __name__ == "__main__":
    unittest.main()
