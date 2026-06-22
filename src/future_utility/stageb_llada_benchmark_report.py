from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

from .dataset_sampling import SampledJsonlRow
from .records import JsonValue
from .stageb_d2cache_metrics import load_d2cache_metric_row
from .stageb_llada_benchmark_types import StageBLLaDABenchmarkConfig, StageBLLaDASampleResult
from .stageb_refresh_scheduler import StageBRefreshSchedulerConfig, run_refresh_scheduler_from_path

BenchmarkJsonValue: TypeAlias = JsonValue | list[dict[str, JsonValue]]


def build_stageb_llada_report(
    *,
    config: StageBLLaDABenchmarkConfig,
    samples: Sequence[SampledJsonlRow],
    results: Sequence[StageBLLaDASampleResult],
) -> dict[str, BenchmarkJsonValue]:
    return {
        "stage": "B",
        "status": "available",
        "dataset": str(config.dataset_path),
        "model_name": config.model_name,
        "samples": len(samples),
        "max_new_tokens": config.max_new_tokens,
        "block_length": config.block_length,
        "policies": [_summary_row(policy, results) for policy in config.policies],
        "sample_predictions": [item.to_jsonable() for item in results],
        "scheduler_only_policies": scheduler_rows(config),
        "external_baseline_metrics": external_rows(config),
        "eviction_enabled": False,
    }


def scheduler_rows(config: StageBLLaDABenchmarkConfig) -> list[dict[str, JsonValue]]:
    if config.trace is None:
        return []
    rows: list[dict[str, JsonValue]] = []
    for policy in config.policies:
        if policy == "origin":
            continue
        out = config.out.parent / f"{policy}-scheduler.json"
        report = run_refresh_scheduler_from_path(
            config.trace,
            StageBRefreshSchedulerConfig(policy=_scheduler_policy(policy), budget=config.budget, period=config.period),
            out,
        )
        metrics = report.policy_metrics
        rows.append(
            {
                "policy": policy,
                "execution_status": "scheduler_only",
                "decision_count": report.decision_count,
                "candidate_refresh_total": int(metrics.get("candidate_refresh_total", 0)),
                "total_refresh_total": int(metrics.get("total_refresh_total", 0)),
                "negative_reuse_count": int(metrics.get("negative_reuse_count", 0)),
            }
        )
    return rows


def write_stageb_llada_report(path: Path, payload: dict[str, BenchmarkJsonValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def external_rows(config: StageBLLaDABenchmarkConfig) -> list[dict[str, JsonValue]]:
    if config.d2cache_results is None:
        return []
    return [load_d2cache_metric_row(config.d2cache_results)]


def _summary_row(policy: str, results: Sequence[StageBLLaDASampleResult]) -> dict[str, JsonValue]:
    selected = [item for item in results if item.policy == policy]
    if not selected:
        return {
            "policy": policy,
            "execution_status": "scheduler_only" if policy == "d2cache-local" else "not_run",
            "accuracy": 0.0,
            "exact_match": 0.0,
            "strict_exact_match": 0.0,
            "flexible_exact_match": 0.0,
            "mean_latency_seconds": 0.0,
            "latency": 0.0,
            "total_time": 0.0,
            "tokens_per_second": 0.0,
            "throughput": 0.0,
            "tps": 0.0,
            "tokens_per_step": 0.0,
            "full_throughput": 0.0,
            "full_tps": 0.0,
            "full_tokens_per_step": 0.0,
            "input_length": 0.0,
            "mean_cuda_peak_memory_bytes": 0.0,
            "peak_memory_allocated_GB": 0.0,
        }
    latency = sum(item.latency_seconds for item in selected) / len(selected)
    strict_exact_match = sum(item.strict_exact_match for item in selected) / len(selected)
    flexible_exact_match = sum(item.flexible_exact_match for item in selected) / len(selected)
    throughput = sum(item.tokens_per_second for item in selected) / len(selected)
    tps = sum(_tokens_per_step(item) for item in selected) / len(selected)
    full_throughput = sum(_full_throughput(item) for item in selected) / len(selected)
    full_tps = sum(_full_tokens_per_step(item) for item in selected) / len(selected)
    mean_memory_bytes = sum(item.cuda_peak_memory_bytes for item in selected) / len(selected)
    return {
        "policy": policy,
        "execution_status": "real_generate",
        "accuracy": flexible_exact_match,
        "exact_match": flexible_exact_match,
        "strict_exact_match": strict_exact_match,
        "flexible_exact_match": flexible_exact_match,
        "mean_latency_seconds": latency,
        "latency": latency,
        "total_time": sum(item.latency_seconds for item in selected),
        "tokens_per_second": throughput,
        "throughput": throughput,
        "tps": tps,
        "tokens_per_step": tps,
        "full_throughput": full_throughput,
        "full_tps": full_tps,
        "full_tokens_per_step": full_tps,
        "input_length": sum(item.input_tokens for item in selected) / len(selected),
        "mean_cuda_peak_memory_bytes": mean_memory_bytes,
        "peak_memory_allocated_GB": mean_memory_bytes / (1024.0**3),
    }


def _tokens_per_step(item: StageBLLaDASampleResult) -> float:
    return item.generated_tokens / max(item.decoding_steps, 1)


def _full_throughput(item: StageBLLaDASampleResult) -> float:
    return item.transferred_tokens / max(item.latency_seconds, 1e-9)


def _full_tokens_per_step(item: StageBLLaDASampleResult) -> float:
    delta_steps = item.decoding_steps if item.decoding_steps > 0 else item.generated_tokens
    return item.transferred_tokens / max(delta_steps, 1)


def _scheduler_policy(policy: str) -> str:
    match policy:
        case "refresh-value-online":
            return "online-proxy"
        case _:
            return policy
