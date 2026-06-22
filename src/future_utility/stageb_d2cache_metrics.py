from __future__ import annotations

import json
from pathlib import Path
from typing import TypeAlias

from .records import JsonValue, RecordSchemaError

D2CacheMetricValue: TypeAlias = JsonValue
D2CacheNestedMetrics: TypeAlias = dict[str, JsonValue | dict[str, JsonValue]]
D2CachePayload: TypeAlias = dict[str, JsonValue | D2CacheNestedMetrics]
BYTES_PER_GIB: float = 1024.0**3


def load_d2cache_metric_row(path: str | Path) -> dict[str, D2CacheMetricValue]:
    payload = _load_payload(Path(path))
    latency = _float_field(payload, "latency")
    return {
        "policy": "d2cache-official",
        "execution_status": "external_results_json",
        "accuracy": _accuracy(payload),
        "throughput": _float_field(payload, "throughput"),
        "tokens_per_step": _float_field(payload, "tps"),
        "full_throughput": _float_field(payload, "full_throughput"),
        "full_tokens_per_step": _float_field(payload, "full_tps"),
        "mean_latency_seconds": latency,
        "total_time_seconds": _float_field(payload, "total_time"),
        "avg_input_length": _float_field(payload, "input_length"),
        "mean_cuda_peak_memory_bytes": _float_field(payload, "peak_memory_allocated_GB")
        * BYTES_PER_GIB,
    }


def _load_payload(path: Path) -> D2CachePayload:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise RecordSchemaError("d2cache results", "JSON mapping", type(raw).__name__)
    return raw


def _float_field(payload: D2CachePayload, key: str) -> float:
    value = payload.get(key, 0.0)
    if isinstance(value, bool) or isinstance(value, str) or isinstance(value, dict):
        raise RecordSchemaError(key, "numeric d2Cache metric", type(value).__name__)
    return float(value)


def _accuracy(payload: D2CachePayload) -> float:
    results = payload.get("results", {})
    if not isinstance(results, dict):
        return 0.0
    for task_metrics in results.values():
        if not isinstance(task_metrics, dict):
            continue
        for key in ("exact_match", "acc", "math_verify", "pass@1"):
            value = task_metrics.get(key)
            if (
                isinstance(value, bool)
                or isinstance(value, str)
                or isinstance(value, dict)
                or value is None
            ):
                continue
            return float(value)
    return 0.0
