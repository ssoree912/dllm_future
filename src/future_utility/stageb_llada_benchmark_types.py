from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from .records import JsonValue

StageBLLaDAPolicy = Literal["origin", "dllm-cache-local", "d2cache-local", "refresh-value-online"]
BenchmarkJsonValue: TypeAlias = JsonValue | list[dict[str, JsonValue]]


@dataclass(frozen=True, slots=True)
class StageBLLaDABenchmarkConfig:
    dataset_path: Path
    out: Path
    model_path: Path
    model_name: str
    policies: tuple[StageBLLaDAPolicy, ...]
    device: str
    dtype: str
    attention_impl: str
    limit: int
    max_new_tokens: int
    block_length: int
    trace: Path | None = None
    d2cache_results: Path | None = None
    budget: int = 4
    period: int = 16


@dataclass(frozen=True, slots=True)
class StageBLLaDASampleResult:
    sample_id: str
    policy: str
    prediction: str
    target: str
    strict_exact_match: bool
    flexible_exact_match: bool
    latency_seconds: float
    generated_tokens: int
    tokens_per_second: float
    cuda_peak_memory_bytes: int
    execution_status: str
    input_tokens: int = 0
    decoding_steps: int = 0
    transferred_tokens: int = 0

    def to_jsonable(self) -> dict[str, JsonValue]:
        return {
            "sample_id": self.sample_id,
            "policy": self.policy,
            "prediction": self.prediction,
            "target": self.target,
            "strict_exact_match": self.strict_exact_match,
            "flexible_exact_match": self.flexible_exact_match,
            "latency_seconds": self.latency_seconds,
            "generated_tokens": self.generated_tokens,
            "tokens_per_second": self.tokens_per_second,
            "cuda_peak_memory_bytes": self.cuda_peak_memory_bytes,
            "execution_status": self.execution_status,
            "input_tokens": self.input_tokens,
            "decoding_steps": self.decoding_steps,
            "transferred_tokens": self.transferred_tokens,
        }
