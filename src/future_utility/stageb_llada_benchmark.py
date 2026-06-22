from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import assert_never

import torch

from src.frame import FrameDelta
from src.generation import decode_final_frame, generate

from .dataset_sampling import SampledJsonlRow, read_jsonl_rows
from .generation_metrics import score_prediction
from .llada_env import LLaDADoctorConfig, inspect_llada_environment
from .records import JsonValue, RecordSchemaError
from .runtime_refresh_cache import RuntimeRefreshValueCache
from .stageb_llada_benchmark_report import build_stageb_llada_report, write_stageb_llada_report
from .stageb_llada_benchmark_types import (
    BenchmarkJsonValue,
    StageBLLaDABenchmarkConfig,
    StageBLLaDAPolicy,
    StageBLLaDASampleResult,
)
from .stagea_llada_trace import _load_llada_runtime

STOP_WORDS: tuple[str, ...] = ("Question:", "</s>", "<|im_end|>")
IMPLEMENTED_REAL_POLICIES: frozenset[StageBLLaDAPolicy] = frozenset(
    {"origin", "dllm-cache-local", "d2cache-local", "refresh-value-online"}
)


def benchmark_stageb_llada(config: StageBLLaDABenchmarkConfig) -> dict[str, BenchmarkJsonValue]:
    _validate_config(config)
    has_real_policy = _has_real_policy(config.policies)
    if has_real_policy:
        doctor = inspect_llada_environment(LLaDADoctorConfig(model_cache=config.model_path))
        if doctor.status != "ready":
            payload: dict[str, BenchmarkJsonValue] = {
                "stage": "B",
                "status": "blocked_by_doctor",
                "doctor_status": doctor.status,
            }
            write_stageb_llada_report(config.out, payload)
            return payload

    samples = tuple(read_jsonl_rows(config.dataset_path))[: config.limit]
    results: list[StageBLLaDASampleResult] = []
    if has_real_policy:
        model_args = _model_args(config)
        model, tokenizer = _load_llada_runtime(model_args)
        for policy in config.policies:
            if policy not in IMPLEMENTED_REAL_POLICIES:
                continue
            for sample in samples:
                results.append(
                    _run_one_sample(
                        policy=policy,
                        sample=sample,
                        model=model,
                        tokenizer=tokenizer,
                        config=config,
                    )
                )

    report = build_stageb_llada_report(config=config, samples=samples, results=tuple(results))
    write_stageb_llada_report(config.out, report)
    return report


def _has_real_policy(policies: Sequence[StageBLLaDAPolicy]) -> bool:
    return any(policy in IMPLEMENTED_REAL_POLICIES for policy in policies)


def parse_stageb_llada_policies(raw_policies: Sequence[str]) -> tuple[StageBLLaDAPolicy, ...]:
    parsed: list[StageBLLaDAPolicy] = []
    for policy in raw_policies:
        match policy:
            case "origin" | "dllm-cache-local" | "d2cache-local" | "refresh-value-online":
                parsed.append(policy)
            case _:
                raise RecordSchemaError(
                    "policies",
                    "origin|dllm-cache-local|d2cache-local|refresh-value-online",
                    policy,
                )
    return tuple(parsed)


def _validate_config(config: StageBLLaDABenchmarkConfig) -> None:
    if config.limit <= 0:
        raise RecordSchemaError("limit", "> 0", str(config.limit))
    if config.max_new_tokens <= 0:
        raise RecordSchemaError("max_new_tokens", "> 0", str(config.max_new_tokens))
    if config.block_length <= 0:
        raise RecordSchemaError("block_length", "> 0", str(config.block_length))
    if not config.policies:
        raise RecordSchemaError("policies", "at least one policy", "empty")
    for policy in config.policies:
        match policy:
            case "origin" | "dllm-cache-local" | "d2cache-local" | "refresh-value-online":
                continue
            case unreachable:
                assert_never(unreachable)
    if "d2cache-local" in config.policies and config.attention_impl != "eager":
        raise RecordSchemaError(
            "attention_impl",
            'eager when policy includes d2cache-local',
            config.attention_impl,
        )


def _run_one_sample(
    *,
    policy: StageBLLaDAPolicy,
    sample: SampledJsonlRow,
    model,
    tokenizer,
    config: StageBLLaDABenchmarkConfig,
) -> StageBLLaDASampleResult:
    prompt = f"Question: {_string_field(sample.row, 'question')}\nAnswer:"
    target = _string_field(sample.row, "answer")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=model.device)
    cache_cls = _cache_cls(policy, config, mask_token_id=int(tokenizer.mask_token_id))
    _reset_cuda_peak(model.device)
    start = perf_counter()
    with torch.no_grad():
        decode_record = generate(
            model,
            input_ids=input_ids,
            strategy="vanilla",
            attention_mask=attention_mask,
            max_new_tokens=config.max_new_tokens,
            block_length=config.block_length,
            num_transfer_tokens=1,
            temperature=0.0,
            mask_token_id=tokenizer.mask_token_id,
            eos_token_id=tokenizer.eos_token_id,
            stop_until_eos=False,
            cache_cls=cache_cls,
            output_attentions=(policy == "d2cache-local"),
            ignore_unknown_args="ignore",
        )
    latency = perf_counter() - start
    final_frame = decode_record[-1].as_batch()
    prediction = decode_final_frame(
        tokenizer,
        final_frame[0],
        stop_words=list(STOP_WORDS),
        skip_special_tokens=True,
    )
    if not isinstance(prediction, str):
        raise RecordSchemaError("prediction", "str", type(prediction).__name__)
    score = score_prediction(prediction=prediction, target=target)
    generated_tokens = int(final_frame.generated_tokens.numel())
    decoding_steps = _decoding_steps(final_frame.steps)
    transferred_tokens = _transferred_token_count(decode_record.deltas)
    return StageBLLaDASampleResult(
        sample_id=_sample_id(sample),
        policy=policy,
        prediction=prediction,
        target=score.target,
        strict_exact_match=score.strict_exact_match,
        flexible_exact_match=score.flexible_exact_match,
        latency_seconds=latency,
        generated_tokens=generated_tokens,
        tokens_per_second=generated_tokens / max(latency, 1e-9),
        cuda_peak_memory_bytes=_cuda_peak(model.device),
        execution_status="real_generate",
        input_tokens=len(prompt_ids),
        decoding_steps=decoding_steps,
        transferred_tokens=transferred_tokens,
    )


def _cache_cls(
    policy: StageBLLaDAPolicy,
    config: StageBLLaDABenchmarkConfig,
    *,
    mask_token_id: int,
):
    match policy:
        case "origin":
            return None
        case "dllm-cache-local":
            from src.cache import dLLMCache

            return dLLMCache
        case "refresh-value-online":
            return lambda model_config: RuntimeRefreshValueCache(
                model_config,
                budget=config.budget,
                full_refresh_period=config.period,
                mask_token_id=mask_token_id,
            )
        case "d2cache-local":
            from src.cache import d2Cache

            return lambda model_config: d2Cache(
                model_config,
                rollout_p=0.1,
                current_k=32,
                sigma=10.0,
                inflate_w=4,
                mask_token_id=mask_token_id,
            )
        case unreachable:
            assert_never(unreachable)


def _model_args(config: StageBLLaDABenchmarkConfig):
    @dataclass(frozen=True, slots=True)
    class ModelArgs:
        model_path: str
        model_name: str
        device: str
        dtype: str
        attention_impl: str

    return ModelArgs(
        model_path=str(config.model_path),
        model_name=config.model_name,
        device=config.device,
        dtype=config.dtype,
        attention_impl=config.attention_impl,
    )


def _reset_cuda_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _cuda_peak(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    return int(torch.cuda.max_memory_allocated(device))


def _decoding_steps(steps: torch.Tensor) -> int:
    if steps.numel() == 0:
        return 0
    return max(int(steps.max().detach().cpu().item()) + 1, 0)


def _transferred_token_count(deltas: Sequence[FrameDelta]) -> int:
    total = 0
    for delta in deltas:
        transfer_index = delta.transfer_index
        if isinstance(transfer_index, tuple):
            total += sum(int(index.numel()) for index in transfer_index)
        else:
            total += int(transfer_index.numel())
    return total


def _sample_id(sample: SampledJsonlRow) -> str:
    raw = sample.row.get("unique_id", sample.row.get("id", f"sample-{sample.source_index:06d}"))
    return str(raw).replace("/", "_")


def _string_field(sample: Mapping[str, JsonValue], key: str) -> str:
    value = sample.get(key, "")
    return value if isinstance(value, str) else str(value)
