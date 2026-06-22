from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import assert_never

import torch

from .records import JsonValue, RecordSchemaError
from .stagea_trace import BlockSpan
from .stageb_refresh_contracts import StageBMixedCacheState
from .stageb_refresh_positions import StageBRefreshCandidatePosition


class StageBRefreshPolicy(str, Enum):
    DENSE = "dense"
    PERIODIC = "periodic"
    RANDOM = "random"
    DLLM_CACHE_LOCAL = "dllm-cache-local"
    D2CACHE_LOCAL = "d2cache-local"
    DRIFT_ONLY = "drift-only"
    ATTENTION_ONLY = "attention-only"
    STUDENT = "student"


@dataclass(frozen=True, slots=True)
class StageBPolicyContext:
    prompt_len: int
    block_length: int
    seed: int
    num_layers: int
    trace_hash: str
    input_ids: torch.Tensor


@dataclass(frozen=True, slots=True)
class StageBPolicyStateRequest:
    policy: StageBRefreshPolicy
    candidates: tuple[StageBRefreshCandidatePosition, ...]
    context: StageBPolicyContext
    span: BlockSpan


def parse_refresh_policies(policies: tuple[str, ...]) -> tuple[StageBRefreshPolicy, ...]:
    if not policies:
        raise RecordSchemaError("policies", "at least one policy", "empty")
    parsed: list[StageBRefreshPolicy] = []
    for policy in policies:
        try:
            parsed.append(StageBRefreshPolicy(policy))
        except ValueError as exc:
            allowed = "|".join(item.value for item in StageBRefreshPolicy)
            raise RecordSchemaError("policy", allowed, policy) from exc
    return tuple(parsed)


def mixed_cache_state(request: StageBPolicyStateRequest) -> StageBMixedCacheState:
    base = torch.tensor(
        [
            [_cache_age(request, candidate, layer) for candidate in request.candidates]
            for layer in range(request.context.num_layers)
        ],
        dtype=torch.long,
    )
    step = torch.full_like(base, request.span.start + 1)
    return StageBMixedCacheState(
        mixed_cache_policy=request.policy.value,
        cache_age=base,
        last_refresh_step=torch.clamp(step - base, min=0),
    )


def trace_placeholder_values(
    num_layers: int,
    candidates: tuple[StageBRefreshCandidatePosition, ...],
) -> torch.Tensor:
    rows = [
        [float((layer + 1) * (index + 1) + candidate.position % 5) for index, candidate in enumerate(candidates)]
        for layer in range(num_layers)
    ]
    return torch.tensor(rows, dtype=torch.float32)


def proxy_metadata(
    context: StageBPolicyContext,
    candidates: tuple[StageBRefreshCandidatePosition, ...],
    span: BlockSpan,
) -> dict[str, JsonValue]:
    scores = torch.tensor([lagged_attention_score(candidate.position) for candidate in candidates], dtype=torch.float32)
    positions = torch.tensor(tuple(candidate.position for candidate in candidates), dtype=torch.long)
    tokens = context.input_ids[positions].to(dtype=torch.float32)
    return {
        "lagged_attention_mean": float(scores.mean().item()),
        "confidence_delta_mean": float(tokens.remainder(13.0).div(13.0).mean().item()),
        "entropy_delta_mean": float(tokens.remainder(17.0).div(17.0).mean().item()),
        "candidate_count": len(candidates),
        "decision_step": span.start + 1,
    }


def lagged_attention_score(position: int) -> float:
    return float(((position * 37) % 100) + 1) / 100.0


def _cache_age(
    request: StageBPolicyStateRequest,
    candidate: StageBRefreshCandidatePosition,
    layer: int,
) -> int:
    context = request.context
    position = candidate.position - context.prompt_len
    match request.policy:
        case StageBRefreshPolicy.DENSE:
            return 0
        case StageBRefreshPolicy.PERIODIC:
            return 0 if position % context.block_length == 0 else request.span.start + layer + 1
        case StageBRefreshPolicy.RANDOM:
            return 0 if _stable_bucket(request, candidate.position, layer) == 0 else request.span.start + layer + 2
        case StageBRefreshPolicy.DLLM_CACHE_LOCAL:
            return 0 if position % 2 == 0 else layer + 3
        case StageBRefreshPolicy.D2CACHE_LOCAL:
            return 0 if lagged_attention_score(candidate.position) >= 0.5 else layer + 4
        case StageBRefreshPolicy.DRIFT_ONLY:
            return int(context.input_ids[candidate.position].item() % 7) + layer
        case StageBRefreshPolicy.ATTENTION_ONLY:
            return max(0, 7 - int(lagged_attention_score(candidate.position) * 10.0)) + layer
        case StageBRefreshPolicy.STUDENT:
            return 0 if (position + layer + context.seed) % 3 == 0 else layer + 5
        case unreachable:
            assert_never(unreachable)


def _stable_bucket(
    request: StageBPolicyStateRequest,
    position: int,
    layer: int,
) -> int:
    digest = hashlib.sha256(
        f"{request.context.trace_hash}:{request.policy.value}:"
        f"{position}:{layer}:{request.context.seed}".encode()
    ).digest()
    return int(digest[0] % 3)
