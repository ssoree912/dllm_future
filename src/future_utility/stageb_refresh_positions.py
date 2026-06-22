from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol

import torch

from . import stageb_refresh_payloads as payloads
from .records import RecordSchemaError

REFRESH_REGIONS_BY_SCOPE: Final[Mapping[str, frozenset[str]]] = {
    "response_nonactive": frozenset(("decoded_prefix", "masked_suffix")),
    "all_nonactive": frozenset(("prompt", "decoded_prefix", "masked_suffix")),
}


@dataclass(frozen=True, slots=True)
class StageBRefreshCandidatePosition:
    position: int
    region: str

    def __post_init__(self) -> None:
        payloads.expect_nonnegative_int("candidate position", self.position)
        payloads.expect_member(
            "candidate region",
            self.region,
            REFRESH_REGIONS_BY_SCOPE["all_nonactive"],
        )


@dataclass(frozen=True, slots=True)
class StageBDensePseudoTarget:
    position: int
    token_id: int
    event_step: int

    def __post_init__(self) -> None:
        payloads.expect_nonnegative_int("dense target position", self.position)
        payloads.expect_nonnegative_int("dense target token_id", self.token_id)
        payloads.expect_nonnegative_int("dense target event_step", self.event_step)


class PositionContract(Protocol):
    input_ids: torch.Tensor
    prompt_len: int
    candidate_scope: str
    candidate_positions: tuple[StageBRefreshCandidatePosition, ...]
    active_query_positions: tuple[int, ...]
    base_refresh_set: tuple[int, ...]
    dense_pseudo_targets: tuple[StageBDensePseudoTarget, ...]
    layer_indices: tuple[int, ...]


def expect_position_contract(artifact: PositionContract) -> None:
    bound = artifact.input_ids.numel()
    if artifact.prompt_len > bound:
        raise RecordSchemaError("prompt_len", f"<= {bound}", str(artifact.prompt_len))
    if (
        not artifact.candidate_positions
        or not artifact.active_query_positions
        or not artifact.dense_pseudo_targets
    ):
        raise RecordSchemaError(
            "stageb arrays",
            "non-empty candidates/active queries/dense targets",
            "empty",
        )
    _expect_unique_positions("active_query_positions", artifact.active_query_positions, bound)
    _expect_unique_positions("base_refresh_set", artifact.base_refresh_set, bound)
    _expect_unique_nonnegative("layer_indices", artifact.layer_indices)
    if not set(artifact.base_refresh_set).issubset(set(artifact.active_query_positions)):
        raise RecordSchemaError(
            "base_refresh_set",
            "subset of active_query_positions",
            str(artifact.base_refresh_set),
        )
    _expect_candidate_contract(
        artifact.candidate_scope,
        artifact.candidate_positions,
        bound,
    )
    active_queries = set(artifact.active_query_positions)
    candidate_set = {candidate.position for candidate in artifact.candidate_positions}
    if candidate_set.intersection(active_queries):
        raise RecordSchemaError("candidate_positions", "disjoint from active queries", "overlap")
    for target in artifact.dense_pseudo_targets:
        if target.position >= bound or target.position not in active_queries:
            raise RecordSchemaError(
                "dense_pseudo_targets",
                "in-bounds active query positions",
                str(target.position),
            )


def candidate_positions(
    payload: Mapping[str, payloads.StageBPayloadValue],
    key: str,
) -> tuple[StageBRefreshCandidatePosition, ...]:
    value = payloads.required(payload, key)
    if not isinstance(value, tuple):
        raise RecordSchemaError(key, "tuple[(int, region), ...]", type(value).__name__)
    return tuple(_candidate_position(item) for item in value)


def dense_pseudo_targets(
    payload: Mapping[str, payloads.StageBPayloadValue],
    key: str,
) -> tuple[StageBDensePseudoTarget, ...]:
    value = payloads.required(payload, key)
    if not isinstance(value, tuple):
        raise RecordSchemaError(
            key,
            "tuple[(position, token_id, event_step), ...]",
            type(value).__name__,
        )
    return tuple(_dense_pseudo_target(item) for item in value)


def _candidate_position(
    item: payloads.StageBPayloadValue,
) -> StageBRefreshCandidatePosition:
    if not isinstance(item, tuple) or len(item) != 2:
        raise RecordSchemaError(
            "candidate_positions",
            "(int, region)",
            type(item).__name__,
        )
    position, region = item
    if isinstance(position, bool) or not isinstance(position, int) or not isinstance(region, str):
        raise RecordSchemaError(
            "candidate_positions",
            "(int, region)",
            type(item).__name__,
        )
    return StageBRefreshCandidatePosition(position=position, region=region)


def _dense_pseudo_target(item: payloads.StageBPayloadValue) -> StageBDensePseudoTarget:
    if not isinstance(item, tuple) or len(item) != 3:
        raise RecordSchemaError(
            "dense_pseudo_targets",
            "(position, token_id, event_step)",
            type(item).__name__,
        )
    position, token_id, event_step = item
    for value in (position, token_id, event_step):
        if isinstance(value, bool) or not isinstance(value, int):
            raise RecordSchemaError(
                "dense_pseudo_targets",
                "(position, token_id, event_step)",
                type(item).__name__,
            )
    return StageBDensePseudoTarget(
        position=position,
        token_id=token_id,
        event_step=event_step,
    )


def _expect_candidate_contract(
    candidate_scope: str,
    candidate_positions: tuple[StageBRefreshCandidatePosition, ...],
    upper_bound: int,
) -> None:
    allowed_regions = REFRESH_REGIONS_BY_SCOPE[candidate_scope]
    seen: set[int] = set()
    for candidate in candidate_positions:
        if (
            candidate.position >= upper_bound
            or candidate.region not in allowed_regions
            or candidate.position in seen
        ):
            raise RecordSchemaError(
                "candidate_positions",
                f"{candidate_scope} positions/regions",
                str(candidate),
            )
        seen.add(candidate.position)


def _expect_unique_positions(
    name: str,
    values: tuple[int, ...],
    upper_bound: int,
) -> None:
    _expect_unique_nonnegative(name, values)
    if any(item >= upper_bound for item in values):
        raise RecordSchemaError(name, f"values in [0, {upper_bound})", str(values))


def _expect_unique_nonnegative(name: str, values: tuple[int, ...]) -> None:
    if any(isinstance(item, bool) or item < 0 for item in values) or len(set(values)) != len(values):
        raise RecordSchemaError(name, "unique non-negative int tuple", str(values))
