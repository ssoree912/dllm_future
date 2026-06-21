from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

from .records import RecordSchemaError


class CandidateScope(StrEnum):
    RESPONSE_NONACTIVE = "response_nonactive"
    ALL_NONACTIVE = "all_nonactive"


class CandidateRegion(StrEnum):
    PROMPT = "prompt"
    DECODED_PREFIX = "decoded_prefix"
    MASKED_SUFFIX = "masked_suffix"


@dataclass(frozen=True, slots=True)
class StageAFrameState:
    prompt_length: int
    response_length: int
    active_block_start: int
    active_block_end: int
    decoded_positions: tuple[int, ...]
    mask_positions: tuple[int, ...]
    block_index: int = 0
    total_blocks: int = 1
    decision_step: int = 1
    confidence_by_response_position: tuple[float, ...] | None = None
    entropy_by_response_position: tuple[float, ...] | None = None
    key_norm_by_response_position: tuple[float, ...] | None = None
    value_norm_by_response_position: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        _expect_nonnegative("prompt_length", self.prompt_length)
        _expect_nonnegative("response_length", self.response_length)
        _expect_nonnegative("block_index", self.block_index)
        _expect_positive("total_blocks", self.total_blocks)
        _expect_nonnegative("decision_step", self.decision_step)
        if self.active_block_start < 0 or self.active_block_end > self.response_length:
            raise RecordSchemaError(
                "active_block",
                f"within response length {self.response_length}",
                f"[{self.active_block_start}, {self.active_block_end})",
            )
        if self.active_block_start >= self.active_block_end:
            raise RecordSchemaError(
                "active_block",
                "non-empty exclusive range",
                f"[{self.active_block_start}, {self.active_block_end})",
            )
        _expect_response_positions("decoded_positions", self.decoded_positions, self.response_length)
        _expect_response_positions("mask_positions", self.mask_positions, self.response_length)
        _expect_unique("decoded_positions", self.decoded_positions)
        _expect_unique("mask_positions", self.mask_positions)
        _expect_disjoint("decoded_positions/mask_positions", self.decoded_positions, self.mask_positions)
        _expect_prior_width("confidence_by_response_position", self.confidence_by_response_position, self.response_length)
        _expect_prior_width("entropy_by_response_position", self.entropy_by_response_position, self.response_length)
        _expect_prior_width("key_norm_by_response_position", self.key_norm_by_response_position, self.response_length)
        _expect_prior_width("value_norm_by_response_position", self.value_norm_by_response_position, self.response_length)

    @property
    def total_length(self) -> int:
        return self.prompt_length + self.response_length


@dataclass(frozen=True, slots=True)
class CandidatePriors:
    relative_distance_to_active: int
    absolute_position: int
    normalized_position: float
    mask_status: bool
    block_index: int
    block_progress: float
    decision_step: int
    confidence: float | None
    entropy: float | None
    key_norm: float | None
    value_norm: float | None


@dataclass(frozen=True, slots=True)
class StageACandidate:
    position: int
    response_position: int | None
    region: CandidateRegion
    priors: CandidatePriors


@dataclass(frozen=True, slots=True)
class StageADecision:
    candidate_scope: CandidateScope
    candidate_positions: tuple[int, ...]
    candidate_regions: tuple[CandidateRegion, ...]
    protected_positions: tuple[int, ...]
    candidates: tuple[StageACandidate, ...]


def derive_protected_positions(
    state: StageAFrameState,
    *,
    candidate_scope: CandidateScope | str = CandidateScope.RESPONSE_NONACTIVE,
) -> tuple[int, ...]:
    scope = _parse_scope(candidate_scope)
    match scope:
        case CandidateScope.RESPONSE_NONACTIVE:
            prompt_positions = tuple(range(state.prompt_length))
        case CandidateScope.ALL_NONACTIVE:
            prompt_positions = ()
        case unreachable:
            assert_never(unreachable)
    active_positions = (
        state.prompt_length + response_position
        for response_position in range(state.active_block_start, state.active_block_end)
    )
    return tuple(sorted((*prompt_positions, *active_positions)))


def derive_candidate_positions(
    state: StageAFrameState,
    *,
    candidate_scope: CandidateScope | str = CandidateScope.RESPONSE_NONACTIVE,
) -> tuple[int, ...]:
    scope = _parse_scope(candidate_scope)
    candidate_response_positions = (*state.decoded_positions, *state.mask_positions)
    response_candidates = tuple(sorted(state.prompt_length + position for position in candidate_response_positions))
    match scope:
        case CandidateScope.RESPONSE_NONACTIVE:
            return response_candidates
        case CandidateScope.ALL_NONACTIVE:
            return (*range(state.prompt_length), *response_candidates)
        case unreachable:
            assert_never(unreachable)


def build_stagea_decision(
    state: StageAFrameState,
    *,
    candidate_scope: CandidateScope | str = CandidateScope.RESPONSE_NONACTIVE,
) -> StageADecision:
    scope = _parse_scope(candidate_scope)
    protected_positions = derive_protected_positions(state, candidate_scope=scope)
    candidate_positions = derive_candidate_positions(state, candidate_scope=scope)
    overlap = set(protected_positions) & set(candidate_positions)
    if overlap:
        raise RecordSchemaError("candidate_positions", "disjoint from protected positions", tuple(sorted(overlap)))
    candidates = tuple(_candidate_for_position(state, position) for position in candidate_positions)
    return StageADecision(
        candidate_scope=scope,
        candidate_positions=candidate_positions,
        candidate_regions=tuple(candidate.region for candidate in candidates),
        protected_positions=protected_positions,
        candidates=candidates,
    )


def _candidate_for_position(state: StageAFrameState, position: int) -> StageACandidate:
    response_position = _response_position(state, position)
    region = _region_for_position(state, response_position)
    return StageACandidate(
        position=position,
        response_position=response_position,
        region=region,
        priors=CandidatePriors(
            relative_distance_to_active=_relative_distance_to_active(state, position),
            absolute_position=position,
            normalized_position=_normalized_position(state, position),
            mask_status=_mask_status(state, response_position),
            block_index=state.block_index,
            block_progress=_block_progress(state),
            decision_step=state.decision_step,
            confidence=_response_prior(state.confidence_by_response_position, response_position),
            entropy=_response_prior(state.entropy_by_response_position, response_position),
            key_norm=_response_prior(state.key_norm_by_response_position, response_position),
            value_norm=_response_prior(state.value_norm_by_response_position, response_position),
        ),
    )


def _parse_scope(candidate_scope: CandidateScope | str) -> CandidateScope:
    match candidate_scope:
        case CandidateScope() as scope:
            return scope
        case str() as raw_scope:
            try:
                return CandidateScope(raw_scope)
            except ValueError as exc:
                raise RecordSchemaError("candidate_scope", "response_nonactive|all_nonactive", raw_scope) from exc
        case unreachable:
            assert_never(unreachable)


def _region_for_position(state: StageAFrameState, response_position: int | None) -> CandidateRegion:
    match response_position:
        case None:
            return CandidateRegion.PROMPT
        case value if value in state.decoded_positions:
            return CandidateRegion.DECODED_PREFIX
        case value if value in state.mask_positions:
            return CandidateRegion.MASKED_SUFFIX
        case value:
            raise RecordSchemaError("candidate response position", "decoded or masked non-active position", str(value))


def _response_position(state: StageAFrameState, position: int) -> int | None:
    if position < state.prompt_length:
        return None
    response_position = position - state.prompt_length
    if response_position < 0 or response_position >= state.response_length:
        raise RecordSchemaError("candidate position", f"within total length {state.total_length}", str(position))
    return response_position


def _relative_distance_to_active(state: StageAFrameState, position: int) -> int:
    active_start = state.prompt_length + state.active_block_start
    active_end = state.prompt_length + state.active_block_end
    if position < active_start:
        return position - active_start
    if position >= active_end:
        return position - active_end + 1
    raise RecordSchemaError("candidate position", "outside active block", str(position))


def _normalized_position(state: StageAFrameState, position: int) -> float:
    denominator = max(state.total_length - 1, 1)
    return position / denominator


def _block_progress(state: StageAFrameState) -> float:
    denominator = max(state.total_blocks - 1, 1)
    return state.block_index / denominator


def _mask_status(state: StageAFrameState, response_position: int | None) -> bool:
    return response_position in state.mask_positions


def _response_prior(values: tuple[float, ...] | None, response_position: int | None) -> float | None:
    if values is None or response_position is None:
        return None
    return values[response_position]


def _expect_nonnegative(name: str, value: int) -> None:
    if value < 0:
        raise RecordSchemaError(name, ">= 0", str(value))


def _expect_positive(name: str, value: int) -> None:
    if value <= 0:
        raise RecordSchemaError(name, "> 0", str(value))


def _expect_response_positions(name: str, values: tuple[int, ...], response_length: int) -> None:
    invalid = tuple(value for value in values if value < 0 or value >= response_length)
    if invalid:
        raise RecordSchemaError(name, f"values in [0, {response_length})", invalid)


def _expect_unique(name: str, values: tuple[int, ...]) -> None:
    if len(set(values)) != len(values):
        raise RecordSchemaError(name, "unique response positions", values)


def _expect_disjoint(name: str, left: tuple[int, ...], right: tuple[int, ...]) -> None:
    overlap = tuple(sorted(set(left) & set(right)))
    if overlap:
        raise RecordSchemaError(name, "disjoint response positions", overlap)


def _expect_prior_width(name: str, values: tuple[float, ...] | None, response_length: int) -> None:
    if values is not None and len(values) != response_length:
        raise RecordSchemaError(name, f"length {response_length}", str(len(values)))
