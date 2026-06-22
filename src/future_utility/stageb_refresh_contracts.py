from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import torch

from . import stageb_refresh_payloads as payloads
from .records import Metadata, RecordSchemaError
from .stageb_finite_replay import StageBFiniteReplayPayload, finite_replay_from_payload, finite_replay_to_payload
from .stageb_refresh_positions import (
    REFRESH_REGIONS_BY_SCOPE,
    StageBDensePseudoTarget,
    StageBRefreshCandidatePosition,
    candidate_positions,
    dense_pseudo_targets,
    expect_position_contract,
)

STAGEB_REFRESH_SCHEMA_VERSION: Final = 1
STAGEB_STAGE: Final = "B"
STAGEB_ACTION_REFRESH: Final = "refresh"


@dataclass(frozen=True, slots=True)
class StageBMixedCacheState:
    mixed_cache_policy: str
    cache_age: torch.Tensor
    last_refresh_step: torch.Tensor

    def __post_init__(self) -> None:
        payloads.expect_nonempty_str("mixed_cache_policy", self.mixed_cache_policy)
        for name, tensor in (
            ("cache_age", self.cache_age),
            ("last_refresh_step", self.last_refresh_step),
        ):
            payloads.expect_rank(name, tensor, 2)
            payloads.expect_integer_tensor(name, tensor)
            payloads.expect_nonnegative_tensor(name, tensor)
        payloads.expect_shape(
            "last_refresh_step",
            tuple(self.cache_age.shape),
            tuple(self.last_refresh_step.shape),
        )


@dataclass(frozen=True, slots=True)
class StageBRefreshDecisionArtifact:
    sample_id: str
    dataset_name: str
    split: str
    model_name: str
    decoding_config_hash: str
    input_ids: torch.Tensor
    prompt_len: int
    block_index: int
    decision_step: int
    candidate_scope: str
    candidate_positions: tuple[StageBRefreshCandidatePosition, ...]
    active_query_positions: tuple[int, ...]
    base_refresh_set: tuple[int, ...]
    dense_pseudo_targets: tuple[StageBDensePseudoTarget, ...]
    mixed_cache_state: StageBMixedCacheState
    layer_indices: tuple[int, ...]
    refresh_value_source: str
    utility_raw: torch.Tensor
    utility_normalized: torch.Tensor
    observed_mask: torch.Tensor
    raw_metadata: Metadata
    cost_metadata: Metadata
    proxy_metadata: Metadata
    scheduler_metadata: Metadata
    coverage_metadata: Metadata
    finite_replay_payload: StageBFiniteReplayPayload | None = None
    stage: str = STAGEB_STAGE
    action: str = STAGEB_ACTION_REFRESH
    schema_version: int = STAGEB_REFRESH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        payloads.expect_equal("stage", STAGEB_STAGE, self.stage)
        payloads.expect_equal("action", STAGEB_ACTION_REFRESH, self.action)
        payloads.expect_equal(
            "schema_version",
            STAGEB_REFRESH_SCHEMA_VERSION,
            self.schema_version,
        )
        for name in ("prompt_len", "block_index", "decision_step"):
            payloads.expect_nonnegative_int(name, getattr(self, name))
        payloads.expect_member(
            "candidate_scope",
            self.candidate_scope,
            frozenset(REFRESH_REGIONS_BY_SCOPE),
        )
        payloads.expect_nonempty_str("refresh_value_source", self.refresh_value_source)
        payloads.expect_rank("input_ids", self.input_ids, 1)
        payloads.expect_integer_tensor("input_ids", self.input_ids)
        _expect_utility_contract(self)
        expect_position_contract(self)
        _expect_metadata_contract(self)

    def to_payload(self) -> dict[str, payloads.StageBPayloadValue]:
        artifact_payload: dict[str, payloads.StageBPayloadValue] = {
            "stage": self.stage,
            "action": self.action,
            "schema_version": self.schema_version,
            "sample_id": self.sample_id,
            "dataset_name": self.dataset_name,
            "split": self.split,
            "model_name": self.model_name,
            "decoding_config_hash": self.decoding_config_hash,
            "input_ids": self.input_ids.detach().cpu(),
            "prompt_len": self.prompt_len,
            "block_index": self.block_index,
            "decision_step": self.decision_step,
            "candidate_scope": self.candidate_scope,
            "candidate_positions": tuple(
                (item.position, item.region) for item in self.candidate_positions
            ),
            "active_query_positions": self.active_query_positions,
            "base_refresh_set": self.base_refresh_set,
            "dense_pseudo_targets": tuple(
                (item.position, item.token_id, item.event_step)
                for item in self.dense_pseudo_targets
            ),
            "mixed_cache_policy": self.mixed_cache_state.mixed_cache_policy,
            "cache_age": self.mixed_cache_state.cache_age.detach().cpu(),
            "last_refresh_step": self.mixed_cache_state.last_refresh_step.detach().cpu(),
            "layer_indices": self.layer_indices,
            "refresh_value_source": self.refresh_value_source,
            "utility_raw": self.utility_raw.detach().cpu(),
            "utility_normalized": self.utility_normalized.detach().cpu(),
            "observed_mask": self.observed_mask.detach().cpu(),
            "raw_metadata": dict(self.raw_metadata),
            "cost_metadata": dict(self.cost_metadata),
            "proxy_metadata": dict(self.proxy_metadata),
            "scheduler_metadata": dict(self.scheduler_metadata),
            "coverage_metadata": dict(self.coverage_metadata),
        }
        if self.finite_replay_payload is not None:
            artifact_payload.update(finite_replay_to_payload(self.finite_replay_payload))
        return artifact_payload


def artifact_from_payload(
    payload: Mapping[str, payloads.StageBPayloadValue],
) -> StageBRefreshDecisionArtifact:
    payloads.expect_stageb_payload(
        payload,
        stage=STAGEB_STAGE,
        action=STAGEB_ACTION_REFRESH,
    )
    return StageBRefreshDecisionArtifact(
        sample_id=payloads.str_value(payload, "sample_id"),
        dataset_name=payloads.str_value(payload, "dataset_name"),
        split=payloads.str_value(payload, "split"),
        model_name=payloads.str_value(payload, "model_name"),
        decoding_config_hash=payloads.str_value(payload, "decoding_config_hash"),
        input_ids=payloads.tensor_value(payload, "input_ids"),
        prompt_len=payloads.int_value(payload, "prompt_len"),
        block_index=payloads.int_value(payload, "block_index"),
        decision_step=payloads.int_value(payload, "decision_step"),
        candidate_scope=payloads.str_value(payload, "candidate_scope"),
        candidate_positions=candidate_positions(payload, "candidate_positions"),
        active_query_positions=payloads.int_tuple(payload, "active_query_positions"),
        base_refresh_set=payloads.int_tuple(payload, "base_refresh_set"),
        dense_pseudo_targets=dense_pseudo_targets(payload, "dense_pseudo_targets"),
        mixed_cache_state=StageBMixedCacheState(
            mixed_cache_policy=payloads.str_value(payload, "mixed_cache_policy"),
            cache_age=payloads.tensor_value(payload, "cache_age"),
            last_refresh_step=payloads.tensor_value(payload, "last_refresh_step"),
        ),
        layer_indices=payloads.int_tuple(payload, "layer_indices"),
        refresh_value_source=payloads.str_value(payload, "refresh_value_source"),
        utility_raw=payloads.tensor_value(payload, "utility_raw"),
        utility_normalized=payloads.tensor_value(payload, "utility_normalized"),
        observed_mask=payloads.tensor_value(payload, "observed_mask"),
        raw_metadata=payloads.metadata_value(payload, "raw_metadata"),
        cost_metadata=payloads.metadata_value(payload, "cost_metadata"),
        proxy_metadata=payloads.metadata_value(payload, "proxy_metadata"),
        scheduler_metadata=payloads.metadata_value(payload, "scheduler_metadata"),
        coverage_metadata=payloads.metadata_value(payload, "coverage_metadata"),
        finite_replay_payload=finite_replay_from_payload(payload),
        stage=payloads.str_value(payload, "stage"),
        action=payloads.str_value(payload, "action"),
        schema_version=payloads.int_value(payload, "schema_version"),
    )


def _expect_utility_contract(artifact: StageBRefreshDecisionArtifact) -> None:
    payloads.expect_float_tensor("utility_raw", artifact.utility_raw)
    payloads.expect_float_tensor("utility_normalized", artifact.utility_normalized)
    payloads.expect_rank("observed_mask", artifact.observed_mask, 2)
    if artifact.observed_mask.dtype != torch.bool:
        raise RecordSchemaError(
            "observed_mask",
            "torch.bool",
            str(artifact.observed_mask.dtype),
        )
    shape = tuple(artifact.utility_raw.shape)
    for name, actual in (
        ("utility_normalized", tuple(artifact.utility_normalized.shape)),
        ("observed_mask", tuple(artifact.observed_mask.shape)),
        ("cache_age", tuple(artifact.mixed_cache_state.cache_age.shape)),
        ("last_refresh_step", tuple(artifact.mixed_cache_state.last_refresh_step.shape)),
    ):
        payloads.expect_shape(name, shape, actual)
    payloads.expect_equal(
        "utility_raw layers",
        len(artifact.layer_indices),
        artifact.utility_raw.size(0),
    )
    payloads.expect_equal(
        "utility_raw candidates",
        len(artifact.candidate_positions),
        artifact.utility_raw.size(1),
    )


def _expect_metadata_contract(artifact: StageBRefreshDecisionArtifact) -> None:
    for name, metadata in (
        ("raw_metadata", artifact.raw_metadata),
        ("cost_metadata", artifact.cost_metadata),
        ("proxy_metadata", artifact.proxy_metadata),
        ("scheduler_metadata", artifact.scheduler_metadata),
        ("coverage_metadata", artifact.coverage_metadata),
    ):
        payloads.expect_metadata(name, metadata)
