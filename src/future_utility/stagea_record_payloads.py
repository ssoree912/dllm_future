from collections.abc import Mapping
from typing import Final

import torch

from .records import ArtifactValue, Metadata, RecordSchemaError
from .stagea_record_contracts import (
    StageACandidatePosition,
    StageADecisionProtocol,
    StageAHorizonEvent,
    StageATeacherLabelArtifact,
)

LEGACY_KEYS: Final = frozenset(
    ("confirmed_token_ids", "active_seq_idx", "candidate_indices", "teacher_raw", "attention")
)


def artifact_from_payload(payload: Mapping[str, ArtifactValue]) -> StageATeacherLabelArtifact:
    _reject_legacy_payload(payload)
    return StageATeacherLabelArtifact(
        schema_version=_int(payload, "schema_version"),
        sample_id=_str(payload, "sample_id"),
        dataset_name=_str(payload, "dataset_name"),
        split=_str(payload, "split"),
        model_name=_str(payload, "model_name"),
        decoding_config_hash=_str(payload, "decoding_config_hash"),
        input_ids=_tensor(payload, "input_ids"),
        prompt_len=_int(payload, "prompt_len"),
        block_index=_int(payload, "block_index"),
        decision_step=_int(payload, "decision_step"),
        candidate_scope=_str(payload, "candidate_scope"),
        candidate_positions=_candidate_positions(payload, "candidate_positions"),
        protected_prompt_positions=_tensor(payload, "protected_prompt_positions"),
        protected_active_positions=_tensor(payload, "protected_active_positions"),
        decision_protocol=_decision_protocol(payload, "decision_protocol"),
        horizon_events=_horizon_events(payload, "horizon_events"),
        layer_indices=_layer_indices(payload, "layer_indices"),
        teacher_name=_str(payload, "teacher_name"),
        utility_raw=_tensor(payload, "utility_raw"),
        utility_normalized=_tensor(payload, "utility_normalized"),
        observed_mask=_tensor(payload, "observed_mask"),
        valid_layer_flags=_tensor(payload, "valid_layer_flags"),
        raw_scale_summary=_metadata(payload, "raw_scale_summary"),
        cost_metadata=_metadata(payload, "cost_metadata"),
        coverage_metadata=_metadata(payload, "coverage_metadata"),
        utility_kl=_optional_tensor(payload, "utility_kl"),
    )


def _reject_legacy_payload(payload: Mapping[str, ArtifactValue]) -> None:
    if _int(payload, "schema_version") == 1 and LEGACY_KEYS.intersection(payload.keys()):
        raise RecordSchemaError("stagea payload", "Stage-A v2 artifact", "legacy v1 prompt/gold artifact")


def _required(payload: Mapping[str, ArtifactValue], key: str) -> ArtifactValue:
    if key not in payload:
        raise RecordSchemaError(key, "present", "missing")
    return payload[key]


def _tensor(payload: Mapping[str, ArtifactValue], key: str) -> torch.Tensor:
    value = _required(payload, key)
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def _optional_tensor(payload: Mapping[str, ArtifactValue], key: str) -> torch.Tensor | None:
    if key not in payload:
        return None
    value = payload[key]
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def _str(payload: Mapping[str, ArtifactValue], key: str) -> str:
    value = _required(payload, key)
    if not isinstance(value, str):
        raise RecordSchemaError(key, "str", type(value).__name__)
    return value


def _int(payload: Mapping[str, ArtifactValue], key: str) -> int:
    value = _required(payload, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecordSchemaError(key, "int", type(value).__name__)
    return value


def _layer_indices(payload: Mapping[str, ArtifactValue], key: str) -> tuple[int, ...]:
    value = _required(payload, key)
    if not isinstance(value, tuple) or not all(isinstance(item, int) for item in value):
        raise RecordSchemaError(key, "tuple[int, ...]", type(value).__name__)
    return value


def _candidate_positions(payload: Mapping[str, ArtifactValue], key: str) -> tuple[StageACandidatePosition, ...]:
    value = _required(payload, key)
    if not isinstance(value, tuple):
        raise RecordSchemaError(key, "tuple[(int, region), ...]", type(value).__name__)
    return tuple(_candidate_position(item) for item in value)


def _candidate_position(item: ArtifactValue) -> StageACandidatePosition:
    if not isinstance(item, tuple) or len(item) != 2:
        raise RecordSchemaError("candidate_positions", "(int, region)", type(item).__name__)
    position, region = item
    return StageACandidatePosition(position=position, region=region)


def _decision_protocol(payload: Mapping[str, ArtifactValue], key: str) -> StageADecisionProtocol:
    value = _required(payload, key)
    if not isinstance(value, tuple) or len(value) != 4:
        raise RecordSchemaError(key, "(delay, cadence, lifetime, reentry)", type(value).__name__)
    delay, cadence, lifetime, reentry = value
    return StageADecisionProtocol(
        decision_delay=delay,
        decision_cadence=cadence,
        mask_lifetime=lifetime,
        reentry=reentry,
    )


def _horizon_events(payload: Mapping[str, ArtifactValue], key: str) -> tuple[StageAHorizonEvent, ...]:
    value = _required(payload, key)
    if not isinstance(value, tuple):
        raise RecordSchemaError(key, "tuple[(position, token_id, event_step), ...]", type(value).__name__)
    return tuple(_horizon_event(item) for item in value)


def _horizon_event(item: ArtifactValue) -> StageAHorizonEvent:
    if not isinstance(item, tuple) or len(item) != 3:
        raise RecordSchemaError("horizon_events", "(position, token_id, event_step)", type(item).__name__)
    position, token_id, event_step = item
    return StageAHorizonEvent(position=position, token_id=token_id, event_step=event_step)


def _metadata(payload: Mapping[str, ArtifactValue], key: str) -> Metadata:
    value = _required(payload, key)
    if not isinstance(value, dict):
        raise RecordSchemaError(key, "metadata dict", type(value).__name__)
    return value
