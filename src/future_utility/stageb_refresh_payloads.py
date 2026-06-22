from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TypeAlias

import torch

from .records import ArtifactValue, Metadata, RecordSchemaError

PositionPayload: TypeAlias = tuple[int, str]
TargetPayload: TypeAlias = tuple[int, int, int]
StageBPayloadValue: TypeAlias = (
    ArtifactValue
    | PositionPayload
    | TargetPayload
    | tuple[PositionPayload, ...]
    | tuple[TargetPayload, ...]
)


def expect_stageb_payload(
    payload: Mapping[str, StageBPayloadValue],
    *,
    stage: str,
    action: str,
) -> None:
    if payload.get("stage") != stage or payload.get("action") != action:
        raise RecordSchemaError(
            "stageb payload",
            "Stage-B refresh artifact",
            "non-Stage-B artifact",
        )


def required(
    payload: Mapping[str, StageBPayloadValue],
    key: str,
) -> StageBPayloadValue:
    if key not in payload:
        raise RecordSchemaError(key, "present", "missing")
    return payload[key]


def tensor_value(payload: Mapping[str, StageBPayloadValue], key: str) -> torch.Tensor:
    value = required(payload, key)
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def str_value(payload: Mapping[str, StageBPayloadValue], key: str) -> str:
    value = required(payload, key)
    if not isinstance(value, str):
        raise RecordSchemaError(key, "str", type(value).__name__)
    return value


def int_value(payload: Mapping[str, StageBPayloadValue], key: str) -> int:
    value = required(payload, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecordSchemaError(key, "int", type(value).__name__)
    return value


def int_tuple(
    payload: Mapping[str, StageBPayloadValue],
    key: str,
) -> tuple[int, ...]:
    value = required(payload, key)
    if not isinstance(value, tuple) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise RecordSchemaError(key, "tuple[int, ...]", type(value).__name__)
    return value


def metadata_value(payload: Mapping[str, StageBPayloadValue], key: str) -> Metadata:
    value = required(payload, key)
    if not isinstance(value, dict):
        raise RecordSchemaError(key, "metadata dict", type(value).__name__)
    expect_metadata(key, value)
    return value


def expect_metadata(name: str, metadata: Metadata) -> None:
    valid = all(
        isinstance(key, str) and isinstance(value, bool | float | int | str)
        for key, value in metadata.items()
    )
    if not valid:
        raise RecordSchemaError(name, "JSON-scalar metadata mapping", "non-json")


def expect_float_tensor(name: str, tensor: torch.Tensor) -> None:
    expect_rank(name, tensor, 2)
    if not torch.is_floating_point(tensor) or not bool(torch.isfinite(tensor).all()):
        raise RecordSchemaError(name, "finite floating signed tensor", str(tensor.dtype))


def expect_integer_tensor(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype == torch.bool or torch.is_floating_point(tensor) or torch.is_complex(tensor):
        raise RecordSchemaError(name, "integer tensor", str(tensor.dtype))


def expect_nonnegative_tensor(name: str, tensor: torch.Tensor) -> None:
    if bool(torch.any(tensor < 0)):
        raise RecordSchemaError(name, "non-negative tensor", "negative")


def expect_rank(name: str, tensor: torch.Tensor, rank: int) -> None:
    if tensor.dim() != rank:
        raise RecordSchemaError(name, f"rank {rank}", tuple(tensor.shape))


def expect_shape(
    name: str,
    expected: tuple[int, ...],
    actual: tuple[int, ...],
) -> None:
    if expected != actual:
        raise RecordSchemaError(name, str(expected), actual)


def expect_member(name: str, value: str, allowed: frozenset[str]) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise RecordSchemaError(name, "|".join(sorted(allowed)), str(value))


def expect_nonempty_str(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise RecordSchemaError(name, "non-empty str", type(value).__name__)


def expect_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RecordSchemaError(name, "non-negative int", str(value))


def expect_equal(name: str, expected: int | str, actual: int | str) -> None:
    if expected != actual:
        raise RecordSchemaError(name, str(expected), str(actual))


def pt_path(path: str | Path) -> Path:
    pt_artifact_path = Path(path)
    if pt_artifact_path.suffix != ".pt":
        raise RecordSchemaError(
            "artifact path",
            "*.pt",
            pt_artifact_path.suffix or "missing",
        )
    return pt_artifact_path
