from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from types import TracebackType
from typing import Final, TypeAlias

import torch
from torch.serialization import safe_globals

JsonValue: TypeAlias = bool | float | int | str
Metadata: TypeAlias = Mapping[str, JsonValue]
ArtifactValue: TypeAlias = JsonValue | Metadata | torch.Tensor | tuple[int, ...]
RecordSchemaErrorInternalValue: TypeAlias = TracebackType | BaseException | bool | list[str] | None
RECORD_SCHEMA_ERROR_INTERNAL_ATTRS: Final = frozenset(
    {"__traceback__", "__context__", "__cause__", "__suppress_context__", "__notes__"}
)


@dataclass(frozen=True, slots=True)
class RecordSchemaError(ValueError):
    name: str
    expected: str
    actual: tuple[int, ...] | str

    def __str__(self) -> str:
        return f"{self.name} expected {self.expected}, got {self.actual}"


def _set_record_schema_error_attr(
    error: RecordSchemaError,
    name: str,
    value: RecordSchemaErrorInternalValue,
) -> None:
    if name in RECORD_SCHEMA_ERROR_INTERNAL_ATTRS:
        BaseException.__setattr__(error, name, value)
        return
    raise FrozenInstanceError(f"cannot assign to field {name!r}")


RecordSchemaError.__setattr__ = _set_record_schema_error_attr


def load_artifact_payload(path: str | Path) -> Mapping[str, ArtifactValue]:
    try:
        with safe_globals([]):
            payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise RecordSchemaError("artifact payload", "weights-only tensor payload", type(exc).__name__) from exc
    if not isinstance(payload, dict):
        raise RecordSchemaError("artifact payload", "dict", type(payload).__name__)
    return payload
