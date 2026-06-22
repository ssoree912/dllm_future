from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from .stageb_refresh_contracts import StageBRefreshDecisionArtifact

EvalJsonValue: TypeAlias = bool | float | int | str | list["EvalJsonValue"] | dict[str, "EvalJsonValue"]


@dataclass(frozen=True, slots=True)
class StageBRefreshEvalInputs:
    trace_records: tuple[StageBRefreshDecisionArtifact, ...]
    finite_labels: tuple[StageBRefreshDecisionArtifact, ...]
    gradient_labels: tuple[StageBRefreshDecisionArtifact, ...]
    proxy_labels: tuple[StageBRefreshDecisionArtifact, ...]
    scheduler_payload: dict[str, EvalJsonValue]
    student_metrics: dict[str, EvalJsonValue]
