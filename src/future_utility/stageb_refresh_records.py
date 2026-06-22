from __future__ import annotations

from pathlib import Path

import torch

from . import stageb_refresh_payloads as payloads
from .records import load_artifact_payload
from .stageb_refresh_contracts import (
    STAGEB_ACTION_REFRESH,
    STAGEB_REFRESH_SCHEMA_VERSION,
    STAGEB_STAGE,
    StageBMixedCacheState,
    StageBRefreshDecisionArtifact,
    artifact_from_payload,
)
from .stageb_refresh_positions import (
    REFRESH_REGIONS_BY_SCOPE,
    StageBDensePseudoTarget,
    StageBRefreshCandidatePosition,
)


def save_stageb_refresh_artifact(
    artifact: StageBRefreshDecisionArtifact,
    path: str | Path,
) -> None:
    output_path = payloads.pt_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact.to_payload(), output_path)


def load_stageb_refresh_artifact(path: str | Path) -> StageBRefreshDecisionArtifact:
    return artifact_from_payload(load_artifact_payload(payloads.pt_path(path)))
