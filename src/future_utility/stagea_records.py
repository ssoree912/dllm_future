from pathlib import Path

import torch

from .records import load_artifact_payload
from .stagea_record_contracts import (
    STAGEA_SCHEMA_VERSION,
    StageACandidatePosition,
    StageADecisionProtocol,
    StageAHorizonEvent,
    StageATeacherLabelArtifact,
)
from .stagea_record_payloads import artifact_from_payload

__all__ = (
    "STAGEA_SCHEMA_VERSION",
    "StageACandidatePosition",
    "StageADecisionProtocol",
    "StageAHorizonEvent",
    "StageATeacherLabelArtifact",
    "load_stagea_label_artifact",
    "save_stagea_label_artifact",
)


def save_stagea_label_artifact(artifact: StageATeacherLabelArtifact, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact.to_payload(), output_path)


def load_stagea_label_artifact(path: str | Path) -> StageATeacherLabelArtifact:
    payload = load_artifact_payload(path)
    return artifact_from_payload(payload)
