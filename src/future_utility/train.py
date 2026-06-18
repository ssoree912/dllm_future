from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .records import RecordSchemaError, TeacherLabelArtifact, load_teacher_artifact
from .student import FutureUtilityScorer


@dataclass(frozen=True, slots=True)
class StudentTrainConfig:
    steps: int = 100
    lr: float = 0.05
    scorer_dim: int = 32


def train_student_from_dir(
    labels_dir: str | Path,
    output_dir: str | Path,
    *,
    config: StudentTrainConfig,
) -> dict[str, float | int | bool]:
    artifacts = _load_artifacts(labels_dir)
    _validate_config(config)
    torch.manual_seed(0)
    first = artifacts[0]
    scorer = FutureUtilityScorer(
        hidden_dim=int(first.hidden_states.size(-1)),
        scorer_dim=config.scorer_dim,
        layer_indices=first.layer_indices,
    )
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=config.lr)
    loss_value = 0.0
    for _step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = _batch_loss(scorer, artifacts)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().item())
    out = Path(output_dir)
    scorer.save_pretrained(out)
    metrics = {
        "loss": loss_value,
        "steps": config.steps,
        "samples": len(artifacts),
        "uses_attention_at_inference": False,
    }
    (out / "train_metrics.json").write_text(json.dumps(metrics, sort_keys=True, indent=2))
    return metrics


def _batch_loss(scorer: FutureUtilityScorer, artifacts: list[TeacherLabelArtifact]) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for artifact in artifacts:
        local_candidates = torch.arange(artifact.candidate_indices.numel(), dtype=torch.long)
        for layer_offset, layer_idx in enumerate(artifact.layer_indices):
            hidden = artifact.hidden_states[layer_offset].unsqueeze(0)
            target = artifact.teacher_norm[layer_offset].unsqueeze(0)
            scores = scorer.forward_layer(layer_idx, hidden, local_candidates)
            pred = F.softmax(scores, dim=-1)
            losses.append(F.mse_loss(pred, target))
    if not losses:
        raise RecordSchemaError("training labels", "at least one layer loss", "empty")
    return torch.stack(losses).mean()


def _load_artifacts(labels_dir: str | Path) -> list[TeacherLabelArtifact]:
    artifacts = [load_teacher_artifact(path) for path in sorted(Path(labels_dir).glob("*.pt"))]
    if not artifacts:
        raise RecordSchemaError("teacher labels", "at least one .pt shard", str(labels_dir))
    return artifacts


def _validate_config(config: StudentTrainConfig) -> None:
    if config.steps <= 0:
        raise RecordSchemaError("steps", "> 0", str(config.steps))
    if config.lr <= 0.0:
        raise RecordSchemaError("lr", "> 0", str(config.lr))
    if config.scorer_dim <= 0:
        raise RecordSchemaError("scorer_dim", "> 0", str(config.scorer_dim))
