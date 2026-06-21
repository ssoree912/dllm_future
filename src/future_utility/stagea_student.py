from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import torch
import torch.nn as nn

from .records import JsonValue, RecordSchemaError
from .stagea_records import STAGEA_SCHEMA_VERSION
from .stagea_student_features import StageAStudentFeatures, load_stagea_student_feature_batches, validate_stagea_student_features
from .stagea_student_losses import stagea_student_loss

CHECKPOINT_SCHEMA: Final = "stagea_student_v1"
FEATURE_CONTRACT: Final = (
    "candidate_hidden",
    "active_summary",
    "candidate_active_interaction",
    "scalar_priors",
    "layer_embedding",
)
DEFAULT_HIDDEN_DIM: Final = 4
DEFAULT_PRIOR_DIM: Final = 5
DEFAULT_LAYER_EMBEDDING_DIM: Final = 2


class StageAStudentScorer(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        prior_dim: int,
        layer_embedding_dim: int,
        scorer_dim: int,
        layer_indices: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.prior_dim = prior_dim
        self.layer_embedding_dim = layer_embedding_dim
        self.scorer_dim = scorer_dim
        self.layer_indices = layer_indices
        max_layer = max(layer_indices) if layer_indices else 0
        self.layer_embedding = nn.Embedding(max_layer + 1, layer_embedding_dim)
        input_dim = (hidden_dim * 3) + prior_dim + layer_embedding_dim
        self.network = nn.Sequential(nn.Linear(input_dim, scorer_dim), nn.GELU(), nn.Linear(scorer_dim, 1))

    def score_candidates(
        self,
        *,
        candidate_hidden: torch.Tensor,
        active_summary: torch.Tensor | None,
        scalar_priors: torch.Tensor,
        layer_indices: torch.Tensor,
    ) -> torch.Tensor:
        if active_summary is None:
            raise RecordSchemaError("active_summary", "rank 2 [layers, hidden_dim]", "missing")
        validate_stagea_student_features(
            StageAStudentFeatures(
                candidate_hidden=candidate_hidden,
                active_summary=active_summary,
                scalar_priors=scalar_priors,
                layer_indices=layer_indices,
            ),
            hidden_dim=self.hidden_dim,
            prior_dim=self.prior_dim,
        )
        layer_embeddings = self.layer_embedding(layer_indices.to(device=candidate_hidden.device, dtype=torch.long))
        expanded_active = active_summary.unsqueeze(1).expand_as(candidate_hidden)
        expanded_layers = layer_embeddings.unsqueeze(1).expand(-1, candidate_hidden.size(1), -1)
        interaction = candidate_hidden * expanded_active
        features = torch.cat((candidate_hidden, expanded_active, interaction, scalar_priors, expanded_layers), dim=-1)
        return self.network(features).squeeze(-1)

    def save_pretrained(self, output_dir: str | Path, metrics: Mapping[str, JsonValue] | None = None) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        config: dict[str, JsonValue | list[int] | list[str]] = {
            "checkpoint_schema": CHECKPOINT_SCHEMA,
            "hidden_dim": self.hidden_dim,
            "prior_dim": self.prior_dim,
            "layer_embedding_dim": self.layer_embedding_dim,
            "scorer_dim": self.scorer_dim,
            "layer_indices": list(self.layer_indices),
            "uses_attention_at_inference": False,
            "requires_attention_at_inference": False,
            "feature_contract": list(FEATURE_CONTRACT),
            "label_schema_version": STAGEA_SCHEMA_VERSION,
        }
        (out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        if metrics is not None:
            (out / "train_metrics.json").write_text(json.dumps(dict(metrics), indent=2, sort_keys=True), encoding="utf-8")
        torch.save(self.state_dict(), out / "pytorch_model.bin")

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> StageAStudentScorer:
        root = Path(model_dir)
        config = _load_checkpoint_config(root)
        model = cls(
            hidden_dim=int(config["hidden_dim"]),
            prior_dim=int(config["prior_dim"]),
            layer_embedding_dim=int(config["layer_embedding_dim"]),
            scorer_dim=int(config["scorer_dim"]),
            layer_indices=tuple(int(layer) for layer in config["layer_indices"]),
        )
        state = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model


def train_stagea_student(
    labels: str | Path,
    out: str | Path,
    *,
    steps: int,
    device: str,
    seed: int = 0,
) -> dict[str, JsonValue]:
    torch.manual_seed(seed)
    batches = load_stagea_student_feature_batches(Path(labels), hidden_dim=DEFAULT_HIDDEN_DIM, prior_dim=DEFAULT_PRIOR_DIM)
    layer_indices = tuple(int(item) for item in batches[0].features.layer_indices.tolist())
    scorer = StageAStudentScorer(
        hidden_dim=DEFAULT_HIDDEN_DIM,
        prior_dim=DEFAULT_PRIOR_DIM,
        layer_embedding_dim=DEFAULT_LAYER_EMBEDDING_DIM,
        scorer_dim=32,
        layer_indices=layer_indices,
    ).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=0.03, weight_decay=0.0)
    final_loss = torch.tensor(0.0)
    for _step in range(max(1, steps)):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for batch in batches:
            features = batch.features
            pred = scorer.score_candidates(
                candidate_hidden=features.candidate_hidden.to(device),
                active_summary=features.active_summary.to(device),
                scalar_priors=features.scalar_priors.to(device),
                layer_indices=features.layer_indices.to(device),
            )
            losses.append(stagea_student_loss(pred, batch.utility_raw.to(device), batch.observed_mask.to(device)))
        final_loss = torch.stack(losses).mean()
        final_loss.backward()
        optimizer.step()
    metrics = _metrics_payload(steps=steps, loss=float(final_loss.detach().cpu()))
    scorer.cpu().save_pretrained(out, metrics)
    return metrics


def evaluate_stagea_student(checkpoint: str | Path, labels: str | Path, *, retention: float) -> dict[str, JsonValue]:
    _validate_retention(retention)
    scorer = StageAStudentScorer.from_pretrained(checkpoint)
    scorer.eval()
    batches = load_stagea_student_feature_batches(Path(labels), hidden_dim=scorer.hidden_dim, prior_dim=scorer.prior_dim)
    student_scores: list[float] = []
    random_scores: list[float] = []
    deterministic_scores: list[float] = []
    with torch.no_grad():
        for batch in batches:
            features = batch.features
            pred = scorer.score_candidates(
                candidate_hidden=features.candidate_hidden,
                active_summary=features.active_summary,
                scalar_priors=features.scalar_priors,
                layer_indices=features.layer_indices,
            )
            student_scores.append(_mean_topk_overlap(pred, batch.utility_raw, batch.observed_mask, retention))
            random_scores.append(_random_topk_overlap(batch.observed_mask, retention))
            deterministic_scores.append(_deterministic_topk_overlap(features.scalar_priors, batch.utility_raw, batch.observed_mask, retention))
    payload = _metrics_payload(steps=0, loss=0.0)
    payload.update(
        {
            "label_count": len(batches),
            "retention": float(retention),
            "student_topk_overlap": _mean(student_scores),
            "random_topk_overlap": _mean(random_scores),
            "deterministic_topk_overlap": _mean(deterministic_scores),
        }
    )
    return payload


def _load_checkpoint_config(root: Path) -> Mapping[str, JsonValue | list[int]]:
    raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RecordSchemaError("checkpoint config", "dict", type(raw).__name__)
    if raw.get("checkpoint_schema") != CHECKPOINT_SCHEMA:
        raise RecordSchemaError("checkpoint_schema", CHECKPOINT_SCHEMA, str(raw.get("checkpoint_schema")))
    if bool(raw.get("uses_attention_at_inference", True)) or bool(raw.get("requires_attention_at_inference", False)):
        raise RecordSchemaError("uses_attention_at_inference", "false", "true")
    return raw


def _mean_topk_overlap(pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor, retention: float) -> float:
    values = []
    for row in range(pred.size(0)):
        mask = observed[row]
        if int(mask.sum()) == 0:
            continue
        keep = _keep_count(int(mask.sum()), retention)
        pred_seen = pred[row].masked_select(mask)
        target_seen = target[row].masked_select(mask)
        values.append(_overlap(pred_seen, target_seen, keep))
    return _mean(values)


def _deterministic_topk_overlap(priors: torch.Tensor, target: torch.Tensor, observed: torch.Tensor, retention: float) -> float:
    baseline = priors[:, :, 0].neg()
    return _mean_topk_overlap(baseline, target, observed, retention)


def _random_topk_overlap(observed: torch.Tensor, retention: float) -> float:
    values = []
    for row in range(observed.size(0)):
        width = int(observed[row].sum())
        if width > 0:
            keep = _keep_count(width, retention)
            values.append(float(keep) / float(width))
    return _mean(values)


def _overlap(pred: torch.Tensor, target: torch.Tensor, keep: int) -> float:
    pred_top = set(torch.topk(pred, k=keep).indices.tolist())
    target_top = set(torch.topk(target, k=keep).indices.tolist())
    return float(len(pred_top.intersection(target_top))) / float(keep)


def _keep_count(width: int, retention: float) -> int:
    return max(1, min(width, math.ceil(width * retention)))


def _validate_retention(retention: float) -> None:
    if retention <= 0.0 or retention > 1.0:
        raise RecordSchemaError("retention", "(0, 1]", str(retention))


def _metrics_payload(*, steps: int, loss: float) -> dict[str, JsonValue]:
    return {
        "stage": "A",
        "steps": int(steps),
        "loss": float(loss),
        "uses_attention_at_inference": False,
        "feature_contract": ",".join(FEATURE_CONTRACT),
    }


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))
