from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

import torch
import torch.nn as nn

from .records import JsonValue, RecordSchemaError
from .stagea_student_losses import stagea_student_loss
from .stageb_hidden_student_features import (
    StageBHiddenStudentBatch,
    StageBHiddenStudentFeatures,
    load_stageb_hidden_student_feature_batches,
    validate_stageb_hidden_student_features,
)

CHECKPOINT_SCHEMA: Final = "stageb_hidden_student_v1"
DEFAULT_LAYER_EMBEDDING_DIM: Final = 2
DEFAULT_SCORER_DIM: Final = 128
FEATURE_CONTRACT: Final = (
    "candidate_current_hidden",
    "active_current_hidden_summary",
    "candidate_active_interaction",
    "scalar_priors",
    "layer_embedding",
)
JsonReportValue: TypeAlias = JsonValue | list[int] | list[str]


@dataclass(frozen=True, slots=True)
class StageBHiddenStudentSpec:
    hidden_dim: int
    prior_dim: int
    layer_indices: tuple[int, ...]


class StageBHiddenStudentScorer(nn.Module):
    def __init__(
        self,
        *,
        spec: StageBHiddenStudentSpec,
        layer_embedding_dim: int = DEFAULT_LAYER_EMBEDDING_DIM,
        scorer_dim: int = DEFAULT_SCORER_DIM,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_embedding_dim = layer_embedding_dim
        self.scorer_dim = scorer_dim
        max_layer = max(spec.layer_indices) if spec.layer_indices else 0
        self.layer_embedding = nn.Embedding(max_layer + 1, layer_embedding_dim)
        input_dim = (spec.hidden_dim * 3) + spec.prior_dim + layer_embedding_dim
        self.network = nn.Sequential(nn.Linear(input_dim, scorer_dim), nn.GELU(), nn.Linear(scorer_dim, 1))

    def score_candidates(self, *, features: StageBHiddenStudentFeatures) -> torch.Tensor:
        validate_stageb_hidden_student_features(features, prior_dim=self.spec.prior_dim)
        layer_embeddings = self.layer_embedding(features.layer_indices.to(device=features.candidate_hidden.device, dtype=torch.long))
        active = features.active_summary.unsqueeze(1).expand_as(features.candidate_hidden)
        layers = layer_embeddings.unsqueeze(1).expand(-1, features.candidate_hidden.size(1), -1)
        interaction = features.candidate_hidden * active
        values = torch.cat((features.candidate_hidden, active, interaction, features.scalar_priors, layers), dim=-1)
        return self.network(values).squeeze(-1)

    def save_pretrained(self, output_dir: str | Path, metrics: Mapping[str, JsonReportValue]) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        config: dict[str, JsonReportValue] = {
            "checkpoint_schema": CHECKPOINT_SCHEMA,
            "hidden_dim": self.spec.hidden_dim,
            "prior_dim": self.spec.prior_dim,
            "layer_embedding_dim": self.layer_embedding_dim,
            "scorer_dim": self.scorer_dim,
            "layer_indices": list(self.spec.layer_indices),
            "uses_attention_at_inference": False,
            "uses_current_hidden_state_at_inference": True,
            "uses_fresh_candidate_state_at_inference": False,
            "feature_contract": list(FEATURE_CONTRACT),
        }
        (out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        (out / "train_metrics.json").write_text(json.dumps(dict(metrics), indent=2, sort_keys=True), encoding="utf-8")
        torch.save(self.state_dict(), out / "pytorch_model.bin")

    @classmethod
    def from_pretrained(cls, checkpoint_dir: str | Path, *, device: str | torch.device = "cpu") -> StageBHiddenStudentScorer:
        root = Path(checkpoint_dir)
        config = _load_config(root)
        model = cls(
            spec=StageBHiddenStudentSpec(
                hidden_dim=_config_int(config, "hidden_dim"),
                prior_dim=_config_int(config, "prior_dim"),
                layer_indices=_config_layer_indices(config),
            ),
            layer_embedding_dim=_config_int(config, "layer_embedding_dim"),
            scorer_dim=_config_int(config, "scorer_dim"),
        )
        state = torch.load(root / "pytorch_model.bin", map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model


def train_stageb_hidden_student(
    features: str | Path,
    out: str | Path,
    *,
    steps: int | None = None,
    epochs: int | None = None,
    batch_size: int = 1,
    device: str,
    seed: int = 0,
) -> dict[str, JsonReportValue]:
    train_epochs = _resolve_epochs(steps=steps, epochs=epochs)
    if batch_size != 1:
        raise RecordSchemaError("batch_size", "1", str(batch_size))
    torch.manual_seed(seed)
    batches = load_stageb_hidden_student_feature_batches(features)
    spec = _spec_from_batches(batches)
    scorer = StageBHiddenStudentScorer(spec=spec).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=0.003, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    final_loss = torch.tensor(0.0)
    optimizer_steps = 0
    for _epoch in range(train_epochs):
        losses: list[torch.Tensor] = []
        for index in torch.randperm(len(batches), generator=generator).tolist():
            batch = batches[int(index)]
            optimizer.zero_grad(set_to_none=True)
            pred = scorer.score_candidates(features=_features_to_device(batch.features, device))
            loss = stagea_student_loss(pred, batch.utility_raw.to(device), batch.observed_mask.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer_steps += 1
            losses.append(loss.detach())
        final_loss = torch.stack(losses).mean()
    metrics = _metrics_payload(batches, spec, epochs=train_epochs, optimizer_steps=optimizer_steps, batch_size=batch_size, loss=float(final_loss.detach().cpu()))
    scorer.cpu().save_pretrained(out, metrics)
    return metrics


def _features_to_device(features: StageBHiddenStudentFeatures, device: str) -> StageBHiddenStudentFeatures:
    return StageBHiddenStudentFeatures(
        candidate_hidden=features.candidate_hidden.to(device),
        active_summary=features.active_summary.to(device),
        scalar_priors=features.scalar_priors.to(device),
        layer_indices=features.layer_indices.to(device),
    )


def _spec_from_batches(batches: tuple[StageBHiddenStudentBatch, ...]) -> StageBHiddenStudentSpec:
    first = batches[0].features
    spec = StageBHiddenStudentSpec(
        hidden_dim=int(first.candidate_hidden.size(-1)),
        prior_dim=int(first.scalar_priors.size(-1)),
        layer_indices=tuple(int(item) for item in first.layer_indices.tolist()),
    )
    for batch in batches:
        features = batch.features
        if int(features.candidate_hidden.size(-1)) != spec.hidden_dim or int(features.scalar_priors.size(-1)) != spec.prior_dim:
            raise RecordSchemaError("hidden student feature dimensions", f"hidden={spec.hidden_dim} prior={spec.prior_dim}", str(tuple(features.candidate_hidden.shape)))
        if tuple(int(item) for item in features.layer_indices.tolist()) != spec.layer_indices:
            raise RecordSchemaError("layer_indices", str(spec.layer_indices), str(features.layer_indices.tolist()))
    return spec


def _resolve_epochs(*, steps: int | None, epochs: int | None) -> int:
    if epochs is not None and steps is not None:
        raise RecordSchemaError("train duration", "--epochs or --steps", "both")
    train_epochs = epochs if epochs is not None else steps
    if train_epochs is None:
        train_epochs = 20
    if train_epochs < 1:
        raise RecordSchemaError("epochs", ">= 1", str(train_epochs))
    return train_epochs


def _metrics_payload(
    batches: tuple[StageBHiddenStudentBatch, ...],
    spec: StageBHiddenStudentSpec,
    *,
    epochs: int,
    optimizer_steps: int,
    batch_size: int,
    loss: float,
) -> dict[str, JsonReportValue]:
    observed = torch.cat([batch.utility_raw.masked_select(batch.observed_mask) for batch in batches])
    total = sum(int(batch.observed_mask.numel()) for batch in batches)
    return {
        "stage": "B",
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "student_kind": "hidden_state_eviction",
        "epochs": epochs,
        "steps": epochs,
        "optimizer_steps": optimizer_steps,
        "batch_size": batch_size,
        "loss": loss,
        "label_count": len(batches),
        "observed_entry_count": int(observed.numel()),
        "unobserved_entry_count": total - int(observed.numel()),
        "negative_label_count": int((observed < 0).sum().item()),
        "hidden_dim": spec.hidden_dim,
        "prior_dim": spec.prior_dim,
        "layer_indices": list(spec.layer_indices),
        "uses_attention_at_inference": False,
        "uses_current_hidden_state_at_inference": True,
        "feature_contract": list(FEATURE_CONTRACT),
    }


def _load_config(root: Path) -> Mapping[str, JsonReportValue]:
    config_path = root / "config.json"
    weights_path = root / "pytorch_model.bin"
    if not config_path.exists():
        raise RecordSchemaError("student checkpoint config", "config.json", str(config_path))
    if not weights_path.exists():
        raise RecordSchemaError("student checkpoint weights", "pytorch_model.bin", str(weights_path))
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RecordSchemaError("student checkpoint config", "dict", type(raw).__name__)
    if raw.get("checkpoint_schema") != CHECKPOINT_SCHEMA:
        raise RecordSchemaError("checkpoint_schema", CHECKPOINT_SCHEMA, str(raw.get("checkpoint_schema")))
    return raw


def _config_int(config: Mapping[str, JsonReportValue], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecordSchemaError(key, "int", str(value))
    return value


def _config_layer_indices(config: Mapping[str, JsonReportValue]) -> tuple[int, ...]:
    raw = config.get("layer_indices")
    if not isinstance(raw, list) or not all(isinstance(item, int) and not isinstance(item, bool) for item in raw):
        raise RecordSchemaError("layer_indices", "list[int]", str(raw))
    return tuple(raw)
