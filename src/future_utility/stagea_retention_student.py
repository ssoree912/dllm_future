from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Final, TypeAlias

import torch
import torch.nn as nn

from .records import JsonValue, RecordSchemaError
from .stagea_retention_features import (
    FEATURE_CONTRACT,
    StageARetentionFeatureBatch,
    StageARetentionFeatures,
    load_stagea_retention_feature_batches,
    validate_stagea_retention_features,
)
from .stagea_student_losses import listwise_kl_loss, pairwise_rank_loss, topk_boundary_loss

CHECKPOINT_SCHEMA: Final = "stagea_retention_student_v1"
DEFAULT_RETENTION_FEATURE_DIM: Final = 8
DEFAULT_LAYER_EMBEDDING_DIM: Final = 2
MAX_DECISION_COST_FRACTION: Final = 0.05
SYNTHETIC_SAVED_RETENTION_SECONDS_PER_OBSERVED_ENTRY: Final = 0.2
FORBIDDEN_INFERENCE_FEATURE_KEYS: Final = frozenset(
    ("attention", "attention_map", "attention_maps", "current_attention", "current_attention_map", "current_attention_maps", "drift", "drift_score", "fresh_cache", "fresh_key_states", "fresh_keys", "fresh_kv", "fresh_value_states", "fresh_values")
)
JsonReportValue: TypeAlias = JsonValue | list[str]


@dataclass(frozen=True, slots=True)
class StageARetentionDecisionCost:
    decision_seconds: float
    saved_retention_compute_seconds: float

    @property
    def fraction(self) -> float:
        if self.saved_retention_compute_seconds <= 0.0:
            raise RecordSchemaError("saved_retention_compute_seconds", "> 0", str(self.saved_retention_compute_seconds))
        return self.decision_seconds / self.saved_retention_compute_seconds


class StageARetentionStudentScorer(nn.Module):
    def __init__(self, *, feature_dim: int, layer_indices: tuple[int, ...], scorer_dim: int = 32) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.layer_indices = layer_indices
        self.scorer_dim = scorer_dim
        max_layer = max(layer_indices) if layer_indices else 0
        self.layer_embedding = nn.Embedding(max_layer + 1, DEFAULT_LAYER_EMBEDDING_DIM)
        self.network = nn.Sequential(nn.Linear(feature_dim + DEFAULT_LAYER_EMBEDDING_DIM, scorer_dim), nn.GELU(), nn.Linear(scorer_dim, 1))

    def score_candidates(self, *, features: StageARetentionFeatures) -> torch.Tensor:
        validate_stagea_retention_student_features(features, feature_dim=self.feature_dim)
        layer_embeddings = self.layer_embedding(features.layer_indices.to(device=features.values.device, dtype=torch.long))
        expanded_layers = layer_embeddings.unsqueeze(1).expand(-1, features.values.size(1), -1)
        return self.network(torch.cat((features.values, expanded_layers), dim=-1)).squeeze(-1)

    def save_pretrained(self, output_dir: str | Path, metrics: Mapping[str, JsonReportValue] | None = None) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        config: dict[str, JsonReportValue | list[int]] = {
            "checkpoint_schema": CHECKPOINT_SCHEMA, "feature_dim": self.feature_dim, "layer_embedding_dim": DEFAULT_LAYER_EMBEDDING_DIM, "scorer_dim": self.scorer_dim, "layer_indices": list(self.layer_indices),
            "uses_attention_at_inference": False, "uses_current_attention_at_inference": False, "uses_fresh_cache_at_inference": False, "uses_drift_features_at_inference": False,
            "feature_contract": list(FEATURE_CONTRACT), "forbidden_inference_features": sorted(FORBIDDEN_INFERENCE_FEATURE_KEYS),
        }
        (out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        if metrics is not None:
            (out / "train_metrics.json").write_text(json.dumps(dict(metrics), indent=2, sort_keys=True), encoding="utf-8")
        torch.save(self.state_dict(), out / "pytorch_model.bin")

    @classmethod
    def from_pretrained(cls, checkpoint_dir: str | Path, *, device: str | torch.device = "cpu") -> StageARetentionStudentScorer:
        root = Path(checkpoint_dir)
        config = _load_checkpoint_config(root)
        scorer = cls(feature_dim=_config_int(config, "feature_dim"), layer_indices=_config_layer_indices(config), scorer_dim=_config_int(config, "scorer_dim"))
        state = torch.load(root / "pytorch_model.bin", map_location=device, weights_only=True)
        scorer.load_state_dict(state)
        scorer.to(device)
        scorer.eval()
        return scorer


def train_stagea_retention_student(
    features: str | Path,
    out: str | Path,
    *,
    steps: int | None = None,
    epochs: int | None = None,
    batch_size: int = 1,
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, JsonReportValue]:
    train_epochs = _resolve_epochs(steps=steps, epochs=epochs)
    if batch_size != 1:
        raise RecordSchemaError("batch_size", "1", str(batch_size))
    torch.manual_seed(seed)
    batches = load_stagea_retention_feature_batches(features)
    layer_indices = tuple(int(item) for item in batches[0].features.layer_indices.tolist())
    scorer = StageARetentionStudentScorer(feature_dim=DEFAULT_RETENTION_FEATURE_DIM, layer_indices=layer_indices, scorer_dim=32).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=0.03, weight_decay=0.0)
    final_loss = torch.tensor(0.0)
    optimizer_steps = 0
    generator = torch.Generator().manual_seed(seed)
    for _epoch in range(train_epochs):
        epoch_losses: list[torch.Tensor] = []
        for index in torch.randperm(len(batches), generator=generator).tolist():
            batch = batches[int(index)]
            optimizer.zero_grad(set_to_none=True)
            pred = scorer.score_candidates(features=_features_to_device(batch.features, device))
            loss = stagea_retention_student_loss(pred, batch.utility_raw.to(device), batch.observed_mask.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer_steps += 1
            epoch_losses.append(loss.detach())
        final_loss = torch.stack(epoch_losses).mean()
    scorer.eval()
    cost = validate_stagea_retention_student_inference_cost(_measure_decision_cost(scorer, batches[0]))
    metrics = _metrics_payload(batches, epochs=train_epochs, optimizer_steps=optimizer_steps, batch_size=batch_size, loss=float(final_loss.detach().cpu()), cost=cost)
    scorer.cpu().save_pretrained(out, metrics)
    return metrics


def evaluate_stagea_retention_student(checkpoint: str | Path, features: str | Path, *, retention: float) -> dict[str, JsonReportValue]:
    _validate_retention(retention)
    scorer = StageARetentionStudentScorer.from_pretrained(checkpoint)
    batches = load_stagea_retention_feature_batches(features)
    student_scores: list[float] = []
    random_scores: list[float] = []
    with torch.no_grad():
        for batch in batches:
            pred = scorer.score_candidates(features=batch.features)
            student_scores.append(_mean_topk_overlap(pred, batch.utility_raw, batch.observed_mask, retention))
            random_scores.append(_random_topk_overlap(batch.observed_mask, retention))
    payload = _metrics_payload(
        batches,
        epochs=0,
        optimizer_steps=0,
        batch_size=1,
        loss=0.0,
        cost=StageARetentionDecisionCost(decision_seconds=0.0, saved_retention_compute_seconds=1.0),
    )
    payload.update({"retention": float(retention), "student_topk_overlap": _mean(student_scores), "random_topk_overlap": _mean(random_scores)})
    return payload


def stagea_retention_student_loss(pred: torch.Tensor, target_raw: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
    return listwise_kl_loss(pred, target_raw, observed_mask) + (0.2 * pairwise_rank_loss(pred, target_raw, observed_mask)) + (0.2 * topk_boundary_loss(pred, target_raw, observed_mask, retention=0.5))


def validate_stagea_retention_student_features(features: StageARetentionFeatures, *, feature_dim: int) -> None:
    validate_stagea_retention_features(features)
    if feature_dim != DEFAULT_RETENTION_FEATURE_DIM: raise RecordSchemaError("feature_dim", str(DEFAULT_RETENTION_FEATURE_DIM), str(feature_dim))
    if features.values.size(-1) != feature_dim: raise RecordSchemaError("stagea retention student features", f"rank 3 [..., {feature_dim}]", tuple(features.values.shape))


def validate_stagea_retention_feature_contract(contract: tuple[str, ...] = FEATURE_CONTRACT) -> None:
    leaked = FORBIDDEN_INFERENCE_FEATURE_KEYS.intersection(contract)
    if leaked: raise RecordSchemaError("stagea retention inference features", "cheap deployable features only", ",".join(sorted(leaked)))


def validate_stagea_retention_student_inference_cost(cost: StageARetentionDecisionCost) -> StageARetentionDecisionCost:
    if cost.fraction > MAX_DECISION_COST_FRACTION: raise RecordSchemaError("decision_cost_fraction_of_saved_retention_compute", "<= 0.05", f"{cost.fraction:.6f}")
    return cost


def _load_checkpoint_config(root: Path) -> Mapping[str, JsonValue | list[int] | list[str]]:
    config_path = root / "config.json"
    weights_path = root / "pytorch_model.bin"
    if not config_path.exists():
        raise RecordSchemaError("student checkpoint config", "config.json", str(config_path))
    if not weights_path.exists():
        raise RecordSchemaError("student checkpoint weights", "pytorch_model.bin", str(weights_path))
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RecordSchemaError("checkpoint config", "dict", type(raw).__name__)
    if raw.get("checkpoint_schema") != CHECKPOINT_SCHEMA:
        raise RecordSchemaError("checkpoint_schema", CHECKPOINT_SCHEMA, str(raw.get("checkpoint_schema")))
    if raw.get("uses_attention_at_inference") is not False:
        raise RecordSchemaError("uses_attention_at_inference", "false", str(raw.get("uses_attention_at_inference")))
    if raw.get("uses_fresh_cache_at_inference") is not False:
        raise RecordSchemaError("uses_fresh_cache_at_inference", "false", str(raw.get("uses_fresh_cache_at_inference")))
    feature_dim = _config_int(raw, "feature_dim")
    if feature_dim != DEFAULT_RETENTION_FEATURE_DIM:
        raise RecordSchemaError("feature_dim", str(DEFAULT_RETENTION_FEATURE_DIM), str(feature_dim))
    if tuple(raw.get("feature_contract", ())) != FEATURE_CONTRACT:
        raise RecordSchemaError("feature_contract", str(FEATURE_CONTRACT), str(raw.get("feature_contract")))
    validate_stagea_retention_feature_contract(tuple(raw.get("feature_contract", ())))
    return raw


def _resolve_epochs(*, steps: int | None, epochs: int | None) -> int:
    if epochs is not None and steps is not None:
        raise RecordSchemaError("train duration", "--epochs or --steps", "both")
    train_epochs = epochs if epochs is not None else steps
    if train_epochs is None:
        train_epochs = 20
    if train_epochs < 1:
        raise RecordSchemaError("epochs", ">= 1", str(train_epochs))
    return train_epochs


def _config_int(config: Mapping[str, JsonValue | list[int] | list[str]], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecordSchemaError(key, "int", str(value))
    return value


def _config_layer_indices(config: Mapping[str, JsonValue | list[int] | list[str]]) -> tuple[int, ...]:
    raw = config.get("layer_indices")
    if not isinstance(raw, list) or not raw:
        raise RecordSchemaError("layer_indices", "non-empty list", str(raw))
    if any(isinstance(item, bool) or not isinstance(item, int | str) for item in raw):
        raise RecordSchemaError("layer_indices", "list[int|str]", str(raw))
    return tuple(int(item) for item in raw)


def _features_to_device(features: StageARetentionFeatures, device: str) -> StageARetentionFeatures:
    return StageARetentionFeatures(values=features.values.to(device), layer_indices=features.layer_indices.to(device), candidate_positions=features.candidate_positions.to(device), source_metadata=features.source_metadata)


def _measure_decision_cost(scorer: StageARetentionStudentScorer, batch: StageARetentionFeatureBatch) -> StageARetentionDecisionCost:
    scorer_device = str(next(scorer.parameters()).device)
    features = _features_to_device(batch.features, scorer_device)
    with torch.no_grad():
        scorer.score_candidates(features=features)
        start = perf_counter()
        scorer.score_candidates(features=features)
        elapsed = perf_counter() - start
    observed = max(int(batch.observed_mask.sum().item()), 1)
    saved = float(observed) * SYNTHETIC_SAVED_RETENTION_SECONDS_PER_OBSERVED_ENTRY
    return StageARetentionDecisionCost(decision_seconds=elapsed, saved_retention_compute_seconds=saved)


def _metrics_payload(
    batches: tuple[StageARetentionFeatureBatch, ...],
    *,
    epochs: int,
    optimizer_steps: int,
    batch_size: int,
    loss: float,
    cost: StageARetentionDecisionCost,
) -> dict[str, JsonReportValue]:
    observed_values = torch.cat([batch.utility_raw.masked_select(batch.observed_mask) for batch in batches])
    total_entries = sum(int(batch.observed_mask.numel()) for batch in batches)
    observed_count = int(observed_values.numel())
    return {
        "stage": "A", "student_kind": "retention", "checkpoint_schema": CHECKPOINT_SCHEMA, "epochs": epochs, "steps": epochs, "optimizer_steps": optimizer_steps, "batch_size": batch_size, "loss": loss,
        "label_count": len(batches), "observed_entry_count": observed_count, "unobserved_entry_count": total_entries - observed_count, "uses_attention_at_inference": False, "uses_fresh_cache_at_inference": False,
        "decision_cost_seconds": cost.decision_seconds, "saved_retention_compute_seconds": cost.saved_retention_compute_seconds, "decision_cost_fraction_of_saved_retention_compute": cost.fraction, "feature_contract": list(FEATURE_CONTRACT),
    }


def _mean_topk_overlap(pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor, retention: float) -> float:
    values: list[float] = []
    for row in range(pred.size(0)):
        mask = observed[row]
        if int(mask.sum()) == 0:
            continue
        keep = _keep_count(int(mask.sum()), retention)
        values.append(_overlap(pred[row].masked_select(mask), target[row].masked_select(mask), keep))
    return _mean(values)


def _random_topk_overlap(observed: torch.Tensor, retention: float) -> float:
    values: list[float] = []
    for row in range(observed.size(0)):
        width = int(observed[row].sum())
        if width > 0:
            values.append(float(_keep_count(width, retention)) / float(width))
    return _mean(values)


def _overlap(pred: torch.Tensor, target: torch.Tensor, keep: int) -> float:
    pred_top = set(torch.topk(pred, k=keep).indices.tolist())
    target_top = set(torch.topk(target, k=keep).indices.tolist())
    return float(len(pred_top.intersection(target_top))) / float(keep)


def _keep_count(width: int, retention: float) -> int:
    return max(1, min(width, math.ceil(width * retention)))


def _validate_retention(retention: float) -> None:
    if retention <= 0.0 or retention > 1.0: raise RecordSchemaError("retention", "(0, 1]", str(retention))


def _mean(values: list[float]) -> float:
    if not values: return 0.0
    return float(sum(values) / len(values))
