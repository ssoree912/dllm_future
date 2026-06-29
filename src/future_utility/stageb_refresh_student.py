from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Final, TypeAlias

import torch
import torch.nn as nn

from .records import JsonValue, RecordSchemaError
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_payloads import StageBPayloadValue
from .stageb_refresh_records import load_stageb_refresh_artifact
from .stageb_refresh_student_losses import stageb_refresh_student_loss

CHECKPOINT_SCHEMA: Final = "stageb_refresh_student_v1"
DEFAULT_FEATURE_DIM: Final = 15
DEFAULT_LAYER_EMBEDDING_DIM: Final = 2
MAX_DECISION_COST_FRACTION: Final = 0.05
SYNTHETIC_SAVED_REFRESH_SECONDS_PER_OBSERVED_ENTRY: Final = 0.2
FEATURE_CONTRACT: Final = (
    "token_state",
    "cache_age",
    "last_refresh_step",
    "absolute_position",
    "response_position",
    "block_index",
    "block_position",
    "local_mask_decoded_prefix",
    "local_mask_masked_suffix",
    "step_index",
    "previous_proxy_score",
    "online_exposure",
    "lagged_reader_sensitivity",
    "confidence_delta",
    "entropy_delta",
)
FORBIDDEN_INFERENCE_FEATURE_KEYS: Final = frozenset(
    {
        "attention_map",
        "attention_maps",
        "candidate_fresh_hidden",
        "candidate_fresh_key_states",
        "candidate_fresh_value_states",
        "fresh_candidate_hidden",
        "fresh_key_states",
        "fresh_value_states",
        "full_candidate_fresh_hidden",
    }
)
JsonReportValue: TypeAlias = JsonValue | list[str]


@dataclass(frozen=True, slots=True)
class StageBDecisionCost:
    decision_seconds: float
    saved_refresh_compute_seconds: float

    @property
    def fraction(self) -> float:
        if self.saved_refresh_compute_seconds <= 0.0:
            raise RecordSchemaError("saved_refresh_compute_seconds", "> 0", str(self.saved_refresh_compute_seconds))
        return self.decision_seconds / self.saved_refresh_compute_seconds


@dataclass(frozen=True, slots=True)
class StageBStudentFeatures:
    values: torch.Tensor
    layer_indices: torch.Tensor


@dataclass(frozen=True, slots=True)
class StageBStudentBatch:
    features: StageBStudentFeatures
    utility_raw: torch.Tensor
    observed_mask: torch.Tensor


class StageBRefreshStudentScorer(nn.Module):
    def __init__(self, *, feature_dim: int, layer_indices: tuple[int, ...], scorer_dim: int = 32) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.layer_indices = layer_indices
        max_layer = max(layer_indices) if layer_indices else 0
        self.layer_embedding = nn.Embedding(max_layer + 1, DEFAULT_LAYER_EMBEDDING_DIM)
        self.network = nn.Sequential(
            nn.Linear(feature_dim + DEFAULT_LAYER_EMBEDDING_DIM, scorer_dim),
            nn.GELU(),
            nn.Linear(scorer_dim, 1),
        )

    def score_candidates(self, *, features: StageBStudentFeatures) -> torch.Tensor:
        validate_stageb_student_features(features, feature_dim=self.feature_dim)
        layers = self.layer_embedding(features.layer_indices.to(device=features.values.device, dtype=torch.long))
        expanded_layers = layers.unsqueeze(1).expand(-1, features.values.size(1), -1)
        return self.network(torch.cat((features.values, expanded_layers), dim=-1)).squeeze(-1)

    def save_pretrained(self, output_dir: str | Path, metrics: Mapping[str, JsonReportValue]) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        config: dict[str, JsonReportValue] = {
            "checkpoint_schema": CHECKPOINT_SCHEMA,
            "feature_dim": self.feature_dim,
            "layer_indices": [str(layer) for layer in self.layer_indices],
            "uses_attention_at_inference": False,
            "uses_attention_maps_at_inference": False,
            "uses_fresh_candidate_state_at_inference": False,
            "feature_contract": list(FEATURE_CONTRACT),
            "forbidden_inference_features": sorted(FORBIDDEN_INFERENCE_FEATURE_KEYS),
        }
        (out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        (out / "train_metrics.json").write_text(json.dumps(dict(metrics), indent=2, sort_keys=True), encoding="utf-8")
        torch.save(self.state_dict(), out / "pytorch_model.bin")

    @classmethod
    def from_pretrained(cls, checkpoint_dir: str | Path, *, device: str | torch.device = "cpu") -> "StageBRefreshStudentScorer":
        root = Path(checkpoint_dir)
        config_path = root / "config.json"
        weights_path = root / "pytorch_model.bin"
        if not config_path.exists():
            raise RecordSchemaError("student checkpoint config", "config.json", str(config_path))
        if not weights_path.exists():
            raise RecordSchemaError("student checkpoint weights", "pytorch_model.bin", str(weights_path))
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RecordSchemaError("student checkpoint config", "valid JSON", str(config_path)) from exc
        if not isinstance(config, dict):
            raise RecordSchemaError("student checkpoint config", "dict", type(config).__name__)
        if config.get("checkpoint_schema") != CHECKPOINT_SCHEMA:
            raise RecordSchemaError("checkpoint_schema", CHECKPOINT_SCHEMA, str(config.get("checkpoint_schema")))
        if config.get("uses_attention_at_inference") is not False:
            raise RecordSchemaError("uses_attention_at_inference", "false", str(config.get("uses_attention_at_inference")))
        feature_dim = _config_int(config, "feature_dim")
        if feature_dim != DEFAULT_FEATURE_DIM:
            raise RecordSchemaError("feature_dim", str(DEFAULT_FEATURE_DIM), str(feature_dim))
        if tuple(config.get("feature_contract", ())) != FEATURE_CONTRACT:
            raise RecordSchemaError("feature_contract", str(list(FEATURE_CONTRACT)), str(config.get("feature_contract")))
        layer_indices = _config_layer_indices(config)
        scorer = cls(feature_dim=feature_dim, layer_indices=layer_indices)
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        scorer.load_state_dict(state_dict)
        scorer.to(device)
        scorer.eval()
        return scorer


def train_stageb_refresh_student(
    labels: str | Path,
    out: str | Path,
    *,
    steps: int | None = None,
    epochs: int | None = None,
    batch_size: int = 1,
    device: str,
    features_source: str,
    seed: int = 0,
) -> dict[str, JsonReportValue]:
    if features_source != "synthetic-smoke":
        raise RecordSchemaError("features_source", "synthetic-smoke", features_source)
    train_epochs = _resolve_epochs(steps=steps, epochs=epochs)
    if batch_size != 1:
        raise RecordSchemaError("batch_size", "1", str(batch_size))
    torch.manual_seed(seed)
    batches = load_stageb_student_batches(labels)
    layer_indices = tuple(int(item) for item in batches[0].features.layer_indices.tolist())
    scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=layer_indices).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=0.03, weight_decay=0.0)
    final_loss = torch.tensor(0.0)
    optimizer_steps = 0
    generator = torch.Generator().manual_seed(seed)
    for _epoch in range(train_epochs):
        epoch_losses: list[torch.Tensor] = []
        for index in torch.randperm(len(batches), generator=generator).tolist():
            batch = batches[int(index)]
            optimizer.zero_grad(set_to_none=True)
            features = _features_to_device(batch.features, device)
            pred = scorer.score_candidates(features=features)
            loss = stageb_refresh_student_loss(pred, batch.utility_raw.to(device), batch.observed_mask.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer_steps += 1
            epoch_losses.append(loss.detach())
        final_loss = torch.stack(epoch_losses).mean()
    scorer.eval()
    cost = validate_stageb_student_inference_cost(_measure_decision_cost(scorer, batches[0]))
    metrics = _metrics_payload(
        batches,
        epochs=train_epochs,
        optimizer_steps=optimizer_steps,
        batch_size=batch_size,
        loss=float(final_loss.detach().cpu()),
        cost=cost,
    )
    scorer.cpu().save_pretrained(out, metrics)
    return metrics


def validate_stageb_student_feature_payload(payload: Mapping[str, StageBPayloadValue]) -> None:
    leaked = FORBIDDEN_INFERENCE_FEATURE_KEYS.intersection(payload.keys())
    if leaked:
        raise RecordSchemaError("stageb student inference features", "cheap deployable features only", ",".join(sorted(leaked)))


def build_stageb_student_features(artifact: StageBRefreshDecisionArtifact) -> StageBStudentFeatures:
    validate_stageb_student_feature_payload(artifact.to_payload())
    return _build_features(artifact)


def validate_stageb_student_inference_cost(cost: StageBDecisionCost) -> StageBDecisionCost:
    if cost.fraction > MAX_DECISION_COST_FRACTION:
        raise RecordSchemaError("decision_cost_fraction_of_saved_refresh_compute", "<= 0.05", f"{cost.fraction:.6f}")
    return cost


def load_stageb_student_batches(root: str | Path) -> tuple[StageBStudentBatch, ...]:
    batches = tuple(_batch_from_path(path) for path in sorted(Path(root).rglob("*.pt")))
    if not batches:
        raise RecordSchemaError("labels", "at least one Stage-B refresh label .pt", str(root))
    if sum(int(batch.observed_mask.sum().item()) for batch in batches) == 0:
        raise RecordSchemaError("observed_mask", "at least one observed label", "all false")
    return batches


def validate_stageb_student_features(features: StageBStudentFeatures, *, feature_dim: int) -> None:
    if features.values.dim() != 3 or features.values.size(-1) != feature_dim:
        raise RecordSchemaError("stageb student features", f"rank 3 [..., {feature_dim}]", tuple(features.values.shape))
    if features.layer_indices.shape != (features.values.size(0),):
        raise RecordSchemaError("layer_indices", str((features.values.size(0),)), tuple(features.layer_indices.shape))
    if not torch.is_floating_point(features.values):
        raise RecordSchemaError("stageb student features", "floating tensor", str(features.values.dtype))


def _resolve_epochs(*, steps: int | None, epochs: int | None) -> int:
    if epochs is not None and steps is not None:
        raise RecordSchemaError("train duration", "--epochs or --steps", "both")
    train_epochs = epochs if epochs is not None else steps
    if train_epochs is None:
        train_epochs = 20
    if train_epochs < 1:
        raise RecordSchemaError("epochs", ">= 1", str(train_epochs))
    return train_epochs


def _batch_from_path(path: Path) -> StageBStudentBatch:
    artifact = load_stageb_refresh_artifact(path)
    return StageBStudentBatch(
        features=build_stageb_student_features(artifact),
        utility_raw=artifact.utility_raw,
        observed_mask=artifact.observed_mask,
    )


def _build_features(artifact: StageBRefreshDecisionArtifact) -> StageBStudentFeatures:
    rows = [_candidate_features(artifact, layer, candidate_index) for layer in range(len(artifact.layer_indices)) for candidate_index in range(len(artifact.candidate_positions))]
    values = torch.tensor(rows, dtype=torch.float32).view(len(artifact.layer_indices), len(artifact.candidate_positions), DEFAULT_FEATURE_DIM)
    return StageBStudentFeatures(values=values, layer_indices=torch.tensor(artifact.layer_indices, dtype=torch.long))


def _candidate_features(artifact: StageBRefreshDecisionArtifact, layer: int, candidate_index: int) -> tuple[float, ...]:
    candidate = artifact.candidate_positions[candidate_index]
    seq_len = max(int(artifact.input_ids.numel()), 1)
    response_pos = max(candidate.position - artifact.prompt_len, 0)
    max_token = max(float(artifact.input_ids.max().item()), 1.0)
    proxy = artifact.proxy_metadata
    active_distance = min(abs(candidate.position - pos) for pos in artifact.active_query_positions) / float(seq_len)
    return (
        float(artifact.input_ids[candidate.position].item()) / max_token,
        float(artifact.mixed_cache_state.cache_age[layer, candidate_index].item()) / float(artifact.decision_step + layer + 1),
        float(artifact.mixed_cache_state.last_refresh_step[layer, candidate_index].item()) / float(artifact.decision_step + 1),
        float(candidate.position) / float(seq_len),
        float(response_pos) / float(seq_len),
        float(artifact.block_index),
        float(response_pos % max(len(artifact.candidate_positions), 1)) / float(max(len(artifact.candidate_positions), 1)),
        1.0 if candidate.region == "decoded_prefix" else 0.0,
        1.0 if candidate.region == "masked_suffix" else 0.0,
        float(artifact.decision_step),
        _metadata_float(proxy, "online_product_mean", "lagged_attention_mean"),
        _metadata_float(proxy, "online_changed_context_exposure_mean", "candidate_count"),
        _metadata_float(proxy, "online_lagged_reader_sensitivity_mean", "lagged_attention_mean"),
        _metadata_float(proxy, "confidence_delta_mean", "decision_step"),
        _metadata_float(proxy, "entropy_delta_mean", "candidate_count") + active_distance,
    )


def _metadata_float(metadata: Mapping[str, JsonValue], primary: str, fallback: str) -> float:
    value = metadata.get(primary, metadata.get(fallback, 0.0))
    if isinstance(value, bool) or isinstance(value, str):
        return 0.0
    return float(value)


def _config_int(config: Mapping[str, JsonValue], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecordSchemaError(key, "int", str(value))
    return value


def _config_layer_indices(config: Mapping[str, JsonValue]) -> tuple[int, ...]:
    raw = config.get("layer_indices")
    if not isinstance(raw, list) or not raw:
        raise RecordSchemaError("layer_indices", "non-empty list", str(raw))
    layers: list[int] = []
    for item in raw:
        if isinstance(item, str):
            try:
                layers.append(int(item))
            except ValueError as exc:
                raise RecordSchemaError("layer_indices", "list[int|str-int]", str(raw)) from exc
        elif isinstance(item, int) and not isinstance(item, bool):
            layers.append(item)
        else:
            raise RecordSchemaError("layer_indices", "list[int|str]", str(raw))
    return tuple(layers)


def _features_to_device(features: StageBStudentFeatures, device: str) -> StageBStudentFeatures:
    return StageBStudentFeatures(values=features.values.to(device), layer_indices=features.layer_indices.to(device))


def _measure_decision_cost(scorer: StageBRefreshStudentScorer, batch: StageBStudentBatch) -> StageBDecisionCost:
    scorer_device = str(next(scorer.parameters()).device)
    features = _features_to_device(batch.features, scorer_device)
    with torch.no_grad():
        scorer.score_candidates(features=features)
        start = perf_counter()
        scorer.score_candidates(features=features)
        elapsed = perf_counter() - start
    observed = max(int(batch.observed_mask.sum().item()), 1)
    saved = float(observed) * SYNTHETIC_SAVED_REFRESH_SECONDS_PER_OBSERVED_ENTRY
    return StageBDecisionCost(decision_seconds=elapsed, saved_refresh_compute_seconds=saved)


def _metrics_payload(
    batches: tuple[StageBStudentBatch, ...],
    *,
    epochs: int,
    optimizer_steps: int,
    batch_size: int,
    loss: float,
    cost: StageBDecisionCost,
) -> dict[str, JsonReportValue]:
    observed_values = torch.cat([batch.utility_raw.masked_select(batch.observed_mask) for batch in batches])
    total_entries = sum(int(batch.observed_mask.numel()) for batch in batches)
    observed_count = int(observed_values.numel())
    return {
        "stage": "B",
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "epochs": epochs,
        "steps": epochs,
        "optimizer_steps": optimizer_steps,
        "batch_size": batch_size,
        "loss": loss,
        "label_count": len(batches),
        "observed_entry_count": observed_count,
        "unobserved_entry_count": total_entries - observed_count,
        "negative_label_count": int((observed_values < 0).sum().item()),
        "uses_attention_at_inference": False,
        "decision_cost_seconds": cost.decision_seconds,
        "saved_refresh_compute_seconds": cost.saved_refresh_compute_seconds,
        "decision_cost_fraction_of_saved_refresh_compute": cost.fraction,
        "feature_contract": list(FEATURE_CONTRACT),
    }
