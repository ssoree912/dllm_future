from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import torch
import torch.nn as nn

from .records import JsonValue, RecordSchemaError
from .stagea_retention_features import FEATURE_CONTRACT, StageARetentionFeatures, validate_stagea_retention_features

CHECKPOINT_SCHEMA: Final = "stagea_retention_student_v2"
DEFAULT_RETENTION_FEATURE_DIM: Final = 4
DEFAULT_LAYER_EMBEDDING_DIM: Final = 2
FORBIDDEN_INFERENCE_FEATURE_KEYS: Final = frozenset(
    ("attention", "attention_map", "attention_maps", "current_attention", "fresh_cache", "fresh_key_states", "fresh_value_states")
)


class StageARetentionStudentScorer(nn.Module):
    def __init__(self, *, feature_dim: int, layer_indices: tuple[int, ...], scorer_dim: int = 32) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.layer_indices = layer_indices
        self.scorer_dim = scorer_dim
        max_layer = max(layer_indices) if layer_indices else 0
        self.layer_embedding = nn.Embedding(max_layer + 1, DEFAULT_LAYER_EMBEDDING_DIM)
        self.network = nn.Sequential(
            nn.Linear(feature_dim + DEFAULT_LAYER_EMBEDDING_DIM, scorer_dim),
            nn.GELU(),
            nn.Linear(scorer_dim, 1),
        )

    def score_candidates(self, *, features: StageARetentionFeatures) -> torch.Tensor:
        validate_stagea_retention_student_features(features, feature_dim=self.feature_dim)
        layer_embeddings = self.layer_embedding(features.layer_indices.to(device=features.values.device, dtype=torch.long))
        expanded_layers = layer_embeddings.unsqueeze(1).expand(-1, features.values.size(1), -1)
        return self.network(torch.cat((features.values, expanded_layers), dim=-1)).squeeze(-1)

    def save_pretrained(self, output_dir: str | Path, metrics: Mapping[str, JsonValue] | None = None) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        config: dict[str, JsonValue | list[int] | list[str]] = {
            "checkpoint_schema": CHECKPOINT_SCHEMA,
            "feature_dim": self.feature_dim,
            "layer_embedding_dim": DEFAULT_LAYER_EMBEDDING_DIM,
            "scorer_dim": self.scorer_dim,
            "layer_indices": list(self.layer_indices),
            "uses_attention_at_inference": False,
            "uses_current_attention_at_inference": False,
            "uses_fresh_cache_at_inference": False,
            "uses_drift_features_at_inference": False,
            "feature_contract": list(FEATURE_CONTRACT),
            "forbidden_inference_features": sorted(FORBIDDEN_INFERENCE_FEATURE_KEYS),
        }
        (out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        if metrics is not None:
            (out / "train_metrics.json").write_text(json.dumps(dict(metrics), indent=2, sort_keys=True), encoding="utf-8")
        torch.save(self.state_dict(), out / "pytorch_model.bin")

    @classmethod
    def from_pretrained(cls, checkpoint_dir: str | Path, *, device: str | torch.device = "cpu") -> StageARetentionStudentScorer:
        root = Path(checkpoint_dir)
        config = _load_checkpoint_config(root)
        scorer = cls(
            feature_dim=_config_int(config, "feature_dim"),
            layer_indices=_config_layer_indices(config),
            scorer_dim=_config_int(config, "scorer_dim"),
        )
        state = torch.load(root / "pytorch_model.bin", map_location=device, weights_only=True)
        scorer.load_state_dict(state)
        scorer.to(device)
        scorer.eval()
        return scorer


def validate_stagea_retention_student_features(features: StageARetentionFeatures, *, feature_dim: int) -> None:
    validate_stagea_retention_features(features)
    if feature_dim != DEFAULT_RETENTION_FEATURE_DIM:
        raise RecordSchemaError("feature_dim", str(DEFAULT_RETENTION_FEATURE_DIM), str(feature_dim))
    if features.values.size(-1) != feature_dim:
        raise RecordSchemaError("stagea retention student features", f"rank 3 [..., {feature_dim}]", tuple(features.values.shape))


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
    if _config_int(raw, "feature_dim") != DEFAULT_RETENTION_FEATURE_DIM:
        raise RecordSchemaError("feature_dim", str(DEFAULT_RETENTION_FEATURE_DIM), str(raw.get("feature_dim")))
    if tuple(raw.get("feature_contract", ())) != FEATURE_CONTRACT:
        raise RecordSchemaError("feature_contract", str(FEATURE_CONTRACT), str(raw.get("feature_contract")))
    return raw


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
