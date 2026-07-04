from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeAlias

import torch

from .records import RecordSchemaError, load_artifact_payload
from .stageb_hidden_student_features import (
    ACTIVE_SUMMARY_KEY,
    CANDIDATE_HIDDEN_KEY,
    DEFAULT_PRIOR_DIM,
    FEATURE_SCHEMA_KEY,
    STAGEB_HIDDEN_STUDENT_FEATURE_SCHEMA,
)
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact, artifact_from_payload
from .stageb_refresh_payloads import StageBPayloadValue
from .stageb_refresh_teachers import assert_primary_student_trainable_finite

RealHiddenSummaryValue: TypeAlias = int | str | list[str]


class HiddenForwardOutput(Protocol):
    hidden_states: Sequence[torch.Tensor] | None


class HiddenForwardModel(Protocol):
    device: str | torch.device

    def __call__(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        output_hidden_states: bool,
        use_cache: bool,
        return_dict: bool,
    ) -> HiddenForwardOutput: ...


@dataclass(frozen=True, slots=True)
class RealHiddenFeatureConfig:
    labels: Path
    out: Path
    model_path: Path
    device: str
    dtype: str = "bfloat16"
    prior_dim: int = DEFAULT_PRIOR_DIM


def write_stageb_real_hidden_student_features(
    config: RealHiddenFeatureConfig,
) -> dict[str, RealHiddenSummaryValue]:
    model = _load_llada_model(config)
    return write_stageb_real_hidden_student_features_from_model(
        labels=config.labels,
        out=config.out,
        model=model,
        prior_dim=config.prior_dim,
    )


def write_stageb_real_hidden_student_features_from_model(
    *,
    labels: str | Path,
    out: str | Path,
    model: HiddenForwardModel,
    prior_dim: int = DEFAULT_PRIOR_DIM,
) -> dict[str, RealHiddenSummaryValue]:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.pt"):
        stale.unlink()
    written: list[Path] = []
    hidden_dims: set[int] = set()
    for label_path in _pt_paths(Path(labels)):
        artifact = artifact_from_payload(load_artifact_payload(label_path))
        candidate_hidden, active_summary = _real_hidden_features(artifact, model=model)
        payload = _compact_label_payload(artifact)
        payload.update(
            {
                FEATURE_SCHEMA_KEY: STAGEB_HIDDEN_STUDENT_FEATURE_SCHEMA,
                CANDIDATE_HIDDEN_KEY: candidate_hidden,
                ACTIVE_SUMMARY_KEY: active_summary,
                "hidden_dim": int(candidate_hidden.size(-1)),
                "prior_dim": int(prior_dim),
                "hidden_feature_source": "llada_forward_hidden_states",
                "hidden_layer_index_semantics": "outputs.hidden_states[layer_idx]",
            }
        )
        feature_path = out_dir / f"{label_path.stem}-real-hidden-student-features.pt"
        torch.save(payload, feature_path)
        hidden_dims.add(int(candidate_hidden.size(-1)))
        written.append(feature_path)
    if not written:
        raise RecordSchemaError("labels", "at least one finite Stage-B label", "empty")
    return {
        "stage": "B",
        "feature_schema": STAGEB_HIDDEN_STUDENT_FEATURE_SCHEMA,
        "feature_source": "llada_forward_hidden_states",
        "features_written": len(written),
        "hidden_dims": [str(item) for item in sorted(hidden_dims)],
        "paths_count": len(written),
    }


def _real_hidden_features(
    artifact: StageBRefreshDecisionArtifact,
    *,
    model: HiddenForwardModel,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert_primary_student_trainable_finite(artifact)
    input_ids = artifact.input_ids.to(device=model.device, dtype=torch.long).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
    with torch.no_grad():
        outputs = model(
            input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    hidden_states = outputs.hidden_states
    if hidden_states is None:
        raise RecordSchemaError("hidden_states", "model output_hidden_states", "missing")
    layer_hidden = _selected_layer_hidden(artifact.layer_indices, hidden_states)
    candidates = torch.tensor(
        tuple(item.position for item in artifact.candidate_positions),
        dtype=torch.long,
        device=layer_hidden.device,
    )
    active = torch.tensor(artifact.active_query_positions, dtype=torch.long, device=layer_hidden.device)
    candidate_hidden = layer_hidden.index_select(dim=1, index=candidates).detach().cpu()
    active_summary = layer_hidden.index_select(dim=1, index=active).mean(dim=1).detach().cpu()
    return candidate_hidden, active_summary


def _selected_layer_hidden(
    layer_indices: tuple[int, ...],
    hidden_states: Sequence[torch.Tensor],
) -> torch.Tensor:
    selected: list[torch.Tensor] = []
    for layer_idx in layer_indices:
        if layer_idx >= len(hidden_states):
            raise RecordSchemaError(
                "layer_indices",
                f"model hidden_states index < {len(hidden_states)}",
                str(layer_idx),
            )
        hidden = hidden_states[layer_idx]
        if hidden.dim() != 3 or hidden.size(0) != 1:
            raise RecordSchemaError("hidden_states", "shape [1, seq, hidden]", tuple(hidden.shape))
        selected.append(hidden[0])
    if not selected:
        raise RecordSchemaError("layer_indices", "at least one layer", "empty")
    return torch.stack(selected, dim=0)


def _compact_label_payload(artifact: StageBRefreshDecisionArtifact) -> dict[str, StageBPayloadValue]:
    return {key: value for key, value in artifact.to_payload().items() if not key.startswith("finite_")}


def _load_llada_model(config: RealHiddenFeatureConfig) -> HiddenForwardModel:
    from src.models import LLaDAModelLM

    model_path = _resolve_model_path(config.model_path)
    model = LLaDAModelLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=_torch_dtype(config.dtype),
        low_cpu_mem_usage=True,
    ).to(config.device)
    model.eval()
    return model


def _resolve_model_path(model_path: Path) -> Path:
    ref_path = model_path / "refs" / "main"
    if ref_path.exists():
        return model_path / "snapshots" / ref_path.read_text(encoding="utf-8").strip()
    return model_path


def _torch_dtype(dtype_name: str) -> torch.dtype:
    match dtype_name:
        case "bfloat16":
            return torch.bfloat16
        case "float16":
            return torch.float16
        case "float32":
            return torch.float32
        case unreachable:
            raise RecordSchemaError("dtype", "bfloat16|float16|float32", str(unreachable))


def _pt_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        paths = (path,) if path.suffix == ".pt" else ()
    elif path.exists():
        paths = tuple(sorted(path.rglob("*.pt")))
    else:
        raise RecordSchemaError("labels", "existing file or directory", str(path))
    if not paths:
        raise RecordSchemaError("labels", "at least one .pt file", str(path))
    return paths
