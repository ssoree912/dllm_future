from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

from typing_extensions import assert_never

import torch

from .ablation_metrics import (
    AblationSummary,
    LogitComparison,
    compare_logits,
    masked_input_for_keep_indices,
    mean_summary,
)
from .llada_backend import _load_model_and_tokenizer
from .oracle_decode import OracleDecodeConfig
from .records import JsonValue, RecordSchemaError, TeacherLabelArtifact, load_teacher_artifact
from .teachers import TeacherName, topk_keep_indices, validate_retention


class LayerPolicy(str, Enum):
    MEAN = "mean"
    LAST = "last"
    PER_LAYER_MEAN = "per-layer-mean"


class LogitsOutput(Protocol):
    logits: torch.Tensor


class ForwardModel(Protocol):
    device: torch.device

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool,
        output_attentions: bool,
        use_cache: bool,
    ) -> LogitsOutput: ...


class MaskTokenizer(Protocol):
    mask_token_id: int | None


@dataclass(frozen=True, slots=True)
class AblationEvalConfig:
    labels_root: Path
    model_path: str
    model_name: str
    device: str
    dtype: str
    limit: int
    retentions: tuple[float, ...]
    seed: int = 42
    layer_policy: LayerPolicy = LayerPolicy.MEAN


def evaluate_ablation(config: AblationEvalConfig) -> list[AblationSummary]:
    _validate_config(config)
    model, tokenizer = _load_model_and_tokenizer(
        model_path=config.model_path,
        config=OracleDecodeConfig(
            backend="llada",
            model_path=config.model_path,
            model_name=config.model_name,
            device=config.device,
            dtype=config.dtype,
            attention_impl="eager",
        ),
    )
    mask_token_id = _mask_token_id(tokenizer)
    paths = _selected_paths(config.labels_root, limit=config.limit)
    summaries: list[AblationSummary] = []
    for retention in config.retentions:
        summaries.append(_full_origin_summary(paths, config.labels_root, retention=retention))
        summaries.extend(_baseline_summaries(paths, config.labels_root, model, mask_token_id, retention, config.seed))
        for teacher in TeacherName:
            artifacts = _load_artifacts(config.labels_root, teacher=teacher, paths=paths)
            summaries.append(
                _summary_for_artifacts(
                    teacher.value,
                    artifacts,
                    model,
                    mask_token_id,
                    retention=retention,
                    layer_policy=config.layer_policy,
                )
            )
    return summaries


def ablation_summaries_to_jsonable(
    summaries: Sequence[AblationSummary],
    *,
    layer_policy: LayerPolicy,
) -> list[dict[str, JsonValue]]:
    return [{**summary.to_jsonable(), "layer_policy": layer_policy.value} for summary in summaries]


def _validate_config(config: AblationEvalConfig) -> None:
    if config.limit <= 0:
        raise RecordSchemaError("limit", "> 0", str(config.limit))
    if not config.retentions:
        raise RecordSchemaError("retentions", "non-empty", "empty")
    for retention in config.retentions:
        validate_retention(retention)


def _mask_token_id(tokenizer: MaskTokenizer) -> int:
    mask_token_id = tokenizer.mask_token_id
    if mask_token_id is None:
        raise RecordSchemaError("mask_token_id", "tokenizer mask token", "missing")
    return int(mask_token_id)


def _selected_paths(labels_root: Path, *, limit: int) -> tuple[Path, ...]:
    paths = tuple(sorted((labels_root / "labels_attention").glob("*.pt"))[:limit])
    if not paths:
        raise RecordSchemaError("labels_attention", "at least one label artifact", str(labels_root))
    return paths


def _full_origin_summary(paths: Sequence[Path], labels_root: Path, *, retention: float) -> AblationSummary:
    artifacts = _load_artifacts(labels_root, teacher=TeacherName.ATTENTION, paths=paths)
    comparisons = [
        compare_logits(
            full_logits=artifact.logits_full,
            ablated_logits=artifact.logits_full,
            confirmed_token_ids=artifact.confirmed_token_ids,
        )
        for artifact in artifacts
    ]
    candidates = [float(artifact.candidate_indices.numel()) for artifact in artifacts]
    return AblationSummary(
        method="full_origin",
        retention=retention,
        samples=len(artifacts),
        avg_kept_candidates=sum(candidates) / len(candidates),
        kl_full_to_ablated=0.0,
        target_logprob_drop=0.0,
        argmax_flip_rate=0.0,
        confirmed_argmax_match_rate=sum(item.confirmed_argmax_match_rate for item in comparisons) / len(comparisons),
    )


def _baseline_summaries(
    paths: Sequence[Path],
    labels_root: Path,
    model: ForwardModel,
    mask_token_id: int,
    retention: float,
    seed: int,
) -> list[AblationSummary]:
    artifacts = _load_artifacts(labels_root, teacher=TeacherName.ATTENTION, paths=paths)
    return [
        _summary_for_artifacts("prefix_first", artifacts, model, mask_token_id, retention=retention, seed=seed),
        _summary_for_artifacts("random", artifacts, model, mask_token_id, retention=retention, seed=seed),
    ]


def _summary_for_artifacts(
    method: str,
    artifacts: Sequence[TeacherLabelArtifact],
    model: ForwardModel,
    mask_token_id: int,
    *,
    retention: float,
    seed: int = 42,
    layer_policy: LayerPolicy = LayerPolicy.MEAN,
) -> AblationSummary:
    comparisons: list[LogitComparison] = []
    kept_counts: list[float] = []
    for artifact in artifacts:
        keep_indices = _keep_indices(
            artifact,
            method=method,
            retention=retention,
            seed=seed,
            layer_policy=layer_policy,
        )
        ablated_logits = _forward_masked_logits(model, artifact, keep_indices=keep_indices, mask_token_id=mask_token_id)
        comparisons.append(
            compare_logits(
                full_logits=artifact.logits_full,
                ablated_logits=ablated_logits,
                confirmed_token_ids=artifact.confirmed_token_ids,
            )
        )
        kept_counts.append(float(keep_indices.numel()))
    return mean_summary(method, retention=retention, comparisons=comparisons, kept_counts=kept_counts)


def _keep_indices(
    artifact: TeacherLabelArtifact,
    *,
    method: str,
    retention: float,
    seed: int,
    layer_policy: LayerPolicy,
) -> torch.Tensor:
    candidate_count = int(artifact.candidate_indices.numel())
    match method:
        case "prefix_first":
            scores = torch.arange(candidate_count, 0, -1, dtype=torch.float32).unsqueeze(0)
        case "random":
            generator = torch.Generator().manual_seed(_stable_seed(artifact.sample_id, seed=seed))
            scores = torch.rand((1, candidate_count), generator=generator)
            return topk_keep_indices(scores, retention=retention)[0]
        case "attention" | "gradient" | "loo":
            return _teacher_keep_indices(artifact.teacher_norm, retention=retention, layer_policy=layer_policy)
        case unreachable:
            raise RecordSchemaError("ablation method", "prefix_first|random|attention|gradient|loo", unreachable)
    return topk_keep_indices(scores, retention=retention)[0]


def _teacher_keep_indices(
    teacher_norm: torch.Tensor,
    *,
    retention: float,
    layer_policy: LayerPolicy,
) -> torch.Tensor:
    match layer_policy:
        case LayerPolicy.MEAN:
            scores = teacher_norm.mean(dim=0, keepdim=True)
            return topk_keep_indices(scores, retention=retention)[0]
        case LayerPolicy.LAST:
            return topk_keep_indices(teacher_norm[-1:, :], retention=retention)[0]
        case LayerPolicy.PER_LAYER_MEAN:
            per_layer = topk_keep_indices(teacher_norm, retention=retention)
            votes = torch.zeros_like(teacher_norm, dtype=torch.float32).scatter_(dim=-1, index=per_layer, value=1.0)
            scores = votes.mean(dim=0, keepdim=True)
            return topk_keep_indices(scores, retention=retention)[0]
        case unreachable:
            assert_never(unreachable)


def _stable_seed(sample_id: str, *, seed: int) -> int:
    digest = hashlib.sha1(f"{seed}:{sample_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _forward_masked_logits(
    model: ForwardModel,
    artifact: TeacherLabelArtifact,
    *,
    keep_indices: torch.Tensor,
    mask_token_id: int,
) -> torch.Tensor:
    masked = masked_input_for_keep_indices(
        input_ids=artifact.input_ids,
        candidate_indices=artifact.candidate_indices,
        keep_indices=keep_indices,
        mask_token_id=mask_token_id,
    ).to(model.device)
    input_ids = masked.unsqueeze(0)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=model.device)
    decode_indices = artifact.decode_indices.to(model.device, dtype=torch.long)
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            output_attentions=False,
            use_cache=False,
        )
    return outputs.logits[0, decode_indices].detach().cpu()


def _load_artifacts(labels_root: Path, *, teacher: TeacherName, paths: Sequence[Path]) -> list[TeacherLabelArtifact]:
    directory = labels_root / f"labels_{teacher.value}"
    artifacts = [load_teacher_artifact(directory / path.name) for path in paths]
    if not artifacts:
        raise RecordSchemaError("teacher artifacts", "non-empty", str(directory))
    return artifacts
