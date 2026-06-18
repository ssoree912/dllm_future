from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from typing_extensions import assert_never

from .ablation_metrics import LogitComparison, compare_logits
from .cache_budget import topk_keep_indices_by_count, validate_keep_count
from .evaluate_ablation import (
    ForwardModel,
    LayerPolicy,
    _forward_masked_logits,
    _load_artifacts,
    _mask_token_id,
    _selected_paths,
    _stable_seed,
)
from .llada_backend import _load_model_and_tokenizer
from .oracle_decode import OracleDecodeConfig
from .records import JsonValue, RecordSchemaError, TeacherLabelArtifact
from .teachers import TeacherName


@dataclass(frozen=True, slots=True)
class BudgetAblationConfig:
    labels_root: Path
    model_path: str
    model_name: str
    device: str
    dtype: str
    limit: int
    keep_count: int
    seed: int = 42
    layer_policy: LayerPolicy = LayerPolicy.MEAN


@dataclass(frozen=True, slots=True)
class BudgetAblationSummary:
    method: str
    keep_count: int
    samples: int
    avg_kept_candidates: float
    avg_effective_retention: float
    kl_full_to_ablated: float
    target_logprob_drop: float
    argmax_flip_rate: float
    confirmed_argmax_match_rate: float

    def to_jsonable(self) -> dict[str, JsonValue]:
        return {
            "method": self.method,
            "keep_count": self.keep_count,
            "samples": self.samples,
            "avg_kept_candidates": self.avg_kept_candidates,
            "avg_effective_retention": self.avg_effective_retention,
            "kl_full_to_ablated": self.kl_full_to_ablated,
            "target_logprob_drop": self.target_logprob_drop,
            "argmax_flip_rate": self.argmax_flip_rate,
            "confirmed_argmax_match_rate": self.confirmed_argmax_match_rate,
        }


def evaluate_budget_ablation(config: BudgetAblationConfig) -> list[BudgetAblationSummary]:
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
    attention_artifacts = _load_artifacts(config.labels_root, teacher=TeacherName.ATTENTION, paths=paths)
    summaries = [_full_origin_summary(attention_artifacts, keep_count=config.keep_count)]
    for method in ("prefix_first", "random"):
        summaries.append(
            _summary_for_artifacts(
                method,
                attention_artifacts,
                model,
                mask_token_id,
                keep_count=config.keep_count,
                seed=config.seed,
                layer_policy=config.layer_policy,
            )
        )
    for teacher in TeacherName:
        summaries.append(
            _summary_for_artifacts(
                teacher.value,
                _load_artifacts(config.labels_root, teacher=teacher, paths=paths),
                model,
                mask_token_id,
                keep_count=config.keep_count,
                seed=config.seed,
                layer_policy=config.layer_policy,
            )
        )
    return summaries


def budget_summaries_to_jsonable(
    summaries: Sequence[BudgetAblationSummary],
    *,
    layer_policy: LayerPolicy,
) -> list[dict[str, JsonValue]]:
    return [{**summary.to_jsonable(), "layer_policy": layer_policy.value} for summary in summaries]


def teacher_keep_indices_by_count(
    teacher_norm: torch.Tensor,
    *,
    keep_count: int,
    layer_policy: LayerPolicy,
) -> torch.Tensor:
    match layer_policy:
        case LayerPolicy.MEAN:
            return topk_keep_indices_by_count(teacher_norm.mean(dim=0, keepdim=True), keep_count=keep_count)[0]
        case LayerPolicy.LAST:
            return topk_keep_indices_by_count(teacher_norm[-1:, :], keep_count=keep_count)[0]
        case LayerPolicy.PER_LAYER_MEAN:
            per_layer = topk_keep_indices_by_count(teacher_norm, keep_count=keep_count)
            votes = torch.zeros_like(teacher_norm, dtype=torch.float32).scatter_(dim=-1, index=per_layer, value=1.0)
            return topk_keep_indices_by_count(votes.mean(dim=0, keepdim=True), keep_count=keep_count)[0]
        case unreachable:
            assert_never(unreachable)


def _validate_config(config: BudgetAblationConfig) -> None:
    if config.limit <= 0:
        raise RecordSchemaError("limit", "> 0", str(config.limit))
    validate_keep_count(config.keep_count)


def _full_origin_summary(
    artifacts: Sequence[TeacherLabelArtifact],
    *,
    keep_count: int,
) -> BudgetAblationSummary:
    comparisons = [
        compare_logits(
            full_logits=artifact.logits_full,
            ablated_logits=artifact.logits_full,
            confirmed_token_ids=artifact.confirmed_token_ids,
        )
        for artifact in artifacts
    ]
    kept_counts = [float(artifact.candidate_indices.numel()) for artifact in artifacts]
    effective_retentions = [1.0 for _artifact in artifacts]
    return _mean_summary(
        "full_origin",
        keep_count=keep_count,
        comparisons=comparisons,
        kept_counts=kept_counts,
        effective_retentions=effective_retentions,
    )


def _summary_for_artifacts(
    method: str,
    artifacts: Sequence[TeacherLabelArtifact],
    model: ForwardModel,
    mask_token_id: int,
    *,
    keep_count: int,
    seed: int,
    layer_policy: LayerPolicy,
) -> BudgetAblationSummary:
    comparisons: list[LogitComparison] = []
    kept_counts: list[float] = []
    effective_retentions: list[float] = []
    for artifact in artifacts:
        keep_indices = _keep_indices(
            artifact,
            method=method,
            keep_count=keep_count,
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
        effective_retentions.append(float(keep_indices.numel()) / float(artifact.candidate_indices.numel()))
    return _mean_summary(
        method,
        keep_count=keep_count,
        comparisons=comparisons,
        kept_counts=kept_counts,
        effective_retentions=effective_retentions,
    )


def _keep_indices(
    artifact: TeacherLabelArtifact,
    *,
    method: str,
    keep_count: int,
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
        case "attention" | "gradient" | "loo":
            return teacher_keep_indices_by_count(
                artifact.teacher_norm,
                keep_count=keep_count,
                layer_policy=layer_policy,
            )
        case unreachable:
            raise RecordSchemaError("ablation method", "prefix_first|random|attention|gradient|loo", unreachable)
    return topk_keep_indices_by_count(scores, keep_count=keep_count)[0]


def _mean_summary(
    method: str,
    *,
    keep_count: int,
    comparisons: Sequence[LogitComparison],
    kept_counts: Sequence[float],
    effective_retentions: Sequence[float],
) -> BudgetAblationSummary:
    if not comparisons:
        raise RecordSchemaError("comparisons", "non-empty", "empty")
    return BudgetAblationSummary(
        method=method,
        keep_count=keep_count,
        samples=len(comparisons),
        avg_kept_candidates=sum(kept_counts) / len(kept_counts),
        avg_effective_retention=sum(effective_retentions) / len(effective_retentions),
        kl_full_to_ablated=sum(item.kl_full_to_ablated for item in comparisons) / len(comparisons),
        target_logprob_drop=sum(item.target_logprob_drop for item in comparisons) / len(comparisons),
        argmax_flip_rate=sum(item.argmax_flip_rate for item in comparisons) / len(comparisons),
        confirmed_argmax_match_rate=sum(item.confirmed_argmax_match_rate for item in comparisons) / len(comparisons),
    )
