from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TypeAlias, assert_never

import torch

from .records import JsonValue, RecordSchemaError
from .stagea_retention_features import StageARetentionFeatures, validate_stagea_retention_features
from .stagea_retention_student import StageARetentionStudentScorer
from .stageb_refresh_baselines import write_baseline_status
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_policy_state import lagged_attention_score
from .stageb_refresh_records import load_stageb_refresh_artifact
from .stageb_refresh_scheduler_helpers import forced_refresh_positions, stable_score
from .stageb_refresh_student import StageBRefreshStudentScorer, StageBStudentFeatures, build_stageb_student_features
from .two_student_policy import TwoStudentPolicyConfig, select_retention_keep_mask

SchedulerJsonValue: TypeAlias = JsonValue | list[int] | list[str] | list[list[int]] | list[dict[str, JsonValue]]
StepJsonValue: TypeAlias = JsonValue | list[int] | list[list[int]]


class StageBSchedulerPolicy(StrEnum):
    ORACLE_T = "oracle-t"
    ORACLE_G = "oracle-g"
    MEASURED_PROXY = "measured-proxy"
    ONLINE_PROXY = "online-proxy"
    STUDENT = "student"
    TWO_STUDENT = "two-student"
    RANDOM = "random"
    PERIODIC = "periodic"
    DLLM_CACHE_LOCAL = "dllm-cache-local"
    D2CACHE_LOCAL = "d2cache-local"
    DENSE = "dense"
    VANILLA_DENSE = "vanilla-dense"


@dataclass(frozen=True, slots=True)
class StageBRefreshSchedulerConfig:
    policy: str
    budget: int
    threshold: float = 0.0
    period: int = 0
    seed: int = 0
    student_checkpoint: str | Path | None = None
    retention_checkpoint: str | Path | None = None
    retention_ratio: float | None = None
    retention_keep_count: int | None = None

    def __post_init__(self) -> None:
        policy = parse_scheduler_policy(self.policy)
        if self.budget < 0:
            raise RecordSchemaError("budget", "non-negative integer", str(self.budget))
        if self.period < 0:
            raise RecordSchemaError("period", "non-negative integer", str(self.period))
        if policy in (StageBSchedulerPolicy.STUDENT, StageBSchedulerPolicy.TWO_STUDENT) and (
            self.student_checkpoint is None or str(self.student_checkpoint) == ""
        ):
            raise RecordSchemaError("student-checkpoint", "required for policy student/two-student", "missing")
        if policy is StageBSchedulerPolicy.TWO_STUDENT:
            if self.retention_checkpoint is None or str(self.retention_checkpoint) == "":
                raise RecordSchemaError("retention-checkpoint", "required for policy two-student", "missing")
            if self.retention_ratio is None and self.retention_keep_count is None:
                raise RecordSchemaError("retention budget", "retention_ratio or retention_keep_count required for two-student", "missing")
            if self.retention_ratio is not None and self.retention_keep_count is not None:
                raise RecordSchemaError("retention budget", "exactly one of ratio/count", "both provided")


@dataclass(frozen=True, slots=True)
class StageBRefreshSchedulerStep:
    sample_id: str
    decision_step: int
    active_query_positions: tuple[int, ...]
    base_refresh_positions: tuple[int, ...]
    forced_refresh_positions: tuple[int, ...]
    selected_candidate_positions: tuple[int, ...]
    reused_negative_positions: tuple[int, ...]
    top_b_refresh_count: int
    candidate_refresh_count: int
    total_refresh_count: int
    full_refresh: bool
    cache_age_after: tuple[tuple[int, ...], ...]
    retained_candidate_positions: tuple[int, ...] | None = None
    dropped_candidate_positions: tuple[int, ...] | None = None
    refresh_subset_of_retained: bool | None = None
    aggregation_method: str | None = None

    def to_jsonable(self) -> dict[str, StepJsonValue]:
        result: dict[str, StepJsonValue] = {
            "sample_id": self.sample_id,
            "decision_step": self.decision_step,
            "active_query_positions": list(self.active_query_positions),
            "base_refresh_positions": list(self.base_refresh_positions),
            "forced_refresh_positions": list(self.forced_refresh_positions),
            "selected_candidate_positions": list(self.selected_candidate_positions),
            "reused_negative_positions": list(self.reused_negative_positions),
            "top_b_refresh_count": self.top_b_refresh_count,
            "candidate_refresh_count": self.candidate_refresh_count,
            "total_refresh_count": self.total_refresh_count,
            "full_refresh": self.full_refresh,
            "cache_age_after": [list(row) for row in self.cache_age_after],
        }
        if self.retained_candidate_positions is not None:
            result["retained_candidate_positions"] = list(self.retained_candidate_positions)
        if self.dropped_candidate_positions is not None:
            result["dropped_candidate_positions"] = list(self.dropped_candidate_positions)
        if self.refresh_subset_of_retained is not None:
            result["refresh_subset_of_retained"] = self.refresh_subset_of_retained
        if self.aggregation_method is not None:
            result["aggregation_method"] = self.aggregation_method
        return result


@dataclass(frozen=True, slots=True)
class StageBRefreshSchedulerReport:
    stage: str
    policy: str
    max_refresh_per_step: int
    max_candidate_refresh_per_step: int
    max_budgeted_candidate_refresh_per_step: int
    max_total_refresh_per_step: int
    decision_count: int
    policy_metrics: dict[str, JsonValue]
    steps: tuple[StageBRefreshSchedulerStep, ...]

    def to_jsonable(self) -> dict[str, SchedulerJsonValue]:
        return {
            "stage": self.stage,
            "policy": self.policy,
            "max_refresh_per_step": self.max_refresh_per_step,
            "max_candidate_refresh_per_step": self.max_candidate_refresh_per_step,
            "max_budgeted_candidate_refresh_per_step": self.max_budgeted_candidate_refresh_per_step,
            "max_total_refresh_per_step": self.max_total_refresh_per_step,
            "decision_count": self.decision_count,
            "policy_metrics": self.policy_metrics,
            "steps": [step.to_jsonable() for step in self.steps],
        }


def parse_scheduler_policy(policy: str) -> StageBSchedulerPolicy:
    try:
        return StageBSchedulerPolicy(policy)
    except ValueError as exc:
        allowed = "|".join(item.value for item in StageBSchedulerPolicy)
        raise RecordSchemaError("policy", allowed, policy) from exc


def run_refresh_scheduler(
    records: Sequence[StageBRefreshDecisionArtifact],
    config: StageBRefreshSchedulerConfig,
) -> StageBRefreshSchedulerReport:
    if not records:
        raise RecordSchemaError("trace", "at least one Stage-B refresh decision", "empty")
    policy = parse_scheduler_policy(config.policy)
    student_scorer = _load_student_scorer(config, policy)
    retention_scorer = _load_retention_scorer(config, policy)
    steps = tuple(_schedule_step(record, config, policy, student_scorer, retention_scorer) for record in records)
    top_b_total = sum(step.top_b_refresh_count for step in steps)
    candidate_total = sum(step.candidate_refresh_count for step in steps)
    total_refresh_total = sum(step.total_refresh_count for step in steps)
    negative_reused = sum(len(step.reused_negative_positions) for step in steps)
    active_fresh = all(set(step.active_query_positions).issubset(set(step.forced_refresh_positions)) for step in steps)
    max_candidate_refresh = max(step.candidate_refresh_count for step in steps)
    max_budgeted_candidate_refresh = max(step.top_b_refresh_count for step in steps)
    max_total_refresh = max(step.total_refresh_count for step in steps)
    full_refresh_candidate_total = sum(step.candidate_refresh_count for step in steps if step.full_refresh)
    return StageBRefreshSchedulerReport(
        stage="B",
        policy=policy.value,
        max_refresh_per_step=max_total_refresh,
        max_candidate_refresh_per_step=max_candidate_refresh,
        max_budgeted_candidate_refresh_per_step=max_budgeted_candidate_refresh,
        max_total_refresh_per_step=max_total_refresh,
        decision_count=len(steps),
        policy_metrics={
            policy.value: True,
            "candidate_budget_per_step": config.budget,
            "candidate_refresh_total": candidate_total,
            "budgeted_candidate_refresh_total": top_b_total,
            "actual_candidate_refresh_total": candidate_total,
            "full_refresh_candidate_refresh_total": full_refresh_candidate_total,
            "non_full_refresh_candidate_refresh_total": candidate_total - full_refresh_candidate_total,
            "total_refresh_total": total_refresh_total,
            "negative_reuse_count": negative_reused,
            "full_refresh_count": sum(1 for step in steps if step.full_refresh),
            "active_query_always_fresh": active_fresh,
        },
        steps=steps,
    )


def run_refresh_scheduler_from_path(
    trace: str | Path,
    config: StageBRefreshSchedulerConfig,
    out: str | Path,
) -> StageBRefreshSchedulerReport:
    report = run_refresh_scheduler(_load_records(Path(trace)), config)
    _write_json(Path(out), report.to_jsonable())
    return report


def _schedule_step(
    record: StageBRefreshDecisionArtifact,
    config: StageBRefreshSchedulerConfig,
    policy: StageBSchedulerPolicy,
    student_scorer: StageBRefreshStudentScorer | None,
    retention_scorer: StageARetentionStudentScorer | None = None,
) -> StageBRefreshSchedulerStep:
    if policy is StageBSchedulerPolicy.TWO_STUDENT:
        assert student_scorer is not None and retention_scorer is not None
        return _schedule_two_student_step(record, config, student_scorer, retention_scorer)
    scores = _candidate_scores(record, config, policy, student_scorer)
    selected_indices = _selected_indices(record, scores, config)
    full_refresh = config.period > 0 and record.decision_step % config.period == 0
    if full_refresh:
        selected_indices = tuple(range(len(record.candidate_positions)))
        top_b_count = min(config.budget, len(record.candidate_positions))
    else:
        top_b_count = len(selected_indices)
    selected_positions = tuple(record.candidate_positions[index].position for index in selected_indices)
    negative_reused = tuple(
        record.candidate_positions[index].position
        for index, score in enumerate(scores.tolist())
        if score < 0.0 and index not in selected_indices
    )
    forced_positions = forced_refresh_positions(record)
    total_refresh_count = len({*selected_positions, *forced_positions})
    return StageBRefreshSchedulerStep(
        sample_id=record.sample_id,
        decision_step=record.decision_step,
        active_query_positions=record.active_query_positions,
        base_refresh_positions=record.base_refresh_set,
        forced_refresh_positions=forced_positions,
        selected_candidate_positions=selected_positions,
        reused_negative_positions=negative_reused,
        top_b_refresh_count=top_b_count,
        candidate_refresh_count=len(selected_indices),
        total_refresh_count=total_refresh_count,
        full_refresh=full_refresh,
        cache_age_after=_cache_age_after(record, selected_indices),
    )


def _selected_indices(
    record: StageBRefreshDecisionArtifact,
    scores: torch.Tensor,
    config: StageBRefreshSchedulerConfig,
) -> tuple[int, ...]:
    if config.budget == 0:
        return ()
    eligible = tuple(index for index, score in enumerate(scores.tolist()) if score >= config.threshold and score >= 0.0)
    if not eligible:
        return ()
    ranked = sorted(eligible, key=lambda index: (-float(scores[index].item()), index))
    limit = min(config.budget, len(ranked), len(record.candidate_positions))
    return tuple(ranked[:limit])


def _candidate_scores(
    record: StageBRefreshDecisionArtifact,
    config: StageBRefreshSchedulerConfig,
    policy: StageBSchedulerPolicy,
    student_scorer: StageBRefreshStudentScorer | None,
) -> torch.Tensor:
    base = record.utility_raw.mean(dim=0).to(dtype=torch.float32)
    age = record.mixed_cache_state.cache_age.to(dtype=torch.float32).mean(dim=0)
    match policy:
        case StageBSchedulerPolicy.ORACLE_T | StageBSchedulerPolicy.ORACLE_G:
            return base
        case StageBSchedulerPolicy.MEASURED_PROXY:
            return record.utility_normalized.mean(dim=0).to(dtype=torch.float32)
        case StageBSchedulerPolicy.ONLINE_PROXY:
            online = [lagged_attention_score(candidate.position) for candidate in record.candidate_positions]
            return torch.tensor(online, dtype=torch.float32) * (age + 1.0)
        case StageBSchedulerPolicy.STUDENT:
            if student_scorer is None:
                raise RecordSchemaError("student-checkpoint", "loaded scorer", "missing")
            features = build_stageb_student_features(record)
            scorer_device = next(student_scorer.parameters()).device
            device_features = StageBStudentFeatures(
                values=features.values.to(scorer_device),
                layer_indices=features.layer_indices.to(scorer_device),
            )
            with torch.no_grad():
                return student_scorer.score_candidates(features=device_features).mean(dim=0).detach().cpu()
        case StageBSchedulerPolicy.TWO_STUDENT:
            raise RecordSchemaError("two-student", "handled by _schedule_two_student_step", "reached _candidate_scores")
        case StageBSchedulerPolicy.RANDOM:
            random_scores = [stable_score(record, config.seed, candidate.position) for candidate in record.candidate_positions]
            return torch.tensor(random_scores, dtype=torch.float32)
        case StageBSchedulerPolicy.PERIODIC:
            return torch.where(age >= float(max(config.period, 1)), age, torch.full_like(age, -1.0))
        case StageBSchedulerPolicy.DLLM_CACHE_LOCAL:
            return torch.tensor(
                [1.0 if candidate.position % 2 == 0 else -1.0 for candidate in record.candidate_positions],
                dtype=torch.float32,
            )
        case StageBSchedulerPolicy.D2CACHE_LOCAL:
            return torch.tensor(
                [lagged_attention_score(candidate.position) - 0.5 for candidate in record.candidate_positions],
                dtype=torch.float32,
            )
        case StageBSchedulerPolicy.DENSE | StageBSchedulerPolicy.VANILLA_DENSE:
            return torch.ones(len(record.candidate_positions), dtype=torch.float32)
        case unreachable:
            assert_never(unreachable)


def _load_student_scorer(
    config: StageBRefreshSchedulerConfig,
    policy: StageBSchedulerPolicy,
) -> StageBRefreshStudentScorer | None:
    match policy:
        case StageBSchedulerPolicy.STUDENT | StageBSchedulerPolicy.TWO_STUDENT:
            if config.student_checkpoint is None:
                raise RecordSchemaError("student-checkpoint", "required for policy student/two-student", "missing")
            return StageBRefreshStudentScorer.from_pretrained(config.student_checkpoint)
        case (
            StageBSchedulerPolicy.ORACLE_T
            | StageBSchedulerPolicy.ORACLE_G
            | StageBSchedulerPolicy.MEASURED_PROXY
            | StageBSchedulerPolicy.ONLINE_PROXY
            | StageBSchedulerPolicy.RANDOM
            | StageBSchedulerPolicy.PERIODIC
            | StageBSchedulerPolicy.DLLM_CACHE_LOCAL
            | StageBSchedulerPolicy.D2CACHE_LOCAL
            | StageBSchedulerPolicy.DENSE
            | StageBSchedulerPolicy.VANILLA_DENSE
        ):
            return None
        case unreachable:
            assert_never(unreachable)


def _load_retention_scorer(
    config: StageBRefreshSchedulerConfig,
    policy: StageBSchedulerPolicy,
) -> StageARetentionStudentScorer | None:
    match policy:
        case StageBSchedulerPolicy.TWO_STUDENT:
            if config.retention_checkpoint is None:
                raise RecordSchemaError("retention-checkpoint", "required for policy two-student", "missing")
            return StageARetentionStudentScorer.from_pretrained(config.retention_checkpoint)
        case (
            StageBSchedulerPolicy.STUDENT
            | StageBSchedulerPolicy.ORACLE_T
            | StageBSchedulerPolicy.ORACLE_G
            | StageBSchedulerPolicy.MEASURED_PROXY
            | StageBSchedulerPolicy.ONLINE_PROXY
            | StageBSchedulerPolicy.RANDOM
            | StageBSchedulerPolicy.PERIODIC
            | StageBSchedulerPolicy.DLLM_CACHE_LOCAL
            | StageBSchedulerPolicy.D2CACHE_LOCAL
            | StageBSchedulerPolicy.DENSE
            | StageBSchedulerPolicy.VANILLA_DENSE
        ):
            return None
        case unreachable:
            assert_never(unreachable)


def _build_retention_features_from_artifact(record: StageBRefreshDecisionArtifact) -> StageARetentionFeatures:
    n_layers = len(record.layer_indices)
    positions = [c.position for c in record.candidate_positions]
    n_cands = len(positions)
    seq_len = float(max(record.prompt_len + max(positions) + 1, record.prompt_len + 1)) if positions else float(record.prompt_len + 1)
    utility = record.utility_raw.to(dtype=torch.float32)
    variance = utility.var(dim=0, unbiased=False).unsqueeze(0).expand(n_layers, -1)
    ly = torch.arange(n_layers, dtype=torch.float32)
    denom = ((ly - ly.mean()) ** 2).sum()
    slope_1d = ((ly - ly.mean()).unsqueeze(1) * (utility - utility.mean(0))).sum(0) / denom.clamp(min=1e-8)
    slope = slope_1d.unsqueeze(0).expand(n_layers, -1)
    frontier = max(record.active_query_positions) if record.active_query_positions else (positions[-1] if positions else 0)
    dist = torch.tensor([(frontier - p) / seq_len for p in positions], dtype=torch.float32).unsqueeze(0).expand(n_layers, -1)
    age = record.mixed_cache_state.cache_age.to(dtype=torch.float32)
    refresh = record.mixed_cache_state.last_refresh_step.to(dtype=torch.float32) / float(record.decision_step + 1)
    abs_pos = torch.tensor([p / seq_len for p in positions], dtype=torch.float32).unsqueeze(0).expand(n_layers, -1)
    block_f = torch.full((n_layers, n_cands), float(record.block_index), dtype=torch.float32)
    values = torch.stack([utility, variance, slope, dist, age, refresh, abs_pos, block_f], dim=-1).clamp(-1e6, 1e6)
    features = StageARetentionFeatures(
        values=values,
        layer_indices=torch.tensor(list(record.layer_indices), dtype=torch.long),
        candidate_positions=torch.tensor(positions, dtype=torch.long),
        source_metadata={"source": "offline_scheduler_from_artifact"},
    )
    validate_stagea_retention_features(features)
    return features


def _schedule_two_student_step(
    record: StageBRefreshDecisionArtifact,
    config: StageBRefreshSchedulerConfig,
    student_scorer: StageBRefreshStudentScorer,
    retention_scorer: StageARetentionStudentScorer,
) -> StageBRefreshSchedulerStep:
    retention_features = _build_retention_features_from_artifact(record)
    ret_device = next(retention_scorer.parameters()).device
    device_ret_features = StageARetentionFeatures(
        values=retention_features.values.to(ret_device),
        layer_indices=retention_features.layer_indices.to(ret_device),
        candidate_positions=retention_features.candidate_positions.to(ret_device),
        source_metadata=retention_features.source_metadata,
    )
    with torch.no_grad():
        layer_retention_scores = retention_scorer.score_candidates(features=device_ret_features).detach().cpu()

    candidate_abs_positions = [c.position for c in record.candidate_positions]
    max_pos = max(candidate_abs_positions) if candidate_abs_positions else 0
    max_active = max(record.active_query_positions) if record.active_query_positions else 0
    response_len = max(max(max_pos, max_active) - record.prompt_len + 1, 1)
    retention_policy_config = TwoStudentPolicyConfig(
        batch_size=1,
        prompt_length=record.prompt_len,
        response_length=response_len,
        refresh_budget=max(config.budget, 1),
        retention_ratio=config.retention_ratio,
        retention_keep_count=config.retention_keep_count,
        active_query_positions=record.active_query_positions,
    )
    retention_decision = select_retention_keep_mask(
        layer_retention_scores,
        retention_features.candidate_positions,
        retention_policy_config,
    )
    retained_positions = frozenset(retention_decision.kept_candidate_positions)
    dropped_positions = retention_decision.dropped_candidate_positions

    full_refresh = config.period > 0 and record.decision_step % config.period == 0

    if full_refresh:
        selected_indices = tuple(
            index for index, c in enumerate(record.candidate_positions)
            if c.position in retained_positions
        )
        top_b_count = min(config.budget, len(selected_indices))
        negative_reused: tuple[int, ...] = ()
    else:
        features = build_stageb_student_features(record)
        ref_device = next(student_scorer.parameters()).device
        device_ref_features = StageBStudentFeatures(
            values=features.values.to(ref_device),
            layer_indices=features.layer_indices.to(ref_device),
        )
        with torch.no_grad():
            refresh_scores = student_scorer.score_candidates(features=device_ref_features).mean(dim=0).detach().cpu()
        for idx, c in enumerate(record.candidate_positions):
            if c.position not in retained_positions:
                refresh_scores[idx] = float("-inf")
        selected_indices = _selected_indices(record, refresh_scores, config)
        top_b_count = len(selected_indices)
        selected_set = frozenset(selected_indices)
        neg_inf = float("-inf")
        negative_reused = tuple(
            record.candidate_positions[idx].position
            for idx, score in enumerate(refresh_scores.tolist())
            if score < 0.0 and score > neg_inf and idx not in selected_set
        )

    selected_positions = tuple(record.candidate_positions[index].position for index in selected_indices)
    forced_positions = forced_refresh_positions(record)
    total_refresh_count = len({*selected_positions, *forced_positions})
    return StageBRefreshSchedulerStep(
        sample_id=record.sample_id,
        decision_step=record.decision_step,
        active_query_positions=record.active_query_positions,
        base_refresh_positions=record.base_refresh_set,
        forced_refresh_positions=forced_positions,
        selected_candidate_positions=selected_positions,
        reused_negative_positions=negative_reused,
        top_b_refresh_count=top_b_count,
        candidate_refresh_count=len(selected_indices),
        total_refresh_count=total_refresh_count,
        full_refresh=full_refresh,
        cache_age_after=_cache_age_after(record, selected_indices),
        retained_candidate_positions=tuple(sorted(retained_positions)),
        dropped_candidate_positions=dropped_positions,
        refresh_subset_of_retained=True,
        aggregation_method="layer_mean",
    )


def _cache_age_after(
    record: StageBRefreshDecisionArtifact,
    selected_indices: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    ages = record.mixed_cache_state.cache_age.clone()
    if selected_indices:
        index_tensor = torch.tensor(selected_indices, dtype=torch.long)
        ages[:, index_tensor] = 0
    return tuple(tuple(int(item) for item in row.tolist()) for row in ages)


def _load_records(trace: Path) -> tuple[StageBRefreshDecisionArtifact, ...]:
    paths = tuple(sorted(trace.rglob("*.pt"))) if trace.is_dir() else (trace,)
    if not paths:
        raise RecordSchemaError("trace", "at least one .pt Stage-B artifact", str(trace))
    return tuple(load_stageb_refresh_artifact(path) for path in paths)


def _write_json(path: Path, payload: dict[str, SchedulerJsonValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
