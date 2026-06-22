from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TypeAlias, assert_never

import torch

from .records import JsonValue, RecordSchemaError
from .stageb_refresh_baselines import write_baseline_status
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_policy_state import lagged_attention_score
from .stageb_refresh_records import load_stageb_refresh_artifact
from .stageb_refresh_scheduler_helpers import forced_refresh_positions, stable_score

SchedulerJsonValue: TypeAlias = JsonValue | list[int] | list[str] | list[list[int]] | list[dict[str, JsonValue]]
StepJsonValue: TypeAlias = JsonValue | list[int] | list[list[int]]


class StageBSchedulerPolicy(StrEnum):
    ORACLE_T = "oracle-t"
    ORACLE_G = "oracle-g"
    MEASURED_PROXY = "measured-proxy"
    ONLINE_PROXY = "online-proxy"
    STUDENT = "student"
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

    def __post_init__(self) -> None:
        parse_scheduler_policy(self.policy)
        if self.budget < 0:
            raise RecordSchemaError("budget", "non-negative integer", str(self.budget))
        if self.period < 0:
            raise RecordSchemaError("period", "non-negative integer", str(self.period))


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

    def to_jsonable(self) -> dict[str, StepJsonValue]:
        return {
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
    steps = tuple(_schedule_step(record, config, policy) for record in records)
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
) -> StageBRefreshSchedulerStep:
    scores = _candidate_scores(record, config, policy)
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
            return base + age * 0.05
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
