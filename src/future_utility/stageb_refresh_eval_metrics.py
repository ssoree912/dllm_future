from __future__ import annotations

import torch

from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_eval_types import EvalJsonValue, StageBRefreshEvalInputs

MAX_EXACT_KENDALL_ITEMS = 2048


def e1_correlation(
    teacher: torch.Tensor,
    proxy: torch.Tensor,
    inputs: StageBRefreshEvalInputs,
) -> dict[str, EvalJsonValue]:
    budget = budget_from_scheduler(inputs.scheduler_payload, default=1)
    return {
        "Spearman": spearman(teacher, proxy),
        "Kendall": kendall(teacher, proxy),
        "NDCG@B": ndcg_at_b(teacher, proxy, budget),
        "recall@B": recall_at_b(teacher, proxy, budget),
        "regret@B": regret_at_b(teacher, proxy, budget),
        "signed_calibration": signed_calibration(teacher, proxy),
        "measured_vs_online_gap": mean_abs(teacher - proxy),
        "cost_budget_fields": cost_budget_fields(inputs),
    }


def e2_scheduling(
    teacher: torch.Tensor,
    inputs: StageBRefreshEvalInputs,
) -> dict[str, EvalJsonValue]:
    metrics = metric_dict(inputs.scheduler_payload.get("policy_metrics", {}))
    negative_sum = float(torch.clamp(teacher, max=0.0).sum().item())
    return {
        "policy": str(inputs.scheduler_payload.get("policy", "unknown")),
        "scheduler_delta_nll": scheduler_delta_nll(inputs),
        "scheduler_accuracy": float(metrics.get("active_query_always_fresh", 1.0)),
        "scheduler_throughput": float(metrics.get("throughput", 0.0)),
        "throughput_placeholder": "synthetic_or_unavailable",
        "harmful_refresh_delta_nll_if_not_preserved": negative_sum,
        "cost_budget_fields": cost_budget_fields(inputs),
        "policy_metrics": metrics,
    }


def scheduler_delta_nll(inputs: StageBRefreshEvalInputs) -> EvalJsonValue:
    selected_by_decision = selected_positions_by_decision(inputs.scheduler_payload)
    if selected_by_decision is None:
        return {"status": "unavailable", "reason": "scheduler_selected_positions_missing"}
    return scheduled_positive_delta(inputs.finite_labels, selected_by_decision)


def selected_positions_by_decision(
    payload: dict[str, EvalJsonValue],
) -> dict[tuple[str, int], frozenset[int]] | None:
    steps = payload.get("steps")
    if not isinstance(steps, list):
        return None
    selected: dict[tuple[str, int], frozenset[int]] = {}
    for step in steps:
        if not isinstance(step, dict):
            return None
        sample_id = step.get("sample_id")
        decision_step = step.get("decision_step")
        positions = selected_positions_from_step(step)
        if not isinstance(sample_id, str) or not isinstance(decision_step, int) or positions is None:
            return None
        selected[(sample_id, decision_step)] = frozenset(positions)
    return selected


def selected_positions_from_step(step: dict[str, EvalJsonValue]) -> tuple[int, ...] | None:
    raw_positions = step.get("selected_candidate_positions")
    if not isinstance(raw_positions, list):
        return None
    positions: list[int] = []
    for position in raw_positions:
        if not isinstance(position, int):
            return None
        positions.append(position)
    return tuple(positions)


def scheduled_positive_delta(
    labels: tuple[StageBRefreshDecisionArtifact, ...],
    selected_by_decision: dict[tuple[str, int], frozenset[int]],
) -> float:
    total = 0.0
    for label in labels:
        selected_positions = selected_by_decision.get((label.sample_id, label.decision_step), frozenset())
        for layer_index, _layer in enumerate(label.layer_indices):
            for candidate_index, candidate in enumerate(label.candidate_positions):
                if bool(label.observed_mask[layer_index, candidate_index]) and candidate.position in selected_positions:
                    value = float(label.utility_raw[layer_index, candidate_index].item())
                    total += max(value, 0.0)
    return total


def e3_student(inputs: StageBRefreshEvalInputs) -> dict[str, EvalJsonValue]:
    metrics = inputs.student_metrics
    return {
        "student_generalization": str(metrics.get("status", "available")),
        "decision_cost_fraction_of_saved_refresh_compute": float(
            metrics.get("decision_cost_fraction_of_saved_refresh_compute", 0.0)
        ),
        "uses_attention_at_inference": bool(metrics.get("uses_attention_at_inference", False)),
        "train_loss": float(metrics.get("train_loss", 0.0)),
    }


def e4_ablation(
    teacher: torch.Tensor,
    proxy: torch.Tensor,
    inputs: StageBRefreshEvalInputs,
) -> dict[str, EvalJsonValue]:
    magnitude = teacher.abs()
    return {
        "signed_teacher_count": int(teacher.numel()),
        "gradient_label_count": len(inputs.gradient_labels),
        "proxy_label_count": len(inputs.proxy_labels),
        "signed_vs_magnitude_rank_gap": abs(spearman(teacher, proxy) - spearman(magnitude, proxy)),
        "measured_vs_online_gap": mean_abs(teacher - proxy),
        "ablations": {
            "signed": spearman(teacher, proxy),
            "magnitude_only": spearman(magnitude, proxy),
            "online_proxy": mean_abs(proxy),
        },
    }


def metric_dict(value: EvalJsonValue) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    metrics: dict[str, float] = {}
    for key, item in value.items():
        if isinstance(item, bool):
            metrics[key] = float(item)
        if isinstance(item, int | float):
            metrics[key] = float(item)
    return metrics


def budget_from_scheduler(payload: dict[str, EvalJsonValue], *, default: int) -> int:
    raw = payload.get("max_refresh_per_step", default)
    return int(raw) if isinstance(raw, int | float) else default


def cost_budget_fields(inputs: StageBRefreshEvalInputs) -> dict[str, EvalJsonValue]:
    finite_costs = tuple(label.cost_metadata for label in inputs.finite_labels)
    replay_count = sum(int(cost.get("num_replays", 0)) for cost in finite_costs)
    return {
        "max_refresh_per_step": budget_from_scheduler(inputs.scheduler_payload, default=0),
        "decision_count": int(inputs.scheduler_payload.get("decision_count", len(inputs.trace_records))),
        "finite_teacher_replay_count": replay_count,
        "student_decision_cost_fraction": float(
            inputs.student_metrics.get("decision_cost_fraction_of_saved_refresh_compute", 0.0)
        ),
    }


def signed_calibration(teacher: torch.Tensor, proxy: torch.Tensor) -> dict[str, EvalJsonValue]:
    negative = teacher < 0.0
    positive = teacher > 0.0
    return {
        "negative_count": int(negative.sum().item()),
        "positive_count": int(positive.sum().item()),
        "negative_proxy_mean": masked_mean(proxy, negative),
        "positive_proxy_mean": masked_mean(proxy, positive),
        "signed_teacher_mean": float(teacher.mean().item()),
    }


def spearman(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() < 2:
        return 0.0
    return pearson(rank(left), rank(right))


def kendall(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() > MAX_EXACT_KENDALL_ITEMS:
        indices = torch.linspace(0, left.numel() - 1, MAX_EXACT_KENDALL_ITEMS, dtype=torch.long)
        return kendall(left[indices], right[indices])
    concordant = 0
    discordant = 0
    for first in range(int(left.numel())):
        for second in range(first + 1, int(left.numel())):
            left_sign = float(left[first].item() - left[second].item())
            right_sign = float(right[first].item() - right[second].item())
            product = left_sign * right_sign
            if product > 0.0:
                concordant += 1
            if product < 0.0:
                discordant += 1
    total = concordant + discordant
    return 0.0 if total == 0 else (concordant - discordant) / total


def ndcg_at_b(teacher: torch.Tensor, proxy: torch.Tensor, budget: int) -> float:
    selected = torch.clamp(teacher[top_indices(proxy, budget)], min=0.0)
    ideal = torch.clamp(teacher[top_indices(teacher, budget)], min=0.0)
    discounts = 1.0 / torch.log2(torch.arange(2, selected.numel() + 2, dtype=torch.float32))
    ideal_score = float((ideal * discounts).sum().item())
    if ideal_score == 0.0:
        return 0.0
    return float((selected * discounts).sum().item()) / ideal_score


def recall_at_b(teacher: torch.Tensor, proxy: torch.Tensor, budget: int) -> float:
    selected = set(int(item) for item in top_indices(proxy, budget).tolist())
    ideal = set(int(item) for item in top_indices(teacher, budget).tolist())
    return len(selected & ideal) / max(len(ideal), 1)


def regret_at_b(teacher: torch.Tensor, proxy: torch.Tensor, budget: int) -> float:
    selected_gain = float(teacher[top_indices(proxy, budget)].sum().item())
    ideal_gain = float(teacher[top_indices(teacher, budget)].sum().item())
    return ideal_gain - selected_gain


def rank(values: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(values)
    ranks = torch.empty_like(values, dtype=torch.float32)
    ranks[order] = torch.arange(values.numel(), dtype=torch.float32)
    return ranks


def pearson(left: torch.Tensor, right: torch.Tensor) -> float:
    centered_left = left - left.mean()
    centered_right = right - right.mean()
    denom = centered_left.norm() * centered_right.norm()
    if float(denom.item()) == 0.0:
        return 0.0
    return float((centered_left @ centered_right / denom).item())


def top_indices(values: torch.Tensor, budget: int) -> torch.Tensor:
    limit = min(max(budget, 1), int(values.numel()))
    return torch.argsort(values, descending=True)[:limit]


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
    if int(mask.sum().item()) == 0:
        return 0.0
    return float(values[mask].mean().item())


def mean_abs(values: torch.Tensor) -> float:
    return float(values.abs().mean().item()) if values.numel() else 0.0
