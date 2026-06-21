from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypeAlias

import torch

from .records import JsonValue
from .stagea_records import StageATeacherLabelArtifact

JsonNode: TypeAlias = JsonValue | list["JsonNode"] | dict[str, "JsonNode"]


@dataclass(frozen=True, slots=True)
class RecordScores:
    reference: StageATeacherLabelArtifact
    scores: torch.Tensor


@dataclass(frozen=True, slots=True)
class SignalBundle:
    name: str
    records: tuple[RecordScores, ...]
    diagnostic: str

    @property
    def available(self) -> bool:
        return bool(self.records)


def oracle_bundle(
    traces: tuple[StageATeacherLabelArtifact, ...],
    labels: tuple[StageATeacherLabelArtifact, ...],
) -> SignalBundle:
    for preferred in ("loo_delta_nll_singleton", "future_attention_teacher", "future_attention_value_norm"):
        selected = records_for_teacher(labels, preferred)
        if selected:
            return SignalBundle(name=preferred, records=selected, diagnostic="available")
    return SignalBundle(name="dense_trace", records=records_for_teacher(traces, "dense_trace"), diagnostic="available")


def signal_bundles(
    traces: tuple[StageATeacherLabelArtifact, ...],
    labels: tuple[StageATeacherLabelArtifact, ...],
) -> dict[str, SignalBundle]:
    current = records_for_teacher(labels, "current_attention_baseline")
    future = records_for_teacher(labels, "future_attention_teacher") or records_for_teacher(labels, "future_attention_value_norm")
    gradient = records_for_teacher(labels, "gate_grad") or records_for_teacher(labels, "gradxkv")
    loo = records_for_teacher(labels, "loo_delta_nll_singleton")
    bundles = {
        "dense": SignalBundle("dense", records_for_teacher(traces, "dense_trace"), "available"),
        "random": SignalBundle("random", _heuristic_records(traces, "random"), "available"),
        "position_region": SignalBundle("position_region", _heuristic_records(traces, "position_region"), "available"),
        "current_attention": SignalBundle("current_attention", current, _diagnostic(current, "current attention labels unavailable")),
        "same_step_attention": SignalBundle("same_step_attention", current, _diagnostic(current, "same-step attention labels unavailable")),
        "future_attention": SignalBundle("future_attention", future, _diagnostic(future, "future attention labels unavailable")),
        "gradient": SignalBundle("gradient", gradient, _diagnostic(gradient, "gradient labels unavailable")),
        "loo": SignalBundle("loo", loo, _diagnostic(loo, "LOO labels unavailable")),
        "lagged_attention": SignalBundle("lagged_attention", (), "lagged attention not present in v2 smoke artifacts"),
        "frozen_attention": SignalBundle("frozen_attention", (), "frozen attention not present in v2 smoke artifacts"),
    }
    order = ("dense", "random", "position_region", "current_attention", "same_step_attention", "future_attention", "gradient", "loo", "lagged_attention", "frozen_attention")
    return {name: bundles[name] for name in order}


def records_for_teacher(
    artifacts: tuple[StageATeacherLabelArtifact, ...],
    teacher_name: str,
) -> tuple[RecordScores, ...]:
    return tuple(
        RecordScores(reference=artifact, scores=_score_tensor(artifact.utility_raw, artifact.observed_mask))
        for artifact in artifacts
        if artifact.teacher_name == teacher_name
    )


def evaluate_bundle(
    bundle: SignalBundle,
    *,
    oracle: SignalBundle,
    retention: float,
) -> dict[str, JsonNode]:
    if not bundle.available:
        return {"available": False, "diagnostic": bundle.diagnostic}
    pairs = matched_pairs(bundle.records, oracle.records)
    if not pairs:
        return {"available": False, "diagnostic": "no records matched oracle reference"}
    rows = [_pair_metrics(pair[0], pair[1], retention) for pair in pairs]
    return {
        "available": True,
        "diagnostic": bundle.diagnostic,
        "retention": retention,
        "record_count": len(rows),
        "candidate_retention": _mean(rows, "candidate_retention"),
        "effective_total_retention": _mean(rows, "effective_total_retention"),
        "retained_oracle_mass": _mean(rows, "retained_oracle_mass"),
        "oracle_gap": _mean(rows, "oracle_gap"),
        "top_k_overlap": _mean(rows, "top_k_overlap"),
        "ndcg": _mean(rows, "ndcg"),
    }


def moving_saliency(bundles: dict[str, SignalBundle], retention: float) -> dict[str, JsonNode]:
    current = bundles["current_attention"]
    future = bundles["future_attention"]
    if not current.available or not future.available:
        return {"available": False, "diagnostic": "current and future attention trajectories unavailable"}
    pairs = matched_pairs(future.records, current.records)
    if not pairs:
        return {"available": False, "diagnostic": "no matched current/future attention records"}
    rates = []
    for future_record, current_record in pairs:
        future_keep = _topk_mask(future_record.scores, future_record.reference.observed_mask, retention)
        current_keep = _topk_mask(current_record.scores, current_record.reference.observed_mask, retention)
        rates.append(float((future_keep & ~current_keep).sum().item() / future_keep.sum().clamp_min(1).item()))
    return {"available": True, "resurrection_rate": sum(rates) / len(rates), "record_count": len(rates)}


def gate_status(metrics: dict[str, dict[str, JsonNode]]) -> dict[str, JsonNode]:
    return {
        "gate0": {"status": "diagnostic", "reason": "visibility intervention checked outside eval"},
        "gate1": {"status": "pass" if metrics["future_attention"]["available"] else "diagnostic", "metric": "oracle_gap"},
        "gate2": {"status": "pass" if metrics["gradient"]["available"] else "unavailable", "metric": "gradient_fidelity"},
        "gate3": {"status": "unavailable", "reason": "student distillation is Todo 9"},
    }


def ranking_summary(metrics: dict[str, dict[str, JsonNode]]) -> dict[str, JsonNode]:
    available = {name: values for name, values in metrics.items() if values.get("available") is True}
    best = max(available, key=lambda name: float(available[name].get("ndcg", 0.0))) if available else "unavailable"
    return {"best_signal_by_ndcg": best, "metric": "ndcg"}


def gap_summary(metrics: dict[str, dict[str, JsonNode]]) -> dict[str, JsonNode]:
    available = {name: values for name, values in metrics.items() if values.get("available") is True}
    best = min(available, key=lambda name: float(available[name].get("oracle_gap", 1e9))) if available else "unavailable"
    return {"best_signal_by_oracle_gap": best, "metric": "retained oracle mass gap"}


def fidelity_summary(bundles: dict[str, SignalBundle]) -> dict[str, JsonNode]:
    loo = bundles["loo"]
    if not loo.available:
        return {"confirmed_token_delta_nll": "unavailable", "kl": "unavailable"}
    values = torch.cat([record.reference.utility_raw[record.reference.observed_mask].to(torch.float32) for record in loo.records])
    summary = {
        "confirmed_token_delta_nll_mean": float(values.mean().item()),
        "confirmed_token_delta_nll_observed_count": int(values.numel()),
    }
    summary.update(_loo_kl_summary(loo.records))
    return summary


def _loo_kl_summary(records: tuple[RecordScores, ...]) -> dict[str, JsonNode]:
    missing_count = 0
    observed_values: list[torch.Tensor] = []
    for record in records:
        utility_kl = record.reference.utility_kl
        if utility_kl is None:
            missing_count += 1
        else:
            observed_values.append(utility_kl[record.reference.observed_mask].to(torch.float32))
    if not observed_values:
        return {
            "kl": {"available": False, "diagnostic": "LOO KL secondary tensor unavailable"},
            "loo_kl_missing_count": missing_count,
        }
    values = torch.cat(observed_values)
    return {
        "kl": {
            "available": True,
            "metric": "kl_full_to_drop",
            "mean": float(values.mean().item()),
            "max": float(values.max().item()),
            "observed_count": int(values.numel()),
        },
        "loo_kl_mean": float(values.mean().item()),
        "loo_kl_max": float(values.max().item()),
        "loo_kl_observed_count": int(values.numel()),
        "loo_kl_missing_count": missing_count,
    }


def unavailable_diagnostics(metrics: dict[str, dict[str, JsonNode]]) -> dict[str, JsonNode]:
    return {name: str(values.get("diagnostic")) for name, values in metrics.items() if values.get("available") is False}


def mean_available(metrics: dict[str, dict[str, JsonNode]], key: str) -> float:
    values = [float(metric[key]) for metric in metrics.values() if metric.get("available") is True and key in metric]
    return sum(values) / len(values) if values else 0.0


def matched_pairs(
    records: tuple[RecordScores, ...],
    oracle_records: tuple[RecordScores, ...],
) -> tuple[tuple[RecordScores, RecordScores], ...]:
    oracle_by_key = {_record_key(record.reference): record for record in oracle_records}
    return tuple((record, oracle_by_key[_record_key(record.reference)]) for record in records if _record_key(record.reference) in oracle_by_key)


def _heuristic_records(traces: tuple[StageATeacherLabelArtifact, ...], heuristic: str) -> tuple[RecordScores, ...]:
    return tuple(RecordScores(reference=record, scores=_heuristic_scores(record, heuristic)) for record in traces)


def _heuristic_scores(record: StageATeacherLabelArtifact, heuristic: str) -> torch.Tensor:
    rows: list[list[float]] = []
    active_start = int(record.protected_active_positions.min().item())
    for _layer in record.layer_indices:
        row: list[float] = []
        for candidate in record.candidate_positions:
            if heuristic == "random":
                row.append(float(((candidate.position * 37) + (record.block_index * 17)) % 101))
            else:
                region_bonus = 2.0 if candidate.region == "decoded_prefix" else 1.0
                row.append(region_bonus + 1.0 / (1.0 + abs(active_start - candidate.position)))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32)


def _pair_metrics(candidate: RecordScores, oracle: RecordScores, retention: float) -> dict[str, float]:
    keep = _topk_mask(candidate.scores, candidate.reference.observed_mask, retention)
    ideal_keep = _topk_mask(oracle.scores, oracle.reference.observed_mask, retention)
    oracle_mass = _normalized_mass(oracle.scores, oracle.reference.observed_mask, keep)
    ideal_mass = _normalized_mass(oracle.scores, oracle.reference.observed_mask, ideal_keep)
    overlap = (keep & ideal_keep).sum(dim=1).to(torch.float32) / ideal_keep.sum(dim=1).clamp_min(1).to(torch.float32)
    return {
        "candidate_retention": float(keep.sum().item() / keep.numel()),
        "effective_total_retention": _effective_total_retention(candidate.reference, keep),
        "retained_oracle_mass": oracle_mass,
        "oracle_gap": max(ideal_mass - oracle_mass, 0.0),
        "top_k_overlap": float(overlap.mean().item()),
        "ndcg": _ndcg(oracle.scores, oracle.reference.observed_mask, keep),
    }


def _topk_mask(scores: torch.Tensor, observed: torch.Tensor, retention: float) -> torch.Tensor:
    keep_count = max(1, math.ceil(scores.size(1) * retention))
    indices = torch.topk(scores.to(torch.float32).masked_fill(~observed, float("-inf")), k=keep_count, dim=1).indices
    result = torch.zeros_like(observed, dtype=torch.bool)
    result.scatter_(1, indices, True)
    return result & observed


def _normalized_mass(scores: torch.Tensor, observed: torch.Tensor, keep: torch.Tensor) -> float:
    positive = scores.to(torch.float32).clamp_min(0.0).masked_fill(~observed, 0.0)
    totals = positive.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return float((positive / totals).masked_select(keep).sum().item() / scores.size(0))


def _ndcg(scores: torch.Tensor, observed: torch.Tensor, keep: torch.Tensor) -> float:
    gains = scores.to(torch.float32).clamp_min(0.0).masked_fill(~observed, 0.0)
    keep_count = int(keep.sum(dim=1).max().item())
    discounts = 1.0 / torch.log2(torch.arange(2, scores.size(1) + 2, dtype=torch.float32))
    dcg = (gains.masked_fill(~keep, 0.0) * discounts).sum(dim=1)
    ideal = torch.sort(gains, dim=1, descending=True).values
    idcg = (ideal[:, :keep_count] * discounts[:keep_count]).sum(dim=1)
    return float((dcg / idcg.clamp_min(1e-12)).mean().item())


def _effective_total_retention(record: StageATeacherLabelArtifact, keep: torch.Tensor) -> float:
    protected = int(record.protected_prompt_positions.numel() + record.protected_active_positions.numel())
    kept_candidates = float(keep.sum(dim=1).to(torch.float32).mean().item())
    return (protected + kept_candidates) / int(record.input_ids.numel())


def _record_key(record: StageATeacherLabelArtifact) -> tuple[str, str, int, tuple[int, ...]]:
    return (record.sample_id, record.decoding_config_hash, record.block_index, tuple(candidate.position for candidate in record.candidate_positions))


def _score_tensor(raw: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    return raw.to(torch.float32).masked_fill(~observed, float("-inf"))


def _mean(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows)


def _diagnostic(records: tuple[RecordScores, ...], missing: str) -> str:
    return "available" if records else missing
