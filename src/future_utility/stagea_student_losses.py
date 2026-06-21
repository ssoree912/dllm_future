from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .records import RecordSchemaError


def stagea_student_loss(pred: torch.Tensor, target_raw: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
    _validate_loss_inputs(pred, target_raw, observed_mask)
    return (
        listwise_kl_loss(pred, target_raw, observed_mask)
        + (0.2 * pairwise_rank_loss(pred, target_raw, observed_mask))
        + (0.2 * topk_boundary_loss(pred, target_raw, observed_mask, retention=0.5))
        + standardized_huber_loss(pred, target_raw, observed_mask)
    )


def listwise_kl_loss(pred: torch.Tensor, target_raw: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
    _validate_loss_inputs(pred, target_raw, observed_mask)
    rows: list[torch.Tensor] = []
    for row in range(pred.size(0)):
        mask = observed_mask[row]
        if int(mask.sum()) < 2:
            continue
        pred_seen = pred[row].masked_select(mask)
        target_seen = target_raw[row].masked_select(mask)
        rows.append(F.kl_div(F.log_softmax(pred_seen, dim=0), F.softmax(target_seen, dim=0), reduction="sum"))
    return _mean_or_zero(rows, pred)


def pairwise_rank_loss(
    pred: torch.Tensor,
    target_raw: torch.Tensor,
    observed_mask: torch.Tensor,
    *,
    margin: float = 0.1,
) -> torch.Tensor:
    _validate_loss_inputs(pred, target_raw, observed_mask)
    rows: list[torch.Tensor] = []
    for row in range(pred.size(0)):
        mask = observed_mask[row]
        if int(mask.sum()) < 2:
            continue
        pred_seen = pred[row].masked_select(mask)
        target_seen = target_raw[row].masked_select(mask)
        target_delta = target_seen.unsqueeze(1) - target_seen.unsqueeze(0)
        pred_delta = pred_seen.unsqueeze(1) - pred_seen.unsqueeze(0)
        pairs = target_delta > 0
        if bool(pairs.any()):
            rows.append(F.relu(margin - pred_delta).masked_select(pairs).mean())
    return _mean_or_zero(rows, pred)


def topk_boundary_loss(
    pred: torch.Tensor,
    target_raw: torch.Tensor,
    observed_mask: torch.Tensor,
    *,
    retention: float,
    margin: float = 0.05,
) -> torch.Tensor:
    _validate_loss_inputs(pred, target_raw, observed_mask)
    rows: list[torch.Tensor] = []
    for row in range(pred.size(0)):
        mask = observed_mask[row]
        width = int(mask.sum())
        if width < 2:
            continue
        pred_seen = pred[row].masked_select(mask)
        target_seen = target_raw[row].masked_select(mask)
        keep = max(1, min(width - 1, math.ceil(width * retention)))
        order = torch.argsort(target_seen, descending=True)
        top = pred_seen.index_select(0, order[:keep])
        rest = pred_seen.index_select(0, order[keep:])
        rows.append(F.relu(margin - (top.min() - rest.max())))
    return _mean_or_zero(rows, pred)


def standardized_huber_loss(pred: torch.Tensor, target_raw: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
    _validate_loss_inputs(pred, target_raw, observed_mask)
    rows: list[torch.Tensor] = []
    for row in range(pred.size(0)):
        mask = observed_mask[row]
        if int(mask.sum()) == 0:
            continue
        pred_seen = _standardize(pred[row].masked_select(mask))
        target_seen = _standardize(target_raw[row].masked_select(mask))
        rows.append(F.smooth_l1_loss(pred_seen, target_seen))
    return _mean_or_zero(rows, pred)


def _validate_loss_inputs(pred: torch.Tensor, target_raw: torch.Tensor, observed_mask: torch.Tensor) -> None:
    if pred.shape != target_raw.shape or pred.shape != observed_mask.shape:
        raise RecordSchemaError("student loss tensors", str(tuple(pred.shape)), str((tuple(target_raw.shape), tuple(observed_mask.shape))))
    if pred.dim() != 2:
        raise RecordSchemaError("student loss tensors", "rank 2 [layers, candidates]", tuple(pred.shape))
    if observed_mask.dtype != torch.bool:
        raise RecordSchemaError("observed_mask", "torch.bool", str(observed_mask.dtype))


def _standardize(values: torch.Tensor) -> torch.Tensor:
    if values.numel() < 2:
        return values - values.mean()
    std = values.std(unbiased=False).clamp_min(1e-6)
    return (values - values.mean()) / std


def _mean_or_zero(values: list[torch.Tensor], pred: torch.Tensor) -> torch.Tensor:
    if not values:
        return pred.sum() * 0.0
    return torch.stack(values).mean()
