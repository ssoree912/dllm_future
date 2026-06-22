from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .records import RecordSchemaError


def stageb_refresh_student_loss(pred: torch.Tensor, target_raw: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
    _validate_loss_inputs(pred, target_raw, observed_mask)
    return (
        _signed_regression_loss(pred, target_raw, observed_mask)
        + _ranking_loss(pred, target_raw, observed_mask)
        + _boundary_loss(pred, target_raw, observed_mask)
        + _negative_refresh_loss(pred, target_raw, observed_mask)
    )


def _validate_loss_inputs(pred: torch.Tensor, target_raw: torch.Tensor, observed_mask: torch.Tensor) -> None:
    if pred.shape != target_raw.shape or pred.shape != observed_mask.shape:
        raise RecordSchemaError(
            "student loss tensors",
            str(tuple(pred.shape)),
            str((tuple(target_raw.shape), tuple(observed_mask.shape))),
        )
    if pred.dim() != 2 or observed_mask.dtype != torch.bool:
        raise RecordSchemaError(
            "student loss tensors",
            "rank 2 pred/target and bool mask",
            str((tuple(pred.shape), observed_mask.dtype)),
        )


def _signed_regression_loss(pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred.masked_select(observed), target.masked_select(observed))


def _ranking_loss(pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    rows = [_row_ranking_loss(pred[row], target[row], observed[row]) for row in range(pred.size(0))]
    return torch.stack(rows).mean()


def _row_ranking_loss(pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    pred_seen = pred.masked_select(observed)
    target_seen = target.masked_select(observed)
    if pred_seen.numel() < 2:
        return pred.sum() * 0.0
    pairs = (target_seen.unsqueeze(1) - target_seen.unsqueeze(0)) > 0
    if not bool(pairs.any()):
        return pred.sum() * 0.0
    pred_delta = pred_seen.unsqueeze(1) - pred_seen.unsqueeze(0)
    return F.relu(0.1 - pred_delta).masked_select(pairs).mean()


def _boundary_loss(pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    rows = [_row_boundary_loss(pred[row], target[row], observed[row]) for row in range(pred.size(0))]
    return torch.stack(rows).mean()


def _row_boundary_loss(pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    pred_seen = pred.masked_select(observed)
    target_seen = target.masked_select(observed)
    if pred_seen.numel() < 2:
        return pred.sum() * 0.0
    keep = max(1, min(pred_seen.numel() - 1, math.ceil(pred_seen.numel() * 0.5)))
    order = torch.argsort(target_seen, descending=True)
    top = pred_seen.index_select(0, order[:keep])
    rest = pred_seen.index_select(0, order[keep:])
    return F.relu(0.05 - (top.min() - rest.max()))


def _negative_refresh_loss(pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    logits = -pred.masked_select(observed)
    labels = (target.masked_select(observed) < 0).to(dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(logits, labels)
