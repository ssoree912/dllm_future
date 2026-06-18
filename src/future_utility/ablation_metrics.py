from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .records import JsonValue, RecordSchemaError, expect_confirmed_token_ids


@dataclass(frozen=True, slots=True)
class LogitComparison:
    kl_full_to_ablated: float
    target_logprob_drop: float
    argmax_flip_rate: float
    confirmed_argmax_match_rate: float


@dataclass(frozen=True, slots=True)
class AblationSummary:
    method: str
    retention: float
    samples: int
    avg_kept_candidates: float
    kl_full_to_ablated: float
    target_logprob_drop: float
    argmax_flip_rate: float
    confirmed_argmax_match_rate: float

    def to_jsonable(self) -> dict[str, JsonValue]:
        return {
            "method": self.method,
            "retention": self.retention,
            "samples": self.samples,
            "avg_kept_candidates": self.avg_kept_candidates,
            "kl_full_to_ablated": self.kl_full_to_ablated,
            "target_logprob_drop": self.target_logprob_drop,
            "argmax_flip_rate": self.argmax_flip_rate,
            "confirmed_argmax_match_rate": self.confirmed_argmax_match_rate,
        }


def masked_input_for_keep_indices(
    *,
    input_ids: torch.Tensor,
    candidate_indices: torch.Tensor,
    keep_indices: torch.Tensor,
    mask_token_id: int,
) -> torch.Tensor:
    if input_ids.dim() != 1:
        raise RecordSchemaError("input_ids", "rank 1", tuple(input_ids.shape))
    if candidate_indices.dim() != 1:
        raise RecordSchemaError("candidate_indices", "rank 1", tuple(candidate_indices.shape))
    if keep_indices.dim() != 1:
        raise RecordSchemaError("keep_indices", "rank 1", tuple(keep_indices.shape))
    keep_mask = torch.zeros(candidate_indices.numel(), dtype=torch.bool)
    keep_mask.scatter_(dim=0, index=keep_indices.to(torch.long), value=True)
    masked = input_ids.detach().clone()
    evicted_positions = candidate_indices.masked_select(~keep_mask).to(torch.long)
    masked[evicted_positions] = int(mask_token_id)
    return masked


def compare_logits(
    *,
    full_logits: torch.Tensor,
    ablated_logits: torch.Tensor,
    confirmed_token_ids: torch.Tensor,
) -> LogitComparison:
    if full_logits.shape != ablated_logits.shape:
        raise RecordSchemaError("ablated_logits", str(tuple(full_logits.shape)), tuple(ablated_logits.shape))
    if full_logits.dim() != 2:
        raise RecordSchemaError("full_logits", "rank 2", tuple(full_logits.shape))
    if confirmed_token_ids.numel() != full_logits.size(0):
        raise RecordSchemaError("confirmed_token_ids", str(full_logits.size(0)), str(confirmed_token_ids.numel()))
    expect_confirmed_token_ids(confirmed_token_ids, vocab_size=int(full_logits.size(-1)))
    full_log_probs = F.log_softmax(full_logits.to(torch.float32), dim=-1)
    ablated_log_probs = F.log_softmax(ablated_logits.to(torch.float32), dim=-1)
    targets = confirmed_token_ids.to(torch.long).view(-1, 1)
    kl_values = (full_log_probs.exp() * (full_log_probs - ablated_log_probs)).sum(dim=-1)
    full_target = full_log_probs.gather(dim=-1, index=targets).squeeze(-1)
    ablated_target = ablated_log_probs.gather(dim=-1, index=targets).squeeze(-1)
    full_argmax = full_logits.argmax(dim=-1)
    ablated_argmax = ablated_logits.argmax(dim=-1)
    target_flat = targets.squeeze(-1)
    return LogitComparison(
        kl_full_to_ablated=float(kl_values.mean().item()),
        target_logprob_drop=float((full_target - ablated_target).mean().item()),
        argmax_flip_rate=float((full_argmax != ablated_argmax).to(torch.float32).mean().item()),
        confirmed_argmax_match_rate=float((ablated_argmax == target_flat).to(torch.float32).mean().item()),
    )


def mean_summary(
    method: str,
    *,
    retention: float,
    comparisons: Sequence[LogitComparison],
    kept_counts: Sequence[float],
) -> AblationSummary:
    if not comparisons:
        raise RecordSchemaError("comparisons", "non-empty", "empty")
    return AblationSummary(
        method=method,
        retention=retention,
        samples=len(comparisons),
        avg_kept_candidates=sum(kept_counts) / len(kept_counts),
        kl_full_to_ablated=sum(item.kl_full_to_ablated for item in comparisons) / len(comparisons),
        target_logprob_drop=sum(item.target_logprob_drop for item in comparisons) / len(comparisons),
        argmax_flip_rate=sum(item.argmax_flip_rate for item in comparisons) / len(comparisons),
        confirmed_argmax_match_rate=sum(item.confirmed_argmax_match_rate for item in comparisons) / len(comparisons),
    )
