from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from typing_extensions import assert_never

from src.cache.base import CacheState, StaticdCacheLayer, dCache
from src.frame import Frame, FrameDelta

from .cache_budget import topk_keep_indices_by_count
from .evaluate_ablation import LayerPolicy
from .records import TeacherLabelArtifact


@dataclass(frozen=True, slots=True)
class PromptMismatchError(ValueError):
    sample_id: str
    expected_len: int
    actual_len: int

    def __str__(self) -> str:
        return (
            f"label prompt for {self.sample_id} does not match generated prompt "
            f"({self.expected_len} != {self.actual_len})"
        )


class TeacherOracleCache(dCache):
    def __init__(
        self,
        model_config,
        *,
        artifact: TeacherLabelArtifact,
        keep_count: int,
        layer_policy: LayerPolicy = LayerPolicy.MEAN,
    ):
        super().__init__(model_config, layer_class_to_replicate=StaticdCacheLayer)
        self.artifact = artifact
        self.keep_count = keep_count
        self.layer_policy = layer_policy
        self._prompt_keep_mask: torch.Tensor | None = None

    def on_step_end(self, block_mask: torch.Tensor, frame: Frame, delta: FrameDelta):
        self._prompt_keep_mask = prompt_keep_mask_for_frame(
            frame,
            artifact=self.artifact,
            keep_count=self.keep_count,
            layer_policy=self.layer_policy,
        )
        super().on_step_end(block_mask, frame, delta)

    @contextmanager
    def model_forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        with super().model_forward(x=x, position_ids=position_ids, attention_mask=attention_mask) as ctx:
            if self.state is CacheState.DECODE and self._prompt_keep_mask is not None:
                ctx.attention_mask = apply_prompt_key_mask(
                    attention_mask=ctx.attention_mask,
                    prompt_keep_mask=self._prompt_keep_mask.to(device=x.device),
                    seq_len=x.size(1),
                    query_len=ctx.input_embeds.size(1),
                    dtype=x.dtype,
                )
            yield ctx


def prompt_keep_mask_for_frame(
    frame: Frame,
    *,
    artifact: TeacherLabelArtifact,
    keep_count: int,
    layer_policy: LayerPolicy,
) -> torch.Tensor:
    prompts = frame.as_batch().prompts.detach().cpu()
    if prompts.size(0) != 1:
        raise PromptMismatchError(artifact.sample_id, artifact.prompt_len, int(prompts.size(1)))
    expected_prompt = artifact.input_ids[: artifact.prompt_len].to(torch.long)
    actual_prompt = prompts[0].to(torch.long)
    if not torch.equal(expected_prompt, actual_prompt):
        raise PromptMismatchError(artifact.sample_id, artifact.prompt_len, int(actual_prompt.numel()))
    keep = prompt_keep_mask(
        teacher_norm=artifact.teacher_norm,
        candidate_indices=artifact.candidate_indices,
        prompt_len=artifact.prompt_len,
        keep_count=keep_count,
        layer_policy=layer_policy,
    )
    return keep.unsqueeze(0).to(device=frame.prompts.device)


def prompt_keep_mask(
    *,
    teacher_norm: torch.Tensor,
    candidate_indices: torch.Tensor,
    prompt_len: int,
    keep_count: int,
    layer_policy: LayerPolicy = LayerPolicy.MEAN,
) -> torch.Tensor:
    scores = _scores_for_policy(teacher_norm, keep_count=keep_count, layer_policy=layer_policy)
    keep_relative = topk_keep_indices_by_count(scores, keep_count=keep_count)[0]
    keep_positions = candidate_indices.to(torch.long).index_select(dim=0, index=keep_relative)
    if torch.any((keep_positions < 0) | (keep_positions >= prompt_len)):
        raise PromptMismatchError("candidate_indices", prompt_len, int(keep_positions.numel()))
    return torch.zeros(prompt_len, dtype=torch.bool).scatter_(dim=0, index=keep_positions, value=True)


def apply_prompt_key_mask(
    *,
    attention_mask: torch.Tensor | None,
    prompt_keep_mask: torch.Tensor,
    seq_len: int,
    query_len: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    batch_size, prompt_len = prompt_keep_mask.shape
    response_len = seq_len - prompt_len
    response_keep = torch.ones((batch_size, response_len), dtype=torch.bool, device=prompt_keep_mask.device)
    key_keep = torch.cat([prompt_keep_mask, response_keep], dim=-1)
    additive = key_keep[:, None, None, :].expand(batch_size, 1, query_len, seq_len)
    additive = (1.0 - additive.to(dtype)) * torch.finfo(dtype).min
    return additive if attention_mask is None else attention_mask + additive


def _scores_for_policy(
    teacher_norm: torch.Tensor,
    *,
    keep_count: int,
    layer_policy: LayerPolicy,
) -> torch.Tensor:
    match layer_policy:
        case LayerPolicy.MEAN:
            return teacher_norm.mean(dim=0, keepdim=True)
        case LayerPolicy.LAST:
            return teacher_norm[-1:, :]
        case LayerPolicy.PER_LAYER_MEAN:
            per_layer = topk_keep_indices_by_count(teacher_norm, keep_count=keep_count)
            votes = torch.zeros_like(teacher_norm, dtype=torch.float32).scatter_(dim=-1, index=per_layer, value=1.0)
            return votes.mean(dim=0, keepdim=True)
        case unreachable:
            assert_never(unreachable)
