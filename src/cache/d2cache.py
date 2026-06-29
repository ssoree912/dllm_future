import torch
import torch.nn as nn
import torch.nn.functional as F

from contextlib import contextmanager

from src.cache.base import AttentionContext, CacheState, StaticdCacheLayer, dCache
from src.frame import Frame, FrameDelta
from src.utils import certainty_density, nucleus_select, top_up_mask_


class d2Cache(dCache):
    def __init__(
        self,
        model_config,
        rollout_p: float = 0.1,
        current_k: int = 32,
        sigma: float = 10.0,
        inflate_w: int = 4,
        mask_token_id: int | None = None,
    ):
        super().__init__(model_config, layer_class_to_replicate=StaticdCacheLayer)
        self._conf_cache: torch.Tensor | None = None
        self._full_q_mask: torch.Tensor | None = None
        self._density_score: torch.Tensor
        self._global_importance: torch.Tensor
        self.rollout_p = rollout_p
        self.current_k = current_k
        self.sigma = sigma
        self.inflate_w = inflate_w
        self._mask_token_id = mask_token_id

    @contextmanager
    def model_forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        with super().model_forward(
            x=x,
            position_ids=position_ids,
            attention_mask=attention_mask,
        ) as ctx:
            batch_size, seq_len, hidden_size = x.shape
            if self.state is CacheState.DECODE:
                if self._full_q_mask is None:
                    raise RuntimeError("d2Cache query mask is missing before decode.")
                self.active_q_mask = self.top_up_mask(
                    self._full_q_mask[self.active_seq_mask]
                )
                active_x = x[self.active_seq_mask]
                active_batch = active_x.size(0)
                ctx.input_embeds = active_x[self.active_q_mask].view(active_batch, -1, hidden_size)
                if position_ids is not None:
                    active_position_ids = position_ids[self.active_seq_mask]
                    ctx.position_ids = active_position_ids[self.active_q_mask].view(active_batch, -1)
            ctx.attention_mask = AttentionContext.convert_attention_mask(
                attention_mask,
                dtype=x.dtype,
                query_length=ctx.input_embeds.size(1),
                key_value_length=seq_len,
            )

            yield ctx

            if self.state is CacheState.DECODE:
                if ctx.logits is None or self.active_q_mask is None:
                    raise RuntimeError("d2Cache decode logits or query mask is missing.")
                active_batch = int(self.active_seq_mask.sum().item())
                active_logits = torch.zeros(
                    (active_batch, seq_len, ctx.logits.size(-1)),
                    dtype=ctx.logits.dtype,
                    device=ctx.logits.device,
                ).masked_scatter_(self.active_q_mask.unsqueeze(-1), ctx.logits)
                full_logits = torch.zeros(
                    (batch_size, seq_len, ctx.logits.size(-1)),
                    dtype=ctx.logits.dtype,
                    device=ctx.logits.device,
                )
                full_logits[self.active_seq_mask] = active_logits
                ctx.logits = full_logits

    @contextmanager
    def attention(
        self,
        layer_idx: int,
        x: torch.Tensor,
        q_proj: nn.Linear,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
        attention_mask: torch.Tensor | None = None,
    ):
        with super().attention(
            layer_idx,
            x,
            q_proj,
            k_proj,
            v_proj,
            attention_mask,
        ) as ctx:
            yield ctx

            if ctx.q.numel() == 0:
                return

            if ctx.attn_weights is None:
                raise RuntimeError(
                    'd2Cache requires attention weights; set attn_implementation="eager".'
                )

            if layer_idx == 0:
                self._attn_rollout = torch.eye(
                    ctx.attn_weights.size(-1),
                    device=x.device,
                    dtype=x.dtype,
                ).expand(x.size(0), -1, -1)
            self.accumulate_attn_rollout(ctx.attn_weights)

    def top_up_mask(self, q_mask: torch.Tensor) -> torch.Tensor:
        q_mask = q_mask.clone()
        selected_per_seq = q_mask.sum(dim=-1)
        _, gen_len = self._density_score.shape
        if torch.any(selected_per_seq != selected_per_seq.max()):
            combined_scores = torch.where(
                q_mask,
                -torch.inf,
                self._global_importance[self.active_seq_mask],
            )
            combined_scores[:, -gen_len:] += (
                combined_scores.max() + self._density_score[self.active_seq_mask]
            )
            top_up_mask_(q_mask, int(selected_per_seq.max()), combined_scores)
        return q_mask

    def accumulate_attn_rollout(self, attn_scores: torch.Tensor) -> None:
        batch_size, _heads, _query_len, seq_len = attn_scores.shape
        device, dtype = attn_scores.device, attn_scores.dtype

        if self.state is CacheState.PREFILL:
            effective_attn = attn_scores.mean(dim=1)
        else:
            if self.active_q_mask is None:
                raise RuntimeError("d2Cache active query mask is missing.")
            effective_attn = torch.eye(seq_len, device=device, dtype=dtype).repeat(
                batch_size,
                1,
                1,
            )
            effective_attn[self.active_q_mask] = attn_scores.mean(dim=1).reshape(
                -1,
                seq_len,
            )

        residual_attn = effective_attn + torch.eye(seq_len, device=device, dtype=dtype)
        residual_attn = residual_attn / residual_attn.sum(dim=-1, keepdim=True)
        self._attn_rollout = residual_attn @ self._attn_rollout

    def on_step_end(self, block_mask: torch.Tensor, frame: Frame, delta: FrameDelta):
        was_decode = self.state is CacheState.DECODE
        super().on_step_end(block_mask, frame, delta)
        confidence = delta.confidence
        if confidence is None:
            raise RuntimeError("d2Cache requires confidence scores from generation.")
        _batch_size, prompt_len = frame.prompts.shape
        _active_batch, gen_len = confidence.shape
        seq_len = prompt_len + gen_len
        active_block_mask = block_mask[self.active_seq_mask]
        new_frame = frame.apply_delta(delta)
        device = confidence.device

        if self._conf_cache is None:
            self._conf_cache = torch.full(
                (_batch_size, gen_len),
                -torch.inf,
                dtype=confidence.dtype,
                device=device,
            )
        elif self._conf_cache.shape != (_batch_size, gen_len):
            self._conf_cache = torch.full(
                (_batch_size, gen_len),
                -torch.inf,
                dtype=confidence.dtype,
                device=device,
            )
        self._conf_cache[self.active_seq_mask] = confidence

        remaining_mask = (
            new_frame.generated_tokens[self.active_seq_mask] == self._required_mask_token_id()
        )
        if was_decode:
            if self.active_q_mask is None:
                raise RuntimeError("d2Cache active query mask is missing after decode.")
            valid_mask = (
                self.active_q_mask[:, prompt_len:]
                & frame.generated_tokens[self.active_seq_mask]
                == self._required_mask_token_id()
            )
            active_rows = torch.where(self.active_seq_mask)[0]
            valid_rows, valid_cols = torch.where(valid_mask)
            if valid_rows.numel() > 0:
                self._conf_cache[active_rows[valid_rows], valid_cols] = confidence[valid_mask]

        block_size = active_block_mask.sum(dim=1, keepdim=True)
        meets_target = torch.cumsum(remaining_mask.int(), dim=1) >= self.current_k
        min_search_end = torch.argmax(meets_target.int(), dim=1, keepdim=True)
        min_search_end[~meets_target.any(dim=1, keepdim=True)] = gen_len - 1
        search_end = (((min_search_end // block_size) + 1) * block_size) - 1

        block_start_indices = torch.argmax(active_block_mask.int(), dim=1, keepdim=True)
        col_indices = torch.arange(gen_len, device=device)
        search_mask = (col_indices >= block_start_indices) & (col_indices <= search_end)

        scores = self._conf_cache[self.active_seq_mask] * certainty_density(
            ~remaining_mask,
            self.sigma,
        )
        scores[active_block_mask] += scores.max()
        _, indices = torch.topk(
            torch.where(search_mask & remaining_mask, scores, -torch.inf),
            k=min(self.current_k, remaining_mask.size(-1)),
            dim=-1,
        )
        selected_mask = (
            torch.zeros_like(remaining_mask, dtype=torch.bool).scatter_(1, indices, True)
            & remaining_mask
        )
        if self.model_config.model_type.lower() == "dream":
            response_mask = F.pad(selected_mask[:, 1:], (0, 1), value=False)
        else:
            response_mask = selected_mask

        transfer_src_index = (
            delta.transfer_src_index
            if delta.transfer_src_index is not None
            else delta.transfer_index
        )
        transfer_indices = (
            transfer_src_index if isinstance(transfer_src_index, tuple) else (transfer_src_index,)
        )
        active_rows = torch.where(self.active_seq_mask)[0]
        active_transfer_indices = tuple(transfer_indices[int(row)] for row in active_rows.tolist())
        lengths = torch.tensor([index.numel() for index in active_transfer_indices], device=device)
        row_indices = torch.repeat_interleave(
            torch.arange(len(active_transfer_indices), device=device),
            lengths,
        )
        if row_indices.numel() > 0:
            response_mask[row_indices, torch.cat(active_transfer_indices)] = True

        q_mask = F.pad(response_mask, (prompt_len, 0), value=False)
        global_importance_all = self._attn_rollout.sum(dim=1)
        global_importance = (
            global_importance_all[self.active_seq_mask]
            if global_importance_all.size(0) == _batch_size
            else global_importance_all
        )
        q_mask |= nucleus_select(global_importance, self.rollout_p, mask=~q_mask)

        if self.model_config.model_type.lower() == "dream":
            q_mask[:, prompt_len - 1] = selected_mask[:, 0]

        if self.inflate_w > 0:
            arange_t = torch.arange(seq_len, device=device).expand(q_mask.size(0), -1)
            masked_indices_next = torch.where(q_mask, arange_t, seq_len)
            next_selected = torch.cummin(
                torch.flip(masked_indices_next, dims=[-1]),
                dim=-1,
            ).values
            next_selected = torch.flip(next_selected, dims=[-1])
            dist_to_next = next_selected - arange_t

            masked_indices_prev = torch.where(q_mask, arange_t, -1)
            prev_selected = torch.cummax(masked_indices_prev, dim=-1).values
            dist_to_prev = arange_t - prev_selected

            gap_len = dist_to_next + dist_to_prev
            q_mask |= (
                (gap_len <= self.inflate_w)
                & (prev_selected >= 0)
                & (next_selected < seq_len)
            )

        if self._full_q_mask is None:
            self._full_q_mask = torch.zeros(_batch_size, seq_len, dtype=torch.bool, device=device)
            self._global_importance = torch.zeros(
                _batch_size,
                seq_len,
                dtype=global_importance.dtype,
                device=device,
            )
            self._density_score = torch.full(
                (_batch_size, gen_len),
                -torch.inf,
                dtype=scores.dtype,
                device=device,
            )
            self._full_q_mask[self.active_seq_mask] = q_mask
            self._global_importance[self.active_seq_mask] = global_importance
            self._density_score[self.active_seq_mask] = scores
        else:
            self._full_q_mask[self.active_seq_mask] = q_mask
            self._global_importance[self.active_seq_mask] = global_importance
            self._density_score[self.active_seq_mask] = scores

    def reset(self) -> None:
        super().reset()
        self._conf_cache = None
        self._full_q_mask = None

    def _required_mask_token_id(self) -> int:
        if self._mask_token_id is not None:
            return self._mask_token_id
        return self.mask_token_id
