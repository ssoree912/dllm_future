from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from src.cache import dCache
from src.frame import INVALID_TOKEN_ID, Frame, FrameDelta, Intermediate
from src.generation.utils import (
    check_can_generate,
    get_block_causal_attention_mask,
    prepare_logits_for_generation,
    sample_tokens,
)
from src.generation.vanilla_block import maybe_extend_new_block
from src.utils import certainty_density, is_block_diffusion


@torch.no_grad()
def generate_step(
    model,
    frame: Frame,
    block_mask: torch.Tensor,
    num_transfer_tokens: int,
    unmasking_fn: Callable,
    block_length: int,
    max_new_tokens: int | None = None,
    attention_mask: torch.Tensor | None = None,
    cache: dCache | None = None,
    alg: str = "maskgit_plus",
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: float | None = None,
    mask_token_id: int | None = None,
    eos_token_id: int | None = None,
    sigma: float | None = None,
    stop_until_eos: bool = False,
    debias: bool = False,
    clip_alpha: float | None = None,
    output_hidden_states: bool = False,
    output_probs: bool = False,
    output_attentions: bool | None = None,
) -> FrameDelta | None:
    frame = frame.as_batch()
    batch_size, prompt_length = frame.prompts.shape
    device = block_mask.device
    input_ids = torch.cat([frame.prompts, frame.generated_tokens], dim=-1)

    input_padding_mask = (
        attention_mask
        if attention_mask is not None and attention_mask.dim() == 2
        else None
    )

    if is_block_diffusion(model):
        attention_mask = get_block_causal_attention_mask(
            seq_length=input_ids.size(-1),
            block_length=block_length,
            batch_size=batch_size,
            device=device,
            attention_mask=input_padding_mask,
        )

    if input_padding_mask is not None:
        position_ids = input_padding_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(input_padding_mask == 0, 0)
    else:
        position_ids = (
            torch.arange(
                input_ids.size(-1),
                dtype=torch.long,
                device=device,
            )
            .unsqueeze(0)
            .expand(batch_size, -1)
        )

    can_generate = check_can_generate(
        frame,
        eligible_mask=block_mask,
        num_transfer_tokens=num_transfer_tokens,
        stop_until_eos=stop_until_eos,
        mask_token_id=mask_token_id,
        eos_token_id=eos_token_id,
    )
    if not torch.any(can_generate):
        return None
    active_seq_idx = torch.nonzero(can_generate, as_tuple=True)[0]

    remaining_mask = frame.generated_tokens == mask_token_id
    transfer_index_mask = remaining_mask.clone()

    if cache is not None:
        cache.active_seq_mask = can_generate

    if attention_mask is not None and attention_mask.size(0) == batch_size:
        attention_mask = attention_mask[active_seq_idx]
    block_mask = block_mask[active_seq_idx]
    forward_kwargs = {
        "attention_mask": attention_mask,
        "position_ids": position_ids[active_seq_idx],
        "output_hidden_states": output_hidden_states,
        "past_key_values": cache,
        "use_cache": cache is not None,
    }
    if output_attentions is not None:
        forward_kwargs["output_attentions"] = output_attentions
    outputs = model(input_ids[active_seq_idx], **forward_kwargs)

    logits = prepare_logits_for_generation(model, outputs.logits)
    if cache is not None and cache.active_q_mask is not None:
        active_q_mask = cache.active_q_mask
        if active_q_mask.size(0) == batch_size:
            active_q_mask = active_q_mask[active_seq_idx]
        if model.config.model_type.lower() == "dream":
            valid_mask = active_q_mask[:, prompt_length - 1 : -1]
        else:
            valid_mask = active_q_mask[:, prompt_length:]
        transfer_index_mask = transfer_index_mask[active_seq_idx] & valid_mask
    else:
        transfer_index_mask = transfer_index_mask[active_seq_idx]
    logits = logits[:, prompt_length:]

    confidence, x0, p = sample_tokens(
        logits,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        debias=debias,
        clip_alpha=clip_alpha,
        alg=alg,
    )
    scores = confidence = torch.where(transfer_index_mask, confidence, -torch.inf)
    if sigma is not None and sigma > 0:
        scores = confidence * certainty_density(
            ~remaining_mask[active_seq_idx], sigma=sigma
        )

    transfer_index, extra = unmasking_fn(
        active_seq_idx=active_seq_idx,
        scores=scores,
        probs=p,
        transfer_index_mask=transfer_index_mask,
        block_mask=block_mask,
        num_transfer_tokens=num_transfer_tokens,
    )
    if len(transfer_index) != int(active_seq_idx.numel()):
        raise ValueError(
            "Transfer selector must return one index tensor per active sequence."
        )

    full_transfer_index = [
        torch.tensor([], dtype=torch.long, device=device) for _ in range(batch_size)
    ]
    for seq_idx, index in zip(active_seq_idx.tolist(), transfer_index):
        full_transfer_index[seq_idx] = index

    delta = FrameDelta(
        transfer_index=tuple(full_transfer_index),
        decoded_tokens=torch.where(transfer_index_mask, x0, INVALID_TOKEN_ID),
        confidence=confidence,
        probs=(
            torch.where(transfer_index_mask.unsqueeze(-1), p, -torch.inf)
            if output_probs
            else None
        ),
        intermediate=Intermediate(
            hidden_states=(
                tuple((i, hs) for i, hs in enumerate(outputs.hidden_states))
                if output_hidden_states
                else tuple()
            )
        ),
        extra=extra,
    )
    if is_block_diffusion(model):
        return maybe_extend_new_block(
            frame,
            delta,
            block_length,
            active_seq_idx=active_seq_idx,
            block_mask=block_mask,
            num_transfer_tokens=num_transfer_tokens,
            stop_until_eos=stop_until_eos,
            mask_token_id=mask_token_id,
            eos_token_id=eos_token_id,
            max_new_tokens=max_new_tokens,
        )
    return delta
