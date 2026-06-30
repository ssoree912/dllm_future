from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from src.cache import dCache
from src.frame import DecodeRecord, Frame
from src.generation.utils import (
    get_block_mask,
    get_initial_new_tokens,
    register,
)
from src.generation.vanilla_capture import (
    generation_capture_context,
    output_attentions_for_capture,
)
from src.generation.vanilla_step import generate_step
from src.generation.vanilla_block import maybe_extend_new_block
from src.generation.vanilla_unmasking import confidence_unmasking
from src.utils import is_block_diffusion

if TYPE_CHECKING:
    from src.future_utility.oracle_capture import OracleCapture


@register("vanilla")
def vanilla_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int | None,
    attention_mask: torch.Tensor | None = None,
    alg: str = "maskgit_plus",
    block_length: int = 32,
    num_transfer_tokens: int = 1,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    sigma: float | None = None,
    mask_token_id: int | None = None,
    eos_token_id: int | None = None,
    stop_until_eos: bool = False,
    gamma: float | None = None,
    debias: bool = False,
    clip_alpha: float | None = None,
    threshold: float | None = None,
    factor: float | None = None,
    output_hidden_states: bool = False,
    output_probs: bool = False,
    output_attentions: bool | None = None,
    oracle_capture: "OracleCapture | None" = None,
    cache: dCache | None = None,
) -> DecodeRecord:
    """
    Vanilla generation for diffusion large language models.
    Args:
        model: Mask predictor.
        input_ids: Prompt token ids.
        max_new_tokens: Maximum number of tokens to generate. If None, block diffusion decoding grows until EOS.
        block_length: Block length, less than or equal to max_new_tokens. If less than max_new_tokens, it means using semi_autoregressive remasking.
        num_transfer_tokens: Minimum number of tokens to transfer per decoding step.
        temperature: Categorical distribution sampling temperature.
        mask_token_id: The token id of [MASK].
        eos_token_id: The token id of [EOS]. It must be provided if stop_until_eos is set.
        top_k: The number of highest probability tokens to keep for one generation step.
        top_p: The cumulative probability threshold for nucleus sampling.
        sigma: The standard deviation of the Gaussian kernel used in decoding with certainty prior, see https://arxiv.org/abs/2509.23094.
        threshold: A threshold for remasking. If provided, all tokens whose confidence is above this threshold will be kept.
        factor: factor-based parallel decoding factor, see https://arxiv.org/pdf/2505.22618.
        output_hidden_states: Whether to return the hidden states of all decoded tokens from layers.
        output_probs: Whether to return the probs of all tokens.
    """
    assert isinstance(mask_token_id, int)
    if stop_until_eos:
        assert isinstance(eos_token_id, int)
    if max_new_tokens is None:
        assert stop_until_eos and isinstance(eos_token_id, int)

    block_aligned = is_block_diffusion(model)
    initial_frame = (
        Frame.create_initial_frame(
            input_ids,
            num_new_tokens=get_initial_new_tokens(
                input_ids.size(-1),
                block_length,
                max_new_tokens,
                block_aligned=block_aligned,
            ),
            mask_token_id=mask_token_id,
        )
        .to(device=model.device, dtype=model.dtype)
        .as_batch()
    )
    frame = initial_frame

    def unmasking_fn(
        active_seq_idx: torch.Tensor,
        scores: torch.Tensor,
        probs: torch.Tensor,
        transfer_index_mask: torch.Tensor,
        block_mask: torch.Tensor,
        num_transfer_tokens: int,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]]:
        return (
            confidence_unmasking(
                scores=scores,
                transfer_index_mask=transfer_index_mask & block_mask,
                min_transfer_tokens=num_transfer_tokens,
                threshold=threshold,
                factor=factor,
                gamma=gamma,
                p=probs,
            ),
            {},
        )

    deltas = []
    block_idx = 0
    output_attentions = output_attentions or output_attentions_for_capture(oracle_capture)

    while True:
        block_mask = get_block_mask(
            frame, block_idx, block_length, block_aligned=block_aligned
        )
        if not torch.any(block_mask):
            break
        total_length = frame.prompts.size(-1) + frame.generated_tokens.size(-1)
        if attention_mask is not None and attention_mask.size(-1) < total_length:
            attention_mask = F.pad(
                attention_mask, (0, total_length - attention_mask.size(-1)), value=1
            )

        start_frame = frame.clone()
        if cache is not None:
            cache.on_block_start(block_mask, frame)
        block_deltas = []
        while True:
            if cache is not None:
                cache.on_step_start(block_mask, frame)
            with generation_capture_context(oracle_capture):
                delta = generate_step(
                    model=model,
                    frame=frame,
                    block_mask=block_mask,
                    num_transfer_tokens=num_transfer_tokens,
                    unmasking_fn=unmasking_fn,
                    block_length=block_length,
                    max_new_tokens=max_new_tokens,
                    attention_mask=attention_mask,
                    cache=cache,
                    alg=alg,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    sigma=sigma,
                    mask_token_id=mask_token_id,
                    eos_token_id=eos_token_id,
                    stop_until_eos=stop_until_eos,
                    debias=debias,
                    clip_alpha=clip_alpha,
                    output_hidden_states=output_hidden_states,
                    output_probs=output_probs,
                    output_attentions=output_attentions,
                )
            if delta is None:
                break
            if cache is not None:
                cache.on_step_end(block_mask, frame, delta)

            prev_length = frame.generated_tokens.size(-1)
            block_deltas.append(delta.to("cpu"))
            frame = frame.apply_delta(delta, mask_token_id=mask_token_id)
            if frame.generated_tokens.size(-1) > prev_length:
                break

        if cache is not None:
            cache.on_block_end(block_mask, start_frame, block_deltas)

        deltas.extend(block_deltas)
        block_idx += 1

    return DecodeRecord(
        initial_frame=initial_frame.to("cpu"),
        deltas=deltas,
        block_length=block_length,
    )
