from __future__ import annotations

import torch
import torch.nn.functional as F

from src.frame import INVALID_TOKEN_ID, Frame, FrameDelta
from src.generation.utils import check_can_generate


def maybe_extend_new_block(
    frame: Frame,
    delta: FrameDelta,
    block_length: int,
    active_seq_idx: torch.Tensor,
    block_mask: torch.Tensor,
    num_transfer_tokens: int,
    stop_until_eos: bool,
    mask_token_id: int,
    eos_token_id: int | None,
    max_new_tokens: int | None,
):
    """
    Append a masked block when block diffusion generation exhausts the current block.

    The returned delta first applies the sampled token updates, then inserts a
    new masked suffix if the active sequences still need room to continue.
    """
    batch_size, gen_length = frame.generated_tokens.shape
    device = frame.generated_tokens.device

    next_frame = frame.apply_delta(delta, mask_token_id=mask_token_id)
    full_block_mask = torch.zeros(
        (batch_size, gen_length), dtype=torch.bool, device=device
    )
    full_block_mask[active_seq_idx] = block_mask
    can_continue_block = check_can_generate(
        next_frame,
        eligible_mask=full_block_mask,
        num_transfer_tokens=num_transfer_tokens,
        stop_until_eos=stop_until_eos,
        mask_token_id=mask_token_id,
        eos_token_id=eos_token_id,
    )
    eos_seen = (
        (next_frame.generated_tokens == eos_token_id).any(dim=-1)
        if eos_token_id is not None
        else torch.zeros(batch_size, dtype=torch.bool, device=device)
    )
    if torch.any(can_continue_block) or (stop_until_eos and torch.all(eos_seen)):
        return delta

    append_length = block_length
    if max_new_tokens is not None:
        append_length = min(block_length, max_new_tokens - gen_length)
        if append_length <= 0:
            return delta

    full_decoded_tokens = torch.full(
        (batch_size, gen_length),
        INVALID_TOKEN_ID,
        dtype=torch.long,
        device=device,
    )
    full_decoded_tokens[active_seq_idx] = delta.decoded_tokens
    full_decoded_tokens = F.pad(
        full_decoded_tokens, (0, append_length), value=mask_token_id
    )

    full_confidence = full_probs = None
    if delta.confidence is not None:
        full_confidence = torch.full(
            (batch_size, gen_length),
            -torch.inf,
            dtype=delta.confidence.dtype,
            device=device,
        )
        full_confidence[active_seq_idx] = delta.confidence
        full_confidence = F.pad(full_confidence, (0, append_length), value=-torch.inf)

    if delta.probs is not None:
        full_probs = torch.full(
            (batch_size, gen_length, delta.probs.size(-1)),
            -torch.inf,
            dtype=delta.probs.dtype,
            device=device,
        )
        full_probs[active_seq_idx] = delta.probs
        full_probs = F.pad(full_probs, (0, 0, 0, append_length), value=-torch.inf)

    insert_index = torch.full(
        (batch_size, append_length),
        gen_length,
        dtype=torch.long,
        device=device,
    )
    insert_src_index = (
        gen_length + torch.arange(append_length, dtype=torch.long, device=device)
    ).expand(batch_size, -1)

    return FrameDelta(
        transfer_index=delta.transfer_index,
        decoded_tokens=full_decoded_tokens,
        confidence=full_confidence,
        probs=full_probs,
        intermediate=delta.intermediate,
        insert_index=insert_index,
        insert_src_index=insert_src_index,
        extra=delta.extra,
    )
