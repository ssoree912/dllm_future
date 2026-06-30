from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.future_utility.oracle_capture import OracleCapture


def output_attentions_for_capture(
    oracle_capture: OracleCapture | None,
) -> bool | None:
    if oracle_capture is None or not oracle_capture.config.capture_attention:
        return None
    return True


def generation_capture_context(
    oracle_capture: OracleCapture | None,
) -> AbstractContextManager[OracleCapture | None]:
    if oracle_capture is None:
        return nullcontext()

    from src.future_utility.oracle_capture import oracle_capture_context

    return oracle_capture_context(oracle_capture)
