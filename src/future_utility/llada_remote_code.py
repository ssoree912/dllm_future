from __future__ import annotations

import os
from typing import Final

LLADA_REMOTE_CODE_ENV: Final = "FUTURE_UTILITY_TRUST_LLADA_REMOTE_CODE"
_TRUTHY_VALUES: Final = frozenset({"1", "true", "yes", "on"})


def should_trust_remote_code(model_path: str) -> bool:
    if not model_path.strip():
        return False
    value = os.environ.get(LLADA_REMOTE_CODE_ENV, "")
    return value.strip().lower() in _TRUTHY_VALUES
