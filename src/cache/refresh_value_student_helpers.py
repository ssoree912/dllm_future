"""Proxy to d2Cache's refresh_value_student_helpers."""
from __future__ import annotations

import sys
from pathlib import Path

_D2C_SRC = str(Path("/workspace/dllm/d2Cache/src"))


def _load():
    if _D2C_SRC not in sys.path:
        sys.path.insert(0, _D2C_SRC)
    from cache import refresh_value_student_helpers as _m  # type: ignore[import]
    return _m


def __getattr__(name: str):
    return getattr(_load(), name)
