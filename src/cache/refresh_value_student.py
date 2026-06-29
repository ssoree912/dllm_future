"""Proxy to d2Cache's RefreshValueStudentCache."""
from __future__ import annotations

import sys
from pathlib import Path

_D2C_SRC = str(Path("/workspace/dllm/d2Cache/src"))


def _load():
    if _D2C_SRC not in sys.path:
        sys.path.insert(0, _D2C_SRC)
    from cache.refresh_value_student import RefreshValueStudentCache  # type: ignore[import]
    return RefreshValueStudentCache


def __getattr__(name: str):
    if name == "RefreshValueStudentCache":
        return _load()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
