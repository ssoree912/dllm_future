#!/usr/bin/env python
"""Collect the RULER-NIAH prompt-eviction sweep into a policy x keep_ratio table.

Reads every ``<run-root>/<cell>/results.json`` (written by ``eval.py``) and prints
needle_recall (primary, lower-variance) and exact_match (confirm) per cell. The decision
is the ``oracle_needle - attention`` gap: large ⇒ headroom for a learned prompt scorer,
~0 ⇒ the attention heuristic already captures the needle (direction dead).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _metric(results: dict, task: str, name: str) -> float | None:
    block = results.get("results", {}).get(task, {})
    # lm-eval keys look like "needle_recall,none".
    for key, val in block.items():
        if key == name or key.startswith(name + ","):
            try:
                return float(val)
            except (TypeError, ValueError):
                return None
    return None


def _load_cell(run_dir: Path) -> dict | None:
    rj = run_dir / "results.json"
    if not rj.exists():
        return None
    data = json.loads(rj.read_text())
    return {
        "needle_recall": _metric(data, "ruler_niah", "needle_recall"),
        "exact_match": _metric(data, "ruler_niah", "exact_match"),
    }


def _fmt(v: float | None) -> str:
    return "   -  " if v is None else f"{v:6.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, type=Path)
    args = ap.parse_args()

    cells: dict[tuple[str, str], dict] = {}
    full: dict | None = None
    for run_dir in sorted(args.run_root.iterdir()):
        if not run_dir.is_dir():
            continue
        name = run_dir.name
        if name.startswith("full"):
            full = _load_cell(run_dir)
            continue
        m = re.match(r"([a-z_]+)_r([0-9.]+)$", name)
        if not m:
            continue
        loaded = _load_cell(run_dir)
        if loaded is not None:
            cells[(m.group(1), m.group(2))] = loaded

    ratios = sorted({r for _, r in cells}, key=float)
    policies = ["recency", "attention", "oracle_needle"]

    for metric in ("needle_recall", "exact_match"):
        print(f"\n=== {metric} (full={_fmt((full or {}).get(metric))}) ===")
        header = "policy".ljust(14) + "".join(f"r={r:<7}" for r in ratios)
        print(header)
        for pol in policies:
            row = pol.ljust(14)
            for r in ratios:
                row += _fmt(cells.get((pol, r), {}).get(metric)) + "  "
            print(row)
        # Decision gap per ratio.
        gap = "oracle-attn".ljust(14)
        for r in ratios:
            o = cells.get(("oracle_needle", r), {}).get(metric)
            a = cells.get(("attention", r), {}).get(metric)
            gap += (_fmt(o - a) if o is not None and a is not None else "   -  ") + "  "
        print(gap)

    print(
        "\nDecision: large positive oracle-attn gap => prompt-KV eviction has headroom "
        "a learned scorer could capture. Gap ~0 => attention already finds the needle "
        "(direction dead)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
