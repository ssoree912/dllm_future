"""lm-eval scoring for the RULER-style NIAH-single diagnostic task.

Two metrics per example:
- ``exact_match``: the model's extracted number equals the needle number.
- ``needle_recall``: the needle number appears anywhere in the generation (substring).
  Lower-variance than exact_match; confirms the needle survived cache eviction.
"""

from __future__ import annotations

import re
from typing import Dict, List

_DIGITS_RE = re.compile(r"\d[\d,]*")


def doc_to_text(doc: dict) -> str:
    # The prompt already contains preamble + haystack + needle + question.
    return doc["input"]


def _normalize_number(text: str) -> str:
    return text.replace(",", "").strip()


def _first_number(text: str) -> str | None:
    m = _DIGITS_RE.search(text)
    return _normalize_number(m.group(0)) if m else None


def process_results(doc: dict, results: List[str]) -> Dict[str, float]:
    prediction = results[0] if results else ""
    gold = _normalize_number(str(doc["answer"]))

    pred_number = _first_number(prediction)
    exact_match = 1.0 if pred_number is not None and pred_number == gold else 0.0

    haystack = _normalize_number(prediction)
    needle_recall = 1.0 if gold and gold in haystack else 0.0

    return {"exact_match": exact_match, "needle_recall": needle_recall}
