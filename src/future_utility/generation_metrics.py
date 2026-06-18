from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PredictionScore:
    strict_exact_match: bool
    flexible_exact_match: bool
    strict_prediction: str | None
    flexible_prediction: str | None
    target: str


def score_prediction(*, prediction: str, target: str) -> PredictionScore:
    normalized_target = normalize_numeric_answer(extract_gold_answer(target))
    strict_prediction = extract_strict_answer(prediction)
    flexible_prediction = extract_flexible_answer(prediction)
    return PredictionScore(
        strict_exact_match=(
            strict_prediction is not None
            and normalize_numeric_answer(strict_prediction) == normalized_target
        ),
        flexible_exact_match=(
            flexible_prediction is not None
            and normalize_numeric_answer(flexible_prediction) == normalized_target
        ),
        strict_prediction=strict_prediction,
        flexible_prediction=flexible_prediction,
        target=normalized_target,
    )


def extract_gold_answer(target: str) -> str:
    if "####" in target:
        return target.rsplit("####", maxsplit=1)[-1]
    return target


def extract_strict_answer(prediction: str) -> str | None:
    match = re.search(r"####\s*(\-?[$0-9.,]+)", prediction)
    return match.group(1) if match is not None else None


def extract_flexible_answer(prediction: str) -> str | None:
    matches = re.findall(r"\-?[$0-9.,]{2,}|\-?[0-9]+", prediction)
    return matches[-1] if matches else None


def normalize_numeric_answer(answer: str) -> str:
    normalized = answer.strip().replace(",", "").replace("$", "")
    if normalized.endswith("."):
        normalized = normalized[:-1]
    return normalized.strip()
