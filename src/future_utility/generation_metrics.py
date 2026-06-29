from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, assert_never

from latex2sympy2_extended import NormalizationConfig
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

AnswerMetric = Literal["gsm8k", "math"]


@dataclass(frozen=True, slots=True)
class PredictionScore:
    strict_exact_match: bool
    flexible_exact_match: bool
    math_verify: bool
    strict_prediction: str | None
    flexible_prediction: str | None
    target: str


def score_prediction(*, prediction: str, target: str, metric: AnswerMetric = "gsm8k") -> PredictionScore:
    match metric:
        case "gsm8k":
            return score_gsm8k_prediction(prediction=prediction, target=target)
        case "math":
            return score_math_prediction(prediction=prediction, target=target)
        case unreachable:
            assert_never(unreachable)


def score_gsm8k_prediction(*, prediction: str, target: str) -> PredictionScore:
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
        math_verify=False,
        strict_prediction=strict_prediction,
        flexible_prediction=flexible_prediction,
        target=normalized_target,
    )


def score_math_prediction(*, prediction: str, target: str) -> PredictionScore:
    normalized_target = normalize_math_answer(target)
    strict_prediction = extract_last_boxed_content(prediction)
    flexible_prediction = extract_math_answer(prediction)
    normalized_prediction = normalize_math_answer(flexible_prediction) if flexible_prediction is not None else None
    exact = normalized_prediction is not None and normalized_prediction == normalized_target
    verified = math_verify_answer(prediction=prediction, target=target)
    return PredictionScore(
        strict_exact_match=strict_prediction is not None and normalize_math_answer(strict_prediction) == normalized_target,
        flexible_exact_match=exact or verified,
        math_verify=verified,
        strict_prediction=strict_prediction,
        flexible_prediction=normalized_prediction,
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


def extract_last_boxed_content(text: str) -> str | None:
    spans = _find_boxed_spans(text)
    if not spans:
        return None
    return spans[-1]


def extract_math_answer(text: str) -> str | None:
    boxed = extract_last_boxed_content(text)
    if boxed:
        return boxed
    for pattern in (
        r"Final Answer:\s*The final answer is\s*(.*?)(?:\.\s*I hope it is correct\.?\s*$|$)",
        r"Final Answer:\s*(.*?)(?:$|\n)",
        r"final answer is\s*(.*?)(?:$|\n)",
        r"answer is\s*(.*?)(?:$|\n)",
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match is not None:
            candidate = match.group(1).strip()
            if candidate:
                return candidate
    return None


def normalize_math_answer(answer: str) -> str:
    normalized = answer.strip()
    for before, after in MATH_SUBSTITUTIONS:
        normalized = normalized.replace(before, after)
    for expr in MATH_REMOVED_EXPRESSIONS:
        normalized = normalized.replace(expr, "")
    normalized = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", r"$\3$", normalized)
    normalized = re.sub(r"\\text\{(.*?)\}", r"\1", normalized)
    normalized = re.sub(r"\\textbf\{(.*?)\}", r"\1", normalized)
    normalized = re.sub(r"\\overline\{(.*?)\}", r"\1", normalized)
    normalized = re.sub(r"\\boxed\{(.*?)\}", r"\1", normalized)
    normalized = re.sub(r"\\box\{(.*?)\}", r"\1", normalized)
    normalized = re.sub(r"(frac)([^{])(.)", r"frac{\2}{\3}", normalized)
    normalized = re.sub(r"(sqrt)([^{])", r"sqrt{\2}", normalized)
    normalized = normalized.replace("$", "").strip()
    if normalized.replace(",", "").isdigit():
        normalized = normalized.replace(",", "")
    return normalized


def math_verify_answer(*, prediction: str, target: str) -> bool:
    try:
        gold = parse(
            f"${target}$",
            extraction_mode="first_match",
            extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
        )
        if len(gold) == 0:
            return False
        parsed_prediction = parse(
            prediction,
            extraction_mode="first_match",
            extraction_config=[
                LatexExtractionConfig(
                    normalization_config=NormalizationConfig(
                        nits=False,
                        malformed_operators=False,
                        basic_latex=True,
                        equations=True,
                        boxed="all",
                        units=True,
                    ),
                    boxed_match_priority=0,
                    try_extract_without_anchor=False,
                )
            ],
        )
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
        return False
    return bool(verify(parsed_prediction, gold))


def _find_boxed_spans(text: str) -> list[str]:
    spans: list[str] = []
    for match in re.finditer(r"\\(?:boxed|box)\s*\{", text):
        idx = match.end()
        depth = 1
        while idx < len(text) and depth > 0:
            if text[idx] == "{":
                depth += 1
            elif text[idx] == "}":
                depth -= 1
            idx += 1
        if depth == 0:
            spans.append(text[match.end() : idx - 1].strip())
    return spans


MATH_SUBSTITUTIONS = (
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
    ("\\left", ""),
    ("\\right", ""),
)

MATH_REMOVED_EXPRESSIONS = (
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "ft",
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
)
