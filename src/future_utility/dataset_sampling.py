from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from .records import JsonValue, RecordSchemaError

SamplingStrategy: TypeAlias = Literal["first", "representative", "balanced"]


@dataclass(frozen=True, slots=True)
class SamplingMetadata:
    stratum_key: str
    reasoning_steps: int
    reasoning_step_bucket: str
    question_words: int
    question_length_bucket: str

    def to_flat_metadata(self) -> dict[str, JsonValue]:
        return {
            "stratum_key": self.stratum_key,
            "reasoning_steps": self.reasoning_steps,
            "reasoning_step_bucket": self.reasoning_step_bucket,
            "question_words": self.question_words,
            "question_length_bucket": self.question_length_bucket,
        }


@dataclass(frozen=True, slots=True)
class SampledJsonlRow:
    row: dict[str, JsonValue]
    source_index: int
    metadata: SamplingMetadata


def derive_sampling_metadata(row: Mapping[str, JsonValue]) -> SamplingMetadata:
    question = _problem_text(row)
    answer = _string_field(row, "answer")
    reasoning_steps = answer.count("<<")
    question_words = len(question.split())
    step_bucket = _reasoning_step_bucket(reasoning_steps)
    question_bucket = _question_length_bucket(question_words)
    return SamplingMetadata(
        stratum_key=f"{step_bucket}|{question_bucket}",
        reasoning_steps=reasoning_steps,
        reasoning_step_bucket=step_bucket,
        question_words=question_words,
        question_length_bucket=question_bucket,
    )


def select_jsonl_samples(
    path: str | Path,
    *,
    limit: int,
    strategy: SamplingStrategy = "representative",
    seed: int = 42,
) -> list[SampledJsonlRow]:
    if limit <= 0:
        raise RecordSchemaError("limit", "> 0", str(limit))
    rows = list(read_jsonl_rows(path))
    if not rows:
        raise RecordSchemaError("dataset", "at least one JSONL sample", "empty")
    capped_limit = min(limit, len(rows))
    match strategy:
        case "first":
            return rows[:capped_limit]
        case "representative":
            return _representative_sample(rows, limit=capped_limit, seed=seed)
        case "balanced":
            return _balanced_sample(rows, limit=capped_limit, seed=seed)
        case unreachable:
            raise RecordSchemaError("sampling_strategy", "first|representative|balanced", str(unreachable))


def write_sampled_jsonl(
    *,
    source_path: str | Path,
    output_path: str | Path,
    limit: int,
    strategy: SamplingStrategy = "representative",
    seed: int = 42,
) -> int:
    selected = select_jsonl_samples(source_path, limit=limit, strategy=strategy, seed=seed)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for item in selected:
            row = dict(item.row)
            row["_fu_source_index"] = item.source_index
            row["_fu_sampling_strategy"] = strategy
            row["_fu_sampling_seed"] = seed
            for key, value in item.metadata.to_flat_metadata().items():
                row[f"_fu_{key}"] = value
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(selected)


def read_jsonl_rows(path: str | Path) -> Iterator[SampledJsonlRow]:
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            stripped = line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                raise RecordSchemaError("jsonl row", "object", type(parsed).__name__)
            row = {str(key): _json_value(value) for key, value in parsed.items()}
            yield SampledJsonlRow(
                row=row,
                source_index=_source_index(row, fallback=index),
                metadata=derive_sampling_metadata(row),
            )


def _representative_sample(
    rows: list[SampledJsonlRow],
    *,
    limit: int,
    seed: int,
) -> list[SampledJsonlRow]:
    groups = _groups(rows)
    quotas = _proportional_quotas(groups, total=len(rows), limit=limit)
    selected: list[SampledJsonlRow] = []
    for key, quota in quotas.items():
        selected.extend(_stable_group_order(groups[key], seed=seed)[:quota])
    if len(selected) < limit:
        selected_ids = {item.source_index for item in selected}
        remaining = [item for item in rows if item.source_index not in selected_ids]
        selected.extend(_stable_group_order(remaining, seed=seed)[: limit - len(selected)])
    return _stable_group_order(selected, seed=seed)


def _balanced_sample(
    rows: list[SampledJsonlRow],
    *,
    limit: int,
    seed: int,
) -> list[SampledJsonlRow]:
    groups = {
        key: _stable_group_order(group_rows, seed=seed)
        for key, group_rows in sorted(_groups(rows).items())
    }
    selected: list[SampledJsonlRow] = []
    offset = 0
    while len(selected) < limit:
        added = False
        for group_rows in groups.values():
            if offset < len(group_rows):
                selected.append(group_rows[offset])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        offset += 1
    return selected


def _proportional_quotas(
    groups: Mapping[str, list[SampledJsonlRow]],
    *,
    total: int,
    limit: int,
) -> dict[str, int]:
    floors: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for key, rows in groups.items():
        exact = len(rows) * limit / total
        quota = int(exact)
        floors[key] = quota
        assigned += quota
        remainders.append((exact - quota, key))
    for _, key in sorted(remainders, reverse=True)[: limit - assigned]:
        floors[key] += 1
    return floors


def _groups(rows: Iterable[SampledJsonlRow]) -> dict[str, list[SampledJsonlRow]]:
    groups: dict[str, list[SampledJsonlRow]] = defaultdict(list)
    for row in rows:
        groups[row.metadata.stratum_key].append(row)
    return groups


def _stable_group_order(rows: Iterable[SampledJsonlRow], *, seed: int) -> list[SampledJsonlRow]:
    return sorted(rows, key=lambda item: _stable_key(item, seed=seed))


def _stable_key(row: SampledJsonlRow, *, seed: int) -> str:
    sample_id = str(row.row.get("unique_id", row.source_index))
    return hashlib.sha1(f"{seed}:{sample_id}:{row.source_index}".encode("utf-8")).hexdigest()


def _reasoning_step_bucket(steps: int) -> str:
    if steps <= 1:
        return "step_0_1"
    if steps >= 6:
        return "step_6_plus"
    return f"step_{steps}"


def _question_length_bucket(words: int) -> str:
    if words <= 33:
        return "q_short"
    if words <= 43:
        return "q_medium"
    if words <= 55:
        return "q_long"
    return "q_xlong"


def _string_field(row: Mapping[str, JsonValue], key: str) -> str:
    value = row.get(key, "")
    return value if isinstance(value, str) else str(value)


def _problem_text(row: Mapping[str, JsonValue]) -> str:
    question = _string_field(row, "question")
    if question:
        return question
    problem = _string_field(row, "problem")
    if problem:
        return problem
    return _string_field(row, "prompt")


def _json_value(value: JsonValue | None) -> JsonValue:
    match value:
        case bool() | int() | float() | str():
            return value
        case None:
            return ""
        case _:
            return str(value)


def _source_index(row: Mapping[str, JsonValue], *, fallback: int) -> int:
    raw = row.get("_fu_source_index", fallback)
    if isinstance(raw, bool):
        return fallback
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return fallback
