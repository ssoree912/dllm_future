from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from typing_extensions import assert_never

import torch

from src.generation import decode_final_frame, generate

from .dataset_sampling import read_jsonl_rows
from .evaluate_ablation import LayerPolicy
from .generation_metrics import PredictionScore, score_prediction
from .llada_backend import _load_model_and_tokenizer
from .oracle_decode import OracleDecodeConfig
from .records import JsonValue, RecordSchemaError, TeacherLabelArtifact, load_teacher_artifact
from .teacher_oracle_cache import TeacherOracleCache, prompt_keep_mask
from .teachers import TeacherName

OracleGenerationMethod = Literal["full_origin", "attention", "gradient", "loo"]
STOP_WORDS: tuple[str, ...] = ("Question:", "</s>", "<|im_end|>")


@dataclass(frozen=True, slots=True)
class TeacherOracleGenerationConfig:
    dataset_path: Path
    model_path: str
    model_name: str
    method: OracleGenerationMethod
    labels_dir: Path | None
    device: str = "cuda"
    dtype: str = "bfloat16"
    attention_impl: str = "sdpa"
    limit: int = 10
    keep_count: int = 32
    layer_policy: LayerPolicy = LayerPolicy.MEAN
    max_new_tokens: int = 256
    block_length: int = 256
    out_samples: Path | None = None


@dataclass(frozen=True, slots=True)
class GenerationSampleResult:
    sample_id: str
    method: str
    prediction: str
    target: str
    score: PredictionScore
    kept_prompt_tokens: int | None
    prompt_tokens: int

    def to_jsonable(self) -> dict[str, JsonValue]:
        return {
            "sample_id": self.sample_id,
            "method": self.method,
            "prediction": self.prediction,
            "target": self.target,
            "strict_exact_match": self.score.strict_exact_match,
            "flexible_exact_match": self.score.flexible_exact_match,
            "strict_prediction": self.score.strict_prediction or "",
            "flexible_prediction": self.score.flexible_prediction or "",
            "kept_prompt_tokens": self.kept_prompt_tokens or 0,
            "prompt_tokens": self.prompt_tokens,
        }


@dataclass(frozen=True, slots=True)
class GenerationEvalSummary:
    method: str
    samples: int
    strict_exact_match: float
    flexible_exact_match: float
    avg_kept_prompt_tokens: float | None
    avg_prompt_tokens: float

    def to_jsonable(self) -> dict[str, JsonValue]:
        return {
            "method": self.method,
            "samples": self.samples,
            "strict_exact_match": self.strict_exact_match,
            "flexible_exact_match": self.flexible_exact_match,
            "avg_kept_prompt_tokens": self.avg_kept_prompt_tokens or 0.0,
            "avg_prompt_tokens": self.avg_prompt_tokens,
        }


def evaluate_teacher_oracle_generation(config: TeacherOracleGenerationConfig) -> GenerationEvalSummary:
    if config.limit <= 0:
        raise RecordSchemaError("limit", "> 0", str(config.limit))
    label_index = _load_label_index(config)
    model, tokenizer = _load_model_and_tokenizer(
        model_path=config.model_path,
        config=OracleDecodeConfig(
            backend="llada",
            model_path=config.model_path,
            model_name=config.model_name,
            device=config.device,
            dtype=config.dtype,
            attention_impl=config.attention_impl,
        ),
    )
    results: list[GenerationSampleResult] = []
    for row in list(read_jsonl_rows(config.dataset_path))[: config.limit]:
        sample_id = _sample_id(row.row, row.source_index)
        artifact = label_index.get(sample_id) if label_index is not None else None
        if label_index is not None and artifact is None:
            raise RecordSchemaError("sample label", sample_id, "missing")
        result = _evaluate_one(
            sample=row.row,
            sample_id=sample_id,
            model=model,
            tokenizer=tokenizer,
            artifact=artifact,
            config=config,
        )
        results.append(result)
    if config.out_samples is not None:
        _write_samples(config.out_samples, results)
    return _summary(config.method, results)


def _evaluate_one(
    *,
    sample: Mapping[str, JsonValue],
    sample_id: str,
    model,
    tokenizer,
    artifact: TeacherLabelArtifact | None,
    config: TeacherOracleGenerationConfig,
) -> GenerationSampleResult:
    prompt = f"Question: {_string_field(sample, 'question')}\nAnswer:"
    target = _string_field(sample, "answer")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=model.device)
    cache_cls = None
    kept_prompt_tokens = None
    if artifact is not None:
        kept_prompt_tokens = int(
            prompt_keep_mask(
                teacher_norm=artifact.teacher_norm,
                candidate_indices=artifact.candidate_indices,
                prompt_len=artifact.prompt_len,
                keep_count=config.keep_count,
                layer_policy=config.layer_policy,
            ).sum().item()
        )

        def cache_cls(model_config):
            return TeacherOracleCache(
                model_config,
                artifact=artifact,
                keep_count=config.keep_count,
                layer_policy=config.layer_policy,
            )

    with torch.no_grad():
        decode_record = generate(
            model,
            input_ids=input_ids,
            strategy="vanilla",
            attention_mask=attention_mask,
            max_new_tokens=config.max_new_tokens,
            block_length=config.block_length,
            num_transfer_tokens=1,
            temperature=0.0,
            mask_token_id=tokenizer.mask_token_id,
            eos_token_id=tokenizer.eos_token_id,
            stop_until_eos=False,
            cache_cls=cache_cls,
            ignore_unknown_args="ignore",
        )
    prediction = decode_final_frame(
        tokenizer,
        decode_record[-1][0],
        stop_words=list(STOP_WORDS),
        skip_special_tokens=True,
    )
    if not isinstance(prediction, str):
        raise RecordSchemaError("prediction", "str", type(prediction).__name__)
    return GenerationSampleResult(
        sample_id=sample_id,
        method=config.method,
        prediction=prediction,
        target=target,
        score=score_prediction(prediction=prediction, target=target),
        kept_prompt_tokens=kept_prompt_tokens,
        prompt_tokens=len(prompt_ids),
    )


def _load_label_index(
    config: TeacherOracleGenerationConfig,
) -> dict[str, TeacherLabelArtifact] | None:
    match config.method:
        case "full_origin":
            return None
        case "attention" | "gradient" | "loo":
            if config.labels_dir is None:
                raise RecordSchemaError("labels_dir", "required for teacher method", "missing")
            artifacts = [load_teacher_artifact(path) for path in sorted(config.labels_dir.glob("*.pt"))]
            if not artifacts:
                raise RecordSchemaError("labels_dir", "at least one .pt artifact", str(config.labels_dir))
            return {artifact.sample_id: artifact for artifact in artifacts}
        case unreachable:
            assert_never(unreachable)


def _summary(method: str, results: list[GenerationSampleResult]) -> GenerationEvalSummary:
    if not results:
        raise RecordSchemaError("samples", "non-empty", "empty")
    kept = [item.kept_prompt_tokens for item in results if item.kept_prompt_tokens is not None]
    return GenerationEvalSummary(
        method=method,
        samples=len(results),
        strict_exact_match=sum(item.score.strict_exact_match for item in results) / len(results),
        flexible_exact_match=sum(item.score.flexible_exact_match for item in results) / len(results),
        avg_kept_prompt_tokens=(sum(kept) / len(kept) if kept else None),
        avg_prompt_tokens=sum(item.prompt_tokens for item in results) / len(results),
    )


def _write_samples(path: Path, results: list[GenerationSampleResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.to_jsonable(), ensure_ascii=False, sort_keys=True) + "\n")


def _sample_id(sample: Mapping[str, JsonValue], source_index: int) -> str:
    raw = sample.get("unique_id", sample.get("id", f"sample-{source_index:06d}"))
    return str(raw).replace("/", "_")


def _string_field(sample: Mapping[str, JsonValue], key: str) -> str:
    value = sample.get(key, "")
    return value if isinstance(value, str) else str(value)
