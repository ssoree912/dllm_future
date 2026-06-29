from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeAlias

import torch

from .oracle_capture import OracleCapture, OracleCaptureConfig
from .records import JsonValue, RecordSchemaError
from .stagea_llada_trace import _generate_vanilla, _load_llada_runtime
from .stagea_trace import (
    BlockSpan,
    DatasetSample,
    SyntheticTraceConfig,
    _config_hash,
    _prompt_token_ids,
    _read_samples,
    _synthetic_response_ids,
    _trace_hash,
)
from .stageb_finite_replay import finite_replay_payload_from_trace_state
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_policy_state import (
    StageBPolicyContext,
    StageBPolicyStateRequest,
    StageBRefreshPolicy,
    mixed_cache_state,
    parse_refresh_policies,
    proxy_metadata,
    trace_placeholder_values,
)
from .stageb_refresh_positions import (
    StageBDensePseudoTarget,
    StageBRefreshCandidatePosition,
)
from .stageb_refresh_proxy import online_proxy_feature_metadata
from .stageb_refresh_records import (
    load_stageb_refresh_artifact,
    save_stageb_refresh_artifact,
)

JsonSummaryValue: TypeAlias = JsonValue | list[str] | dict[str, int]


@dataclass(frozen=True, slots=True)
class StageBTraceConfig:
    dataset_path: Path
    out_dir: Path
    limit: int
    max_new_tokens: int
    block_length: int
    policies: tuple[str, ...]
    seed: int = 0
    num_layers: int = 2
    teacher_target_source: str = "dense_pseudo_targets"
    backend: str = "synthetic"
    model_name: str = "synthetic-stageb-refresh"


@dataclass(frozen=True, slots=True)
class StageBTraceDraft:
    sample: DatasetSample
    config: StageBTraceConfig
    input_ids: torch.Tensor
    prompt_len: int
    trace_hash: str
    config_hash: str


@dataclass(frozen=True, slots=True)
class StageBTraceInspection:
    records: tuple[StageBRefreshDecisionArtifact, ...]
    paths: tuple[str, ...]

    def to_jsonable(self) -> dict[str, JsonSummaryValue]:
        policies = tuple(record.mixed_cache_state.mixed_cache_policy for record in self.records)
        policy_counts = Counter(policies)
        candidate_counts = tuple(len(record.candidate_positions) for record in self.records)
        active_counts = tuple(len(record.active_query_positions) for record in self.records)
        return {
            "stage": "B",
            "decision_count": len(self.records),
            "paths": list(self.paths),
            "policies": sorted(policy_counts),
            "policy_counts": dict(sorted(policy_counts.items())),
            "candidate_count_total": sum(candidate_counts),
            "candidate_count_min": min(candidate_counts),
            "active_query_count_min": min(active_counts),
            "uses_gold_teacher_input": any(
                bool(record.cost_metadata.get("uses_gold_teacher_input", False))
                for record in self.records
            ),
        }


def collect_stageb_refresh_trace(config: StageBTraceConfig) -> tuple[Path, ...]:
    _validate_config(config)
    policies = parse_refresh_policies(config.policies)
    _prepare_out_dir(config.out_dir)
    stagea_config = _stagea_config(config)
    paths: list[Path] = []
    for sample in _read_samples(config.dataset_path, config.limit):
        prompt_ids = _prompt_token_ids(sample.prompt)
        response_ids = _synthetic_response_ids(sample, stagea_config)
        input_ids = torch.tensor((*prompt_ids, *response_ids), dtype=torch.long)
        trace_hash = _trace_hash(sample, prompt_ids, response_ids, stagea_config)
        draft = StageBTraceDraft(
            sample=sample,
            config=config,
            input_ids=input_ids,
            prompt_len=len(prompt_ids),
            trace_hash=trace_hash,
            config_hash=_config_hash(stagea_config),
        )
        paths.extend(_write_sample_trace(draft, policies))
    return tuple(paths)


def collect_stageb_llada_refresh_trace(args: argparse.Namespace) -> tuple[Path, ...]:
    config = StageBTraceConfig(
        dataset_path=Path(args.dataset),
        out_dir=Path(args.out),
        limit=int(args.limit),
        max_new_tokens=int(args.max_new_tokens),
        block_length=int(args.block_length),
        policies=tuple(str(policy) for policy in args.policies),
        seed=int(args.seed),
        num_layers=int(args.num_layers),
        backend="llada",
        model_name=str(args.model_name),
    )
    _validate_config(config)
    policies = parse_refresh_policies(config.policies)
    _prepare_out_dir(config.out_dir)
    stagea_config = _stagea_config(config)
    model, tokenizer = _load_llada_runtime(args)
    paths: list[Path] = []
    for sample in _read_samples(config.dataset_path, config.limit):
        prompt_ids = tokenizer.encode(f"Question: {sample.prompt}\nAnswer:", add_special_tokens=True)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        layer_indices = tuple(range(config.num_layers))
        capture = OracleCapture(OracleCaptureConfig(capture_attention=False, layer_indices=layer_indices))
        with torch.no_grad():
            decode_record = _generate_vanilla(model=model, input_ids=input_ids, tokenizer=tokenizer, args=args, oracle_capture=capture)
        final_frame = decode_record[-1].as_batch()
        response_ids = tuple(int(token) for token in final_frame.generated_tokens[0].detach().cpu().tolist())
        if len(response_ids) < config.max_new_tokens:
            raise RecordSchemaError("generated_tokens", f"at least {config.max_new_tokens}", str(len(response_ids)))
        response_ids = response_ids[: config.max_new_tokens]
        input_ids_cpu = torch.tensor((*prompt_ids, *response_ids), dtype=torch.long)
        trace_hash = _trace_hash(sample, tuple(prompt_ids), response_ids, stagea_config)
        draft = StageBTraceDraft(
            sample=sample,
            config=config,
            input_ids=input_ids_cpu,
            prompt_len=len(prompt_ids),
            trace_hash=trace_hash,
            config_hash=hashlib.sha256(f"{args.model_path}:{args.max_new_tokens}:{args.block_length}".encode()).hexdigest(),
        )
        paths.extend(_write_sample_trace(draft, policies))
    return tuple(paths)


def inspect_stageb_refresh_trace(paths: Sequence[str | Path]) -> StageBTraceInspection:
    if not paths:
        raise RecordSchemaError("trace paths", "non-empty Stage-B artifacts", "empty")
    records = tuple(load_stageb_refresh_artifact(path) for path in paths)
    return StageBTraceInspection(
        records=records,
        paths=tuple(str(Path(path)) for path in paths),
    )


def _write_sample_trace(
    draft: StageBTraceDraft,
    policies: tuple[StageBRefreshPolicy, ...],
) -> tuple[Path, ...]:
    paths: list[Path] = []
    for block_index, start in enumerate(range(0, draft.config.max_new_tokens, draft.config.block_length)):
        end = min(start + draft.config.block_length, draft.config.max_new_tokens)
        span = BlockSpan(block_index=block_index, start=start, end=end)
        for policy in policies:
            artifact = _artifact_for_span(draft, span, policy)
            path = draft.config.out_dir / (
                f"{draft.sample.sample_id}-{draft.trace_hash[:12]}-"
                f"{policy.value}-block-{span.block_index:04d}.pt"
            )
            save_stageb_refresh_artifact(artifact, path)
            paths.append(path)
    return tuple(paths)


def _artifact_for_span(
    draft: StageBTraceDraft,
    span: BlockSpan,
    policy: StageBRefreshPolicy,
) -> StageBRefreshDecisionArtifact:
    active = tuple(range(draft.prompt_len + span.start, draft.prompt_len + span.end))
    candidates = _candidate_positions(draft, span)
    dense_targets = tuple(
        StageBDensePseudoTarget(
            position=position,
            token_id=int(draft.input_ids[position]),
            event_step=index + 1,
        )
        for index, position in enumerate(active)
    )
    context = _policy_context(draft)
    utility_raw = trace_placeholder_values(draft.config.num_layers, candidates)
    cache_state = mixed_cache_state(
        StageBPolicyStateRequest(
            policy=policy,
            candidates=candidates,
            context=context,
            span=span,
        )
    )
    artifact = StageBRefreshDecisionArtifact(
        sample_id=draft.sample.sample_id,
        dataset_name=draft.config.dataset_path.stem,
        split="test",
        model_name=draft.config.model_name,
        decoding_config_hash=draft.config_hash,
        input_ids=draft.input_ids,
        prompt_len=draft.prompt_len,
        block_index=span.block_index,
        decision_step=span.start + 1,
        candidate_scope="response_nonactive",
        candidate_positions=candidates,
        active_query_positions=active,
        base_refresh_set=active,
        dense_pseudo_targets=dense_targets,
        mixed_cache_state=cache_state,
        layer_indices=tuple(range(draft.config.num_layers)),
        refresh_value_source="unlabeled_trace",
        utility_raw=utility_raw,
        utility_normalized=torch.zeros_like(utility_raw),
        observed_mask=torch.ones_like(utility_raw, dtype=torch.bool),
        raw_metadata={
            "teacher_target_source": draft.config.teacher_target_source,
            "trace_backend": draft.config.backend,
            "dense_trace_hash": draft.trace_hash,
            "block_response_start": span.start,
            "block_response_end": span.end,
        },
        cost_metadata={
            "backend": draft.config.backend,
            "mixed_cache_policy": policy.value,
            "trace_hash": draft.trace_hash,
            "uses_gold_teacher_input": False,
            "uses_final_answer_text": False,
            "uses_physical_kv_deletion": False,
        },
        proxy_metadata=proxy_metadata(context, candidates, span),
        scheduler_metadata={"policy_mode": policy.value, "base_refresh_set": "active_queries"},
        coverage_metadata={"observed_fraction": 1.0},
        finite_replay_payload=finite_replay_payload_from_trace_state(
            draft.input_ids,
            draft.config.num_layers,
            candidates,
            cache_state.cache_age,
            cache_state.last_refresh_step,
        ),
    )
    # Bake the online_* drift/sensitivity means into the base trace metadata so finite/gradient/
    # proxy labels all inherit them and the student reads the real signal (not the fallback).
    return replace(
        artifact,
        proxy_metadata={**artifact.proxy_metadata, **online_proxy_feature_metadata(artifact)},
    )


def _candidate_positions(
    draft: StageBTraceDraft,
    span: BlockSpan,
) -> tuple[StageBRefreshCandidatePosition, ...]:
    decoded = tuple(
        StageBRefreshCandidatePosition(position=draft.prompt_len + response_position, region="decoded_prefix")
        for response_position in range(0, span.start)
    )
    masked = tuple(
        StageBRefreshCandidatePosition(position=draft.prompt_len + response_position, region="masked_suffix")
        for response_position in range(span.end, draft.config.max_new_tokens)
    )
    candidates = (*decoded, *masked)
    if not candidates:
        raise RecordSchemaError("candidate_positions", "non-empty response non-active pool", "empty")
    return candidates


def _validate_config(config: StageBTraceConfig) -> None:
    if not config.dataset_path.exists():
        raise RecordSchemaError("dataset", "existing JSONL path", str(config.dataset_path))
    for name, value in (
        ("limit", config.limit),
        ("max_new_tokens", config.max_new_tokens),
        ("block_length", config.block_length),
        ("num_layers", config.num_layers),
    ):
        if value <= 0:
            raise RecordSchemaError(name, "positive integer", str(value))
    if config.max_new_tokens <= config.block_length:
        raise RecordSchemaError("max_new_tokens", "> block_length", str(config.max_new_tokens))
    if config.teacher_target_source != "dense_pseudo_targets":
        raise RecordSchemaError("teacher_target_source", "dense_pseudo_targets", config.teacher_target_source)
    if config.backend not in {"synthetic", "llada"}:
        raise RecordSchemaError("backend", "synthetic|llada", config.backend)
    if not config.model_name:
        raise RecordSchemaError("model_name", "non-empty string", config.model_name)


def _prepare_out_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in out_dir.glob("*.pt"):
        path.unlink()


def _policy_context(draft: StageBTraceDraft) -> StageBPolicyContext:
    return StageBPolicyContext(
        prompt_len=draft.prompt_len,
        block_length=draft.config.block_length,
        seed=draft.config.seed,
        num_layers=draft.config.num_layers,
        trace_hash=draft.trace_hash,
        input_ids=draft.input_ids,
    )


def _stagea_config(config: StageBTraceConfig) -> SyntheticTraceConfig:
    return SyntheticTraceConfig(dataset_path=config.dataset_path, out_dir=config.out_dir, limit=config.limit, max_new_tokens=config.max_new_tokens, block_length=config.block_length, seed=config.seed, num_layers=config.num_layers)
