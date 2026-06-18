from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from .llada_gradient import (
    REAL_GRADIENT_CAPTURE,
    REAL_GRADIENT_OBJECTIVE,
    GradientModelFactory,
    GradientReplayModel,
    LLaDAGradientReplay,
    gradient_model_path,
    load_gradient_replay_model,
)
from .oracle_records import OracleRecord, load_oracle_record
from .records import RecordSchemaError, TeacherLabelArtifact, save_teacher_artifact
from .teachers import TeacherName, build_gradient_teacher


def build_gradient_label(
    record: OracleRecord,
    *,
    model: GradientReplayModel | None = None,
) -> TeacherLabelArtifact:
    key_grads, value_grads = gradient_signal_tensors(record, model=model)
    scores = build_gradient_teacher(
        key_grads,
        value_grads,
        record.candidate_indices,
        token_weights=record.token_weights,
    )
    return TeacherLabelArtifact(
        sample_id=record.sample_id,
        dataset_name=record.dataset_name,
        split=record.split,
        model_name=record.model_name,
        decoding_config_hash=record.decoding_config_hash,
        input_ids=record.input_ids,
        prompt_len=record.prompt_len,
        confirmed_token_ids=record.confirmed_token_ids,
        decision_step=record.decision_step,
        block_index=record.block_index,
        active_seq_idx=record.active_seq_idx,
        active_seq_mask=record.active_seq_mask,
        active_q_mask=record.active_q_mask,
        candidate_indices=record.candidate_indices,
        decode_indices=record.decode_indices,
        layer_indices=record.layer_indices,
        hidden_states=record.hidden_states,
        logits_full=record.logits_full,
        token_weights=record.token_weights,
        teacher_name=TeacherName.GRADIENT,
        teacher_raw=scores.raw,
        teacher_norm=scores.normalized,
        metadata={
            "source_oracle_schema_version": record.schema_version,
            "teacher": TeacherName.GRADIENT.value,
            "uses_attention_at_inference": False,
            "gradient_objective": REAL_GRADIENT_OBJECTIVE,
            "gradient_capture": REAL_GRADIENT_CAPTURE,
            "gradient_model_path": gradient_model_path(record),
        },
    )


def gradient_signal_tensors(
    record: OracleRecord,
    *,
    model: GradientReplayModel | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    replay_model = model if model is not None else load_gradient_replay_model(gradient_model_path(record))
    return LLaDAGradientReplay(replay_model).signal_tensors(record)


def label_gradient_records(
    records_dir: str | Path,
    output_dir: str | Path,
    *,
    model_factory: GradientModelFactory = load_gradient_replay_model,
) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    replays: dict[str, LLaDAGradientReplay] = {}
    for record_path in sorted(Path(records_dir).glob("*.pt")):
        record = load_oracle_record(record_path)
        model_path = gradient_model_path(record)
        replay = _replay_for_model_path(model_path, replays=replays, model_factory=model_factory)
        key_grads, value_grads = replay.signal_tensors(record)
        scores = build_gradient_teacher(
            key_grads,
            value_grads,
            record.candidate_indices,
            token_weights=record.token_weights,
        )
        artifact = _artifact_from_scores(record, scores.raw, scores.normalized)
        path = out / record_path.name
        save_teacher_artifact(artifact, path)
        written.append(path)
    if not written:
        raise RecordSchemaError("oracle records", "at least one .pt shard", str(records_dir))
    return written


def _replay_for_model_path(
    model_path: str,
    *,
    replays: dict[str, LLaDAGradientReplay],
    model_factory: GradientModelFactory,
) -> LLaDAGradientReplay:
    replay = replays.get(model_path)
    if replay is None:
        replay = LLaDAGradientReplay(model_factory(model_path))
        replays[model_path] = replay
    return replay


def _artifact_from_scores(
    record: OracleRecord,
    raw_scores: torch.Tensor,
    normalized_scores: torch.Tensor,
) -> TeacherLabelArtifact:
    return TeacherLabelArtifact(
        sample_id=record.sample_id,
        dataset_name=record.dataset_name,
        split=record.split,
        model_name=record.model_name,
        decoding_config_hash=record.decoding_config_hash,
        input_ids=record.input_ids,
        prompt_len=record.prompt_len,
        confirmed_token_ids=record.confirmed_token_ids,
        decision_step=record.decision_step,
        block_index=record.block_index,
        active_seq_idx=record.active_seq_idx,
        active_seq_mask=record.active_seq_mask,
        active_q_mask=record.active_q_mask,
        candidate_indices=record.candidate_indices,
        decode_indices=record.decode_indices,
        layer_indices=record.layer_indices,
        hidden_states=record.hidden_states,
        logits_full=record.logits_full,
        token_weights=record.token_weights,
        teacher_name=TeacherName.GRADIENT,
        teacher_raw=raw_scores,
        teacher_norm=normalized_scores,
        metadata={
            "source_oracle_schema_version": record.schema_version,
            "teacher": TeacherName.GRADIENT.value,
            "uses_attention_at_inference": False,
            "gradient_objective": REAL_GRADIENT_OBJECTIVE,
            "gradient_capture": REAL_GRADIENT_CAPTURE,
            "gradient_model_path": gradient_model_path(record),
        },
    )
