from __future__ import annotations

from pathlib import Path

import torch

from .loo_ablation import (
    ForwardModel,
    LooModelBundle,
    candidate_group_count,
    default_loo_model_bundle,
    grouped_loo_divergence,
    grouped_loo_divergence_with_bundle,
)
from .oracle_records import OracleRecord, load_oracle_record
from .records import RecordSchemaError, TeacherLabelArtifact, save_teacher_artifact
from .teachers import TeacherName, build_loo_teacher


def build_loo_label(
    record: OracleRecord,
    *,
    group_size: int = 1,
    model: ForwardModel | None = None,
    mask_token_id: int | None = None,
) -> TeacherLabelArtifact:
    divergence = loo_divergence(
        record,
        group_size=group_size,
        model=model,
        mask_token_id=mask_token_id,
    )
    return _build_loo_label_from_divergence(record, divergence=divergence, group_size=group_size)


def loo_divergence(
    record: OracleRecord,
    *,
    group_size: int = 1,
    model: ForwardModel | None = None,
    mask_token_id: int | None = None,
) -> torch.Tensor:
    return grouped_loo_divergence(
        record,
        group_size=group_size,
        model=model,
        mask_token_id=mask_token_id,
    )


def label_loo_records(
    records_dir: str | Path,
    output_dir: str | Path,
    *,
    group_size: int = 1,
    model: ForwardModel | None = None,
    mask_token_id: int | None = None,
) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    bundle: LooModelBundle | None = None
    for record_path in sorted(Path(records_dir).glob("*.pt")):
        record = load_oracle_record(record_path)
        if model is None:
            if bundle is None:
                bundle = default_loo_model_bundle(record, mask_token_id=mask_token_id)
            divergence = grouped_loo_divergence_with_bundle(record, group_size=group_size, bundle=bundle)
            artifact = _build_loo_label_from_divergence(record, divergence=divergence, group_size=group_size)
        else:
            artifact = build_loo_label(
                record,
                group_size=group_size,
                model=model,
                mask_token_id=mask_token_id,
            )
        path = out / record_path.name
        save_teacher_artifact(artifact, path)
        written.append(path)
    if not written:
        raise RecordSchemaError("oracle records", "at least one .pt shard", str(records_dir))
    return written


def _build_loo_label_from_divergence(
    record: OracleRecord,
    *,
    divergence: torch.Tensor,
    group_size: int,
) -> TeacherLabelArtifact:
    scores = build_loo_teacher(
        divergence,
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
        teacher_name=TeacherName.LOO,
        teacher_raw=scores.raw,
        teacher_norm=scores.normalized,
        metadata={
            "source_oracle_schema_version": record.schema_version,
            "teacher": TeacherName.LOO.value,
            "uses_attention_at_inference": False,
            "loo_mode": "real_teacher_forced_grouped_ablation",
            "loo_group_size": group_size,
            "loo_grouping_policy": "singleton" if group_size == 1 else "contiguous",
            "loo_group_count": candidate_group_count(record, group_size=group_size),
            "kl_direction": "full||ablated",
        },
    )
