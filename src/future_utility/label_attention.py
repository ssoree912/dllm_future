from __future__ import annotations

from pathlib import Path

from .oracle_records import OracleRecord, load_oracle_record
from .records import RecordSchemaError, TeacherLabelArtifact, save_teacher_artifact
from .teachers import TeacherName, build_attention_teacher


def build_attention_label(record: OracleRecord) -> TeacherLabelArtifact:
    scores = build_attention_teacher(
        record.attention,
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
        teacher_name=TeacherName.ATTENTION,
        teacher_raw=scores.raw,
        teacher_norm=scores.normalized,
        metadata={
            "source_oracle_schema_version": record.schema_version,
            "teacher": TeacherName.ATTENTION.value,
            "uses_attention_at_inference": False,
            "value_weighted": False,
        },
    )


def label_attention_records(records_dir: str | Path, output_dir: str | Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for record_path in sorted(Path(records_dir).glob("*.pt")):
        record = load_oracle_record(record_path)
        artifact = build_attention_label(record)
        path = out / record_path.name
        save_teacher_artifact(artifact, path)
        written.append(path)
    if not written:
        raise RecordSchemaError("oracle records", "at least one .pt shard", str(records_dir))
    return written
