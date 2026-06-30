from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from .oracle_capture import OracleCapture, OracleCaptureConfig
from .records import RecordSchemaError
from .stagea_candidates import StageAFrameState, build_stagea_decision
from .stagea_llada_capture import (
    StageALLaDAAttentionPayload,
    StageALLaDAAttentionPayloadRequest,
    build_stagea_llada_attention_payload,
)
from .stagea_records import (
    StageACandidatePosition,
    StageADecisionProtocol,
    StageAHorizonEvent,
    StageATeacherLabelArtifact,
)
from .stagea_trace import (
    ORACLE_MODE_DENSE_SEMI_AR,
    SyntheticTraceConfig,
    _raw_scale_summary,
    _read_samples,
    _trace_hash,
    _utility_raw,
)


def collect_llada_dense_trace(args: argparse.Namespace) -> tuple[Path, ...]:
    config = SyntheticTraceConfig(dataset_path=Path(args.dataset), out_dir=Path(args.out), limit=int(args.limit), max_new_tokens=int(args.max_new_tokens), block_length=int(args.block_length), num_layers=int(args.num_layers))
    samples = _read_samples(config.dataset_path, config.limit)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = _load_llada_runtime(args)
    pending: list[tuple[Path, StageATeacherLabelArtifact, StageALLaDAAttentionPayload]] = []
    for sample in samples:
        prompt_ids = tokenizer.encode(f"Question: {sample.prompt}\nAnswer:", add_special_tokens=True)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        layer_indices = tuple(range(config.num_layers))
        capture = OracleCapture(OracleCaptureConfig(capture_attention=str(args.attention_impl) == "eager", layer_indices=layer_indices))
        with torch.no_grad():
            decode_record = _generate_vanilla(model=model, input_ids=input_ids, tokenizer=tokenizer, args=args, oracle_capture=capture)
        final_frame = decode_record[-1].as_batch()
        response_ids = tuple(int(token) for token in final_frame.generated_tokens[0].detach().cpu().tolist())
        trace_hash = _trace_hash(sample, tuple(prompt_ids), response_ids, config)
        events = _events_from_deltas(decode_record.deltas, prompt_len=len(prompt_ids))
        stagea_input_ids = torch.tensor((*prompt_ids, *response_ids), dtype=torch.long)
        for block_index, start in enumerate(range(0, config.max_new_tokens, config.block_length)):
            end = min(start + config.block_length, config.max_new_tokens)
            record = _llada_record_for_block(args, config, stagea_input_ids, trace_hash, events, block_index, start, end)
            path = out_dir / f"{sample.sample_id}-{trace_hash[:12]}-llada-block-{block_index:04d}.pt"
            attention_payload = _llada_attention_payload_for_block(capture, record)
            _validate_llada_attention_payload(record, attention_payload)
            pending.append((path, record, attention_payload))
    for path, record, attention_payload in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = record.to_payload()
        payload.update(attention_payload)
        torch.save(payload, path)
    return tuple(path for path, _, _ in pending)


def _load_llada_runtime(args: argparse.Namespace) -> tuple:
    from transformers import AutoTokenizer
    from src.models import LLaDAModelLM
    from src.future_utility.llada_remote_code import should_trust_remote_code

    model_path = _resolve_model_path(Path(args.model_path))
    trust_remote_code = should_trust_remote_code(str(model_path))
    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if args.dtype not in dtypes:
        raise RecordSchemaError("dtype", "bfloat16|float16|float32", args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=trust_remote_code)
    tokenizer.add_special_tokens({"mask_token": "<|mdm_mask|>"})
    model = LLaDAModelLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=trust_remote_code, dtype=dtypes[args.dtype], attn_implementation=args.attention_impl, low_cpu_mem_usage=True).to(args.device)
    model.eval()
    return model, tokenizer


def _generate_vanilla(*, model, input_ids: torch.Tensor, tokenizer, args: argparse.Namespace, oracle_capture: OracleCapture):
    from src.generation import generate

    return generate(model, input_ids=input_ids, strategy="vanilla", max_new_tokens=int(args.max_new_tokens), block_length=int(args.block_length), num_transfer_tokens=1, temperature=0.0, mask_token_id=tokenizer.mask_token_id, eos_token_id=tokenizer.eos_token_id, stop_until_eos=False, oracle_capture=oracle_capture, ignore_unknown_args="ignore")


def _llada_attention_payload_for_block(
    capture: OracleCapture,
    record: StageATeacherLabelArtifact,
) -> StageALLaDAAttentionPayload:
    horizon_positions = torch.tensor(tuple(event.position for event in record.horizon_events), dtype=torch.long)
    decision_snapshot_index, horizon_snapshot_index = _snapshot_indexes_for_block(record)
    return build_stagea_llada_attention_payload(
        capture,
        StageALLaDAAttentionPayloadRequest(
            layer_indices=record.layer_indices,
            decision_query_positions=record.protected_active_positions,
            horizon_query_positions=horizon_positions,
            decision_snapshot_index=decision_snapshot_index,
            horizon_snapshot_index=horizon_snapshot_index,
        ),
    )


def _snapshot_indexes_for_block(record: StageATeacherLabelArtifact) -> tuple[int, int]:
    event_steps = tuple(event.event_step for event in record.horizon_events)
    if not event_steps:
        raise RecordSchemaError("horizon_events", "at least one event step", "empty")
    first_step = min(event_steps)
    last_step = max(event_steps)
    if first_step < 1:
        raise RecordSchemaError("horizon_events.event_step", "1-based positive step", str(first_step))
    return first_step - 1, last_step - 1


def _validate_llada_attention_payload(
    record: StageATeacherLabelArtifact,
    payload: StageALLaDAAttentionPayload,
) -> None:
    layer_count = len(record.layer_indices)
    seq_len = int(record.input_ids.numel())
    decision_queries = record.protected_active_positions.detach().cpu().to(dtype=torch.long)
    horizon_queries = torch.tensor(tuple(event.position for event in record.horizon_events), dtype=torch.long)
    for name, expected in (
        ("decision_attention_query_positions", decision_queries),
        ("horizon_attention_query_positions", horizon_queries),
    ):
        _expect_query_positions(name, payload[name], expected=expected)
    for name, expected in (
        ("decision_attention_weights", (layer_count, int(decision_queries.numel()), seq_len)),
        ("horizon_attention_weights", (layer_count, int(horizon_queries.numel()), seq_len)),
        ("value_norms", (layer_count, seq_len)),
    ):
        _expect_attention_tensor(name, payload[name], expected=expected)


def _expect_query_positions(name: str, actual: torch.Tensor, *, expected: torch.Tensor) -> None:
    if actual.dim() != 1:
        raise RecordSchemaError(name, "rank 1 query positions", tuple(actual.shape))
    if actual.dtype == torch.bool or torch.is_floating_point(actual) or torch.is_complex(actual):
        raise RecordSchemaError(name, "integer tensor", str(actual.dtype))
    resolved = actual.detach().cpu().to(dtype=torch.long)
    if not torch.equal(resolved, expected):
        raise RecordSchemaError(name, f"positions {tuple(int(value) for value in expected.tolist())}", str(tuple(int(value) for value in resolved.tolist())))


def _expect_attention_tensor(name: str, tensor: torch.Tensor, *, expected: tuple[int, ...]) -> None:
    if tuple(tensor.shape) != expected:
        raise RecordSchemaError(name, f"shape {expected}", tuple(tensor.shape))
    if not torch.is_floating_point(tensor):
        raise RecordSchemaError(name, "floating tensor", str(tensor.dtype))
    if not bool(torch.isfinite(tensor).all()):
        raise RecordSchemaError(name, "finite values", "nan_or_inf")


def _llada_record_for_block(
    args: argparse.Namespace,
    config: SyntheticTraceConfig,
    input_ids: torch.Tensor,
    trace_hash: str,
    events: tuple[StageAHorizonEvent, ...],
    block_index: int,
    start: int,
    end: int,
) -> StageATeacherLabelArtifact:
    prompt_len = int(input_ids.numel() - config.max_new_tokens)
    state = StageAFrameState(prompt_length=prompt_len, response_length=config.max_new_tokens, active_block_start=start, active_block_end=end, decoded_positions=tuple(range(0, start)), mask_positions=tuple(range(end, config.max_new_tokens)), block_index=block_index, total_blocks=max((config.max_new_tokens + config.block_length - 1) // config.block_length, 1), decision_step=1)
    decision = build_stagea_decision(state)
    horizon_events = tuple(event for event in events if prompt_len + start <= event.position < prompt_len + end)
    if not horizon_events:
        raise RecordSchemaError("horizon_events", "confirmed FrameDelta events in block", f"block {block_index}")
    utility_raw = _utility_raw(config.num_layers, decision.candidate_positions)
    return StageATeacherLabelArtifact(
        sample_id=f"llada-{trace_hash[:12]}-{block_index}",
        dataset_name=config.dataset_path.stem,
        split="test",
        model_name=args.model_name,
        decoding_config_hash=hashlib.sha256(f"{args.model_path}:{args.max_new_tokens}:{args.block_length}".encode()).hexdigest(),
        input_ids=input_ids,
        prompt_len=prompt_len,
        block_index=block_index,
        decision_step=1,
        candidate_scope=decision.candidate_scope.value,
        candidate_positions=tuple(StageACandidatePosition(position=item.position, region=item.region.value) for item in decision.candidates),
        protected_prompt_positions=torch.arange(0, prompt_len, dtype=torch.long),
        protected_active_positions=torch.tensor(tuple(range(prompt_len + start, prompt_len + end)), dtype=torch.long),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=horizon_events,
        layer_indices=tuple(range(config.num_layers)),
        teacher_name="dense_trace",
        utility_raw=utility_raw,
        utility_normalized=torch.softmax(utility_raw, dim=1),
        observed_mask=torch.ones_like(utility_raw, dtype=torch.bool),
        valid_layer_flags=torch.ones(config.num_layers, dtype=torch.bool),
        raw_scale_summary=_raw_scale_summary(utility_raw),
        cost_metadata={
            "oracle_mode": ORACLE_MODE_DENSE_SEMI_AR,
            "backend": "llada",
            "trace_hash": trace_hash,
            "uses_gold_teacher_input": False,
            "uses_physical_kv_deletion": False,
        },
        coverage_metadata={"observed_fraction": 1.0},
    )


def _events_from_deltas(deltas, *, prompt_len: int) -> tuple[StageAHorizonEvent, ...]:
    events: list[StageAHorizonEvent] = []
    for step, delta in enumerate(deltas, start=1):
        batched = delta.as_batch()
        transfer_positions = batched.transfer_index[0].detach().cpu().tolist()
        transferred_tokens = batched.transferred_tokens[0].detach().cpu().tolist()
        for response_position, token_id in zip(transfer_positions, transferred_tokens):
            events.append(StageAHorizonEvent(position=prompt_len + int(response_position), token_id=int(token_id), event_step=step))
    return tuple(events)


def _resolve_model_path(model_path: Path) -> Path:
    ref_path = model_path / "refs" / "main"
    if ref_path.exists():
        return model_path / "snapshots" / ref_path.read_text(encoding="utf-8").strip()
    return model_path
