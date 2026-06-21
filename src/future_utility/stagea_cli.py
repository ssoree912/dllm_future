from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .llada_env import LLaDADoctorConfig, inspect_llada_environment
from .records import RecordSchemaError
from .stagea_attention import attach_synthetic_attention, label_attention_records
from .stagea_cli_parser import build_stagea_parser
from .stagea_candidates import StageAFrameState, build_stagea_decision
from .stagea_eval import StageAEvalConfig, write_stagea_eval
from .stagea_loo import write_gradient_labels, write_loo_labels
from .stagea_records import StageACandidatePosition, StageADecisionProtocol, StageAHorizonEvent, StageATeacherLabelArtifact, save_stagea_label_artifact
from .stagea_student import evaluate_stagea_student, train_stagea_student
from .stagea_student import DEFAULT_HIDDEN_DIM, DEFAULT_PRIOR_DIM
from .stagea_student_features import write_synthetic_smoke_feature_artifacts
from .stagea_trace import ORACLE_MODE_DENSE_SEMI_AR, SyntheticTraceConfig, _raw_scale_summary, _read_samples, _trace_hash, _utility_raw, collect_synthetic_dense_trace, inspect_trace


def main() -> int:
    parser = build_stagea_parser()
    args = parser.parse_args()
    try:
        match args.command:
            case "doctor":
                print(json.dumps(inspect_llada_environment(LLaDADoctorConfig(model_cache=Path(args.model_cache))).to_jsonable(), sort_keys=True))
                return 0
            case "collect-trace":
                return _collect_trace(parser, args)
            case "inspect-trace":
                print(json.dumps(inspect_trace(tuple(Path(path) for path in args.paths)).to_jsonable(), sort_keys=True))
                return 0
            case "label":
                print(json.dumps(_label_records(args), sort_keys=True))
                return 0
            case "build-student-features":
                print(json.dumps(_build_student_features(args), sort_keys=True))
                return 0
            case "eval-signals":
                payload = write_stagea_eval(StageAEvalConfig(records=Path(args.records), labels_root=Path(args.labels_root), retention=float(args.retention)), Path(args.out))
                print(json.dumps(payload, sort_keys=True))
                return 0
            case "train-student":
                payload = train_stagea_student(Path(args.labels), Path(args.out), steps=int(args.steps), device=str(args.device), seed=int(args.seed))
                print(json.dumps(payload, sort_keys=True))
                return 0
            case "eval-student":
                payload = evaluate_stagea_student(Path(args.checkpoint), Path(args.labels), retention=float(args.retention))
                print(json.dumps(payload, sort_keys=True))
                return 0
            case unreachable:
                parser.error(f"unsupported command: {unreachable}")
    except RecordSchemaError as exc:
        parser.error(str(exc))
        return 2

def _collect_trace(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    match args.backend:
        case "synthetic":
            paths = collect_synthetic_dense_trace(SyntheticTraceConfig(dataset_path=Path(args.dataset), out_dir=Path(args.out), limit=int(args.limit), max_new_tokens=int(args.max_new_tokens), block_length=int(args.block_length), seed=int(args.seed), num_layers=int(args.num_layers)))
            attach_synthetic_attention(paths)
            print(json.dumps({"written": len(paths), "paths": [str(path) for path in paths]}, sort_keys=True))
            return 0
        case "llada":
            if str(args.attention_impl) == "eager":
                _print_llada_blocked({}, "llada attention capture unsupported", "llada attention capture tensors are required before writing attention-labelable traces")
                return 77
            report = inspect_llada_environment(LLaDADoctorConfig(model_cache=Path(args.model_path)))
            if report.status != "ready":
                payload = report.to_jsonable()
                payload.update({"error": "llada backend blocked"})
                print(json.dumps(payload, sort_keys=True))
                return 77
            try:
                paths = _collect_llada_dense_trace(args)
            except torch.cuda.OutOfMemoryError as exc:
                _print_llada_blocked(report.to_jsonable(), "cuda out of memory", str(exc))
                return 77
            except (OSError, RuntimeError, ValueError) as exc:
                _print_llada_blocked(report.to_jsonable(), type(exc).__name__, str(exc))
                return 77
            print(json.dumps({"written": len(paths), "paths": [str(path) for path in paths]}, sort_keys=True))
            return 0
        case unreachable:
            parser.error(f"unsupported backend: {unreachable}")
            return 2

def _label_records(args: argparse.Namespace) -> dict[str, bool | int | str | list[str]]:
    match args.teacher:
        case "current-attention" | "future-attention" | "future-attention-value-norm":
            return label_attention_records(Path(args.records), Path(args.out), teacher=args.teacher).to_jsonable()
        case "gradient":
            return write_gradient_labels(Path(args.records), Path(args.out))
        case "loo":
            return write_loo_labels(Path(args.records), Path(args.out))
        case unreachable:
            raise RecordSchemaError("teacher", "supported Stage-A teacher", str(unreachable))

def _build_student_features(args: argparse.Namespace) -> dict[str, int | str | list[str]]:
    match args.source:
        case "synthetic-smoke":
            return write_synthetic_smoke_feature_artifacts(Path(args.labels), Path(args.out), hidden_dim=DEFAULT_HIDDEN_DIM, prior_dim=DEFAULT_PRIOR_DIM)
        case unreachable:
            raise RecordSchemaError("source", "synthetic-smoke", str(unreachable))

def _collect_llada_dense_trace(args: argparse.Namespace) -> tuple[Path, ...]:
    config = SyntheticTraceConfig(dataset_path=Path(args.dataset), out_dir=Path(args.out), limit=int(args.limit), max_new_tokens=int(args.max_new_tokens), block_length=int(args.block_length), num_layers=int(args.num_layers))
    samples = _read_samples(config.dataset_path, config.limit)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = _load_llada_runtime(args)
    written: list[Path] = []
    for sample in samples:
        prompt_ids = tokenizer.encode(f"Question: {sample.prompt}\nAnswer:", add_special_tokens=True)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        with torch.no_grad():
            decode_record = _generate_vanilla(model=model, input_ids=input_ids, tokenizer=tokenizer, args=args)
        final_frame = decode_record[-1].as_batch()
        response_ids = tuple(int(token) for token in final_frame.generated_tokens[0].detach().cpu().tolist())
        trace_hash = _trace_hash(sample, tuple(prompt_ids), response_ids, config)
        events = _events_from_deltas(decode_record.deltas, prompt_len=len(prompt_ids))
        stagea_input_ids = torch.tensor((*prompt_ids, *response_ids), dtype=torch.long)
        for block_index, start in enumerate(range(0, config.max_new_tokens, config.block_length)):
            end = min(start + config.block_length, config.max_new_tokens)
            record = _llada_record_for_block(args, config, stagea_input_ids, trace_hash, events, block_index, start, end)
            path = out_dir / f"{sample.sample_id}-{trace_hash[:12]}-llada-block-{block_index:04d}.pt"
            save_stagea_label_artifact(record, path)
            written.append(path)
    return tuple(written)


def _load_llada_runtime(args: argparse.Namespace) -> tuple:
    from transformers import AutoTokenizer
    from src.models import LLaDAModelLM
    from future_utility.llada_remote_code import should_trust_remote_code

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


def _generate_vanilla(*, model, input_ids: torch.Tensor, tokenizer, args: argparse.Namespace):
    from src.generation import generate

    return generate(model, input_ids=input_ids, strategy="vanilla", max_new_tokens=int(args.max_new_tokens), block_length=int(args.block_length), num_transfer_tokens=1, temperature=0.0, mask_token_id=tokenizer.mask_token_id, eos_token_id=tokenizer.eos_token_id, stop_until_eos=False, ignore_unknown_args="ignore")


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


def _print_llada_blocked(report: dict, reason: str, detail: str) -> None:
    blockers = list(report.get("blockers", []))
    blockers.append(f"{reason}: {detail}")
    report.update({"status": "blocked", "error": "llada backend blocked", "blockers": blockers})
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
