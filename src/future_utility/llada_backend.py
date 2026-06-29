from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeAlias

import torch
from transformers import AutoTokenizer

from .dataset_sampling import derive_sampling_metadata, select_jsonl_samples
from .llada_env import inspect_llada_environment
from .llada_remote_code import should_trust_remote_code
from .oracle_capture import OracleCapture, OracleCaptureConfig, oracle_capture_context
from .oracle_records import OracleRecord, save_oracle_record
from .records import JsonValue, RecordSchemaError

if TYPE_CHECKING:
    from .oracle_decode import OracleDecodeConfig

TorchDevice: TypeAlias = str | torch.device


class LLaDATokenizer(Protocol):
    eos_token_id: int | None

    def add_special_tokens(self, special_tokens_dict: Mapping[str, str]) -> int: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


class LLaDAForwardOutput(Protocol):
    attentions: Sequence[torch.Tensor]
    hidden_states: Sequence[torch.Tensor]
    logits: torch.Tensor


class LLaDAModel(Protocol):
    device: TorchDevice
    dtype: torch.dtype

    def to(self, device: str) -> "LLaDAModel": ...

    def eval(self) -> None: ...

    def __call__(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        output_hidden_states: bool,
        output_attentions: bool,
        use_cache: bool,
    ) -> LLaDAForwardOutput: ...


def collect_llada_oracle_records(
    *,
    dataset_path: str | Path,
    output_dir: str | Path,
    config: "OracleDecodeConfig",
    limit: int,
    model_path: str,
) -> list[Path]:
    report = inspect_llada_environment()
    if report.status != "ready":
        blockers = ", ".join(report.blockers)
        raise RecordSchemaError("llada backend blocked", "ready CUDA environment", blockers)
    samples = select_jsonl_samples(
        dataset_path,
        limit=limit,
        strategy=config.sampling_strategy,
        seed=config.sampling_seed,
    )
    model, tokenizer = _load_model_and_tokenizer(model_path=model_path, config=config)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for write_idx, sample in enumerate(samples):
        record = _build_real_forward_record(
            sample=sample.row,
            source_index=sample.source_index,
            model=model,
            tokenizer=tokenizer,
            config=config,
        )
        path = out / f"{write_idx:06d}-{record.sample_id}.pt"
        save_oracle_record(record, path)
        written.append(path)
    return written


def _load_model_and_tokenizer(*, model_path: str, config: "OracleDecodeConfig") -> tuple[LLaDAModel, LLaDATokenizer]:
    from src.models import LLaDAModelLM

    trust_remote_code = should_trust_remote_code(model_path)
    tokenizer: LLaDATokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    tokenizer.add_special_tokens({"mask_token": "<|mdm_mask|>"})
    model: LLaDAModel = LLaDAModelLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        torch_dtype=_torch_dtype(config.dtype),
        attn_implementation=config.attention_impl,
    ).to(config.device)
    model.eval()
    return model, tokenizer


def _build_real_forward_record(
    *,
    sample: Mapping[str, JsonValue],
    source_index: int,
    model: LLaDAModel,
    tokenizer: LLaDATokenizer,
    config: "OracleDecodeConfig",
) -> OracleRecord:
    prompt_ids, answer_ids = _tokenize_sample(sample, tokenizer=tokenizer, max_decode_tokens=config.max_decode_tokens)
    input_ids = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=model.device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=model.device)
    capture = OracleCapture(OracleCaptureConfig(capture_attention=True, layer_indices=config.layer_indices))
    with torch.no_grad(), oracle_capture_context(capture):
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            output_attentions=True,
            use_cache=False,
        )
    return _record_from_outputs(
        sample=sample,
        source_index=source_index,
        input_ids=input_ids[0].detach().cpu(),
        prompt_len=len(prompt_ids),
        answer_ids=answer_ids,
        outputs=outputs,
        capture=capture,
        config=config,
    )


def _record_from_outputs(
    *,
    sample: Mapping[str, JsonValue],
    source_index: int,
    input_ids: torch.Tensor,
    prompt_len: int,
    answer_ids: list[int],
    outputs: LLaDAForwardOutput,
    capture: OracleCapture,
    config: "OracleDecodeConfig",
) -> OracleRecord:
    decode_count = len(answer_ids)
    seq_len = int(input_ids.numel())
    candidate_indices = torch.arange(prompt_len, dtype=torch.long)
    decode_indices = torch.arange(prompt_len, prompt_len + decode_count, dtype=torch.long)
    layer_indices = tuple(idx for idx in config.layer_indices if idx < len(outputs.attentions))
    hidden_states = torch.stack(
        [outputs.hidden_states[idx][0, candidate_indices].detach().cpu() for idx in layer_indices],
        dim=0,
    )
    attention = torch.stack(
        [outputs.attentions[idx][0, :, decode_indices, :].detach().cpu().permute(1, 0, 2) for idx in layer_indices],
        dim=0,
    )
    key_states = None
    value_states = None
    if config.storage == "full":
        key_states = torch.stack([capture.latest_post_cache_kv(layer_idx=idx).key_states[0] for idx in layer_indices], dim=0)
        value_states = torch.stack([capture.latest_post_cache_kv(layer_idx=idx).value_states[0] for idx in layer_indices], dim=0)
    metadata = _metadata(sample=sample, source_index=source_index, config=config)
    return OracleRecord(
        sample_id=_sample_id(sample, source_index),
        dataset_name=config.dataset_name,
        split=_string_field(sample, "split", fallback="unknown"),
        model_name=config.model_name,
        decoding_config_hash=config.config_hash,
        input_ids=input_ids,
        prompt_len=prompt_len,
        confirmed_token_ids=torch.tensor(answer_ids, dtype=torch.long),
        decision_step=0,
        block_index=0,
        active_seq_idx=torch.tensor([0], dtype=torch.long),
        active_seq_mask=torch.tensor([True], dtype=torch.bool),
        active_q_mask=torch.ones((1, seq_len), dtype=torch.bool),
        candidate_indices=candidate_indices,
        decode_indices=decode_indices,
        layer_indices=layer_indices,
        hidden_states=hidden_states,
        logits_full=outputs.logits[0, decode_indices].detach().cpu(),
        attention=attention,
        key_states=key_states,
        value_states=value_states,
        token_weights=torch.ones(decode_count, dtype=torch.float32),
        metadata=metadata,
    )


def _metadata(*, sample: Mapping[str, JsonValue], source_index: int, config: "OracleDecodeConfig") -> dict[str, JsonValue]:
    sampling_metadata = derive_sampling_metadata(sample)
    return {
        "full_kv_oracle": True,
        "oracle_backend": "llada",
        "oracle_mode": "teacher_forced_forward",
        "storage": config.storage,
        "model_path": config.model_path,
        "dataset_source_index": source_index,
        "sampling_strategy": config.sampling_strategy,
        "sampling_seed": config.sampling_seed,
        "candidate_index_semantics": "absolute_input_positions",
        "decode_index_semantics": "absolute_input_positions",
        "attention_impl": config.attention_impl,
        "generation_config_json": config.generation_config_json,
        **sampling_metadata.to_flat_metadata(),
    }


def _tokenize_sample(
    sample: Mapping[str, JsonValue],
    *,
    tokenizer: LLaDATokenizer,
    max_decode_tokens: int,
) -> tuple[list[int], list[int]]:
    question = _problem_text(sample)
    answer = _string_field(sample, "answer", fallback=_string_field(sample, "final_answer", fallback=""))
    prompt_ids = tokenizer.encode(f"Question: {question}\nAnswer:", add_special_tokens=True)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)[:max_decode_tokens]
    if not answer_ids:
        answer_ids = [tokenizer.eos_token_id or 0]
    return prompt_ids, answer_ids


def _problem_text(sample: Mapping[str, JsonValue]) -> str:
    question = _string_field(sample, "question", fallback="")
    if question:
        return question
    problem = _string_field(sample, "problem", fallback="")
    if problem:
        return problem
    return _string_field(sample, "prompt", fallback="")


def _sample_id(sample: Mapping[str, JsonValue], index: int) -> str:
    raw = sample.get("unique_id", sample.get("id", f"sample-{index:06d}"))
    return str(raw).replace("/", "_")


def _string_field(sample: Mapping[str, JsonValue], key: str, *, fallback: str) -> str:
    value = sample.get(key, fallback)
    return value if isinstance(value, str) else str(value)


def _torch_dtype(dtype_name: str) -> torch.dtype:
    match dtype_name:
        case "bfloat16":
            return torch.bfloat16
        case "float16":
            return torch.float16
        case "float32":
            return torch.float32
        case unreachable:
            raise RecordSchemaError("dtype", "bfloat16|float16|float32", unreachable)
