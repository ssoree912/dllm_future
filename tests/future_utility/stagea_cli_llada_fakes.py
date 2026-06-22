from __future__ import annotations

import subprocess
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

ATTENTION_PAYLOAD_KEYS = (
    "decision_attention_query_positions",
    "decision_attention_weights",
    "horizon_attention_query_positions",
    "horizon_attention_weights",
    "value_norms",
)


def run_fake_llada_collect(root: Path, dataset_path: Path, out_dir: Path, generate_fn) -> subprocess.CompletedProcess[str]:
    return _run_stagea_in_process(
        "collect-trace",
        "--backend",
        "llada",
        "--model-path",
        str(root / "ready-model"),
        "--attention-impl",
        "eager",
        "--dataset",
        str(dataset_path),
        "--limit",
        "1",
        "--max-new-tokens",
        "16",
        "--block-length",
        "8",
        "--num-layers",
        "2",
        "--out",
        str(out_dir),
        generate_fn=generate_fn,
    )


def _run_stagea_in_process(*args: str, generate_fn) -> subprocess.CompletedProcess[str]:
    from future_utility import stagea_cli
    from future_utility import stagea_llada_trace

    stdout = StringIO()
    with (
        patch.object(sys, "argv", ["future_utility.stagea_cli", *args]),
        patch.object(stagea_cli, "inspect_llada_environment", return_value=_ready_llada_report()),
        patch.object(stagea_llada_trace, "_load_llada_runtime", return_value=(_FakeLLaDAModel(), _FakeTokenizer())),
        patch.object(stagea_llada_trace, "_generate_vanilla", side_effect=generate_fn),
        redirect_stdout(stdout),
    ):
        returncode = stagea_cli.main()
    return subprocess.CompletedProcess([sys.executable, "-m", "future_utility.stagea_cli", *args], returncode, stdout.getvalue(), "")


def _ready_llada_report():
    from future_utility.llada_env import LLaDADoctorReport

    return LLaDADoctorReport(
        status="ready",
        python_executable=sys.executable,
        torch_version=torch.__version__,
        torch_cuda_version="test",
        cuda_available=True,
        cuda_device_count=1,
        cuda_device_names=("fake-cuda",),
        model_cache="fake-model",
        model_cache_exists=True,
        safetensor_shards=1,
        train_data="fake-train",
        train_data_exists=True,
        test_data="fake-test",
        test_data_exists=True,
        nvidia_smi_status="ok",
        blockers=tuple(),
    )


class _FakeTokenizer:
    mask_token_id = 99
    eos_token_id = None

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        del text, add_special_tokens
        return [11, 12, 13]


class _FakeLLaDAModel:
    device = torch.device("cpu")


class _FakeBatch:
    def __init__(self, **values) -> None:
        self.__dict__.update(values)

    def as_batch(self) -> "_FakeBatch":
        return self


class _FakeDecodeRecord:
    def __init__(self, generated_tokens: torch.Tensor, deltas: tuple[_FakeBatch, ...]) -> None:
        self._generated_tokens = generated_tokens
        self.deltas = deltas

    def __getitem__(self, index: int) -> _FakeBatch:
        if index != -1:
            raise IndexError(index)
        return _FakeBatch(generated_tokens=self._generated_tokens)


def fake_generate_with_attention(*, model, input_ids: torch.Tensor, tokenizer, args, oracle_capture) -> _FakeDecodeRecord:
    del model, tokenizer
    seq_len = int(input_ids.numel() + int(args.max_new_tokens))
    _record_fake_capture(oracle_capture, seq_len=seq_len, include_attention=True)
    return _fake_decode_record(int(args.max_new_tokens))


def fake_generate_with_temporal_attention(*, model, input_ids: torch.Tensor, tokenizer, args, oracle_capture) -> _FakeDecodeRecord:
    del model, tokenizer
    max_new_tokens = int(args.max_new_tokens)
    seq_len = int(input_ids.numel() + max_new_tokens)
    _record_fake_temporal_capture(oracle_capture, seq_len=seq_len, steps=max_new_tokens)
    return _fake_decode_record_by_step(max_new_tokens)


def fake_generate_without_attention(*, model, input_ids: torch.Tensor, tokenizer, args, oracle_capture) -> _FakeDecodeRecord:
    del model, input_ids, tokenizer
    _record_fake_capture(oracle_capture, seq_len=19, include_attention=False)
    return _fake_decode_record(int(args.max_new_tokens))


def _record_fake_capture(oracle_capture, *, seq_len: int, include_attention: bool) -> None:
    values = torch.arange(1, 1 + seq_len, dtype=torch.float32).reshape(1, 1, seq_len, 1)
    for layer_idx in (0, 1):
        if include_attention:
            decision = torch.ones((1, 1, seq_len, seq_len), dtype=torch.float32) * float(layer_idx + 1)
            horizon = torch.ones((1, 1, seq_len, seq_len), dtype=torch.float32) * float(layer_idx + 3)
            oracle_capture.record_attention(layer_idx=layer_idx, attention_weights=decision)
            oracle_capture.record_attention(layer_idx=layer_idx, attention_weights=horizon)
        layer_values = values + float(layer_idx)
        oracle_capture.record_post_cache_kv(
            layer_idx=layer_idx,
            key_states=layer_values,
            value_states=layer_values,
            cache_positions=torch.arange(seq_len, dtype=torch.long),
        )


def _record_fake_temporal_capture(oracle_capture, *, seq_len: int, steps: int) -> None:
    values = torch.arange(1, 1 + seq_len, dtype=torch.float32).reshape(1, 1, seq_len, 1)
    for step in range(steps):
        for layer_idx in (0, 1):
            attention = torch.ones((1, 1, seq_len, seq_len), dtype=torch.float32) * float(1000 * layer_idx + step)
            oracle_capture.record_attention(layer_idx=layer_idx, attention_weights=attention)
    for layer_idx in (0, 1):
        layer_values = values + float(layer_idx)
        oracle_capture.record_post_cache_kv(
            layer_idx=layer_idx,
            key_states=layer_values,
            value_states=layer_values,
            cache_positions=torch.arange(seq_len, dtype=torch.long),
        )


def _fake_decode_record(max_new_tokens: int) -> _FakeDecodeRecord:
    generated = torch.arange(201, 201 + max_new_tokens, dtype=torch.long).reshape(1, max_new_tokens)
    delta = _FakeBatch(
        transfer_index=torch.arange(max_new_tokens, dtype=torch.long).reshape(1, max_new_tokens),
        transferred_tokens=generated,
    )
    return _FakeDecodeRecord(generated, (delta,))


def _fake_decode_record_by_step(max_new_tokens: int) -> _FakeDecodeRecord:
    generated = torch.arange(201, 201 + max_new_tokens, dtype=torch.long).reshape(1, max_new_tokens)
    deltas = tuple(
        _FakeBatch(
            transfer_index=torch.tensor([[position]], dtype=torch.long),
            transferred_tokens=generated[:, position : position + 1],
        )
        for position in range(max_new_tokens)
    )
    return _FakeDecodeRecord(generated, deltas)
