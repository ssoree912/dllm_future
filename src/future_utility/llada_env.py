from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch

DEFAULT_MODEL_CACHE: Final = Path("../.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base")
DEFAULT_TRAIN_DATA: Final = Path("../data/gsm8k/train.jsonl")
DEFAULT_TEST_DATA: Final = Path("../data/gsm8k/test.jsonl")
NVIDIA_SMI_TIMEOUT_SECONDS: Final = 5


@dataclass(frozen=True, slots=True)
class LLaDADoctorConfig:
    model_cache: Path = DEFAULT_MODEL_CACHE
    train_data: Path = DEFAULT_TRAIN_DATA
    test_data: Path = DEFAULT_TEST_DATA


@dataclass(frozen=True, slots=True)
class LLaDADoctorReport:
    status: str
    python_executable: str
    torch_version: str
    torch_cuda_version: str
    cuda_available: bool
    cuda_device_count: int
    cuda_device_names: tuple[str, ...]
    model_cache: str
    model_cache_exists: bool
    safetensor_shards: int
    train_data: str
    train_data_exists: bool
    test_data: str
    test_data_exists: bool
    nvidia_smi_status: str
    blockers: tuple[str, ...]

    def to_jsonable(self) -> dict[str, bool | int | str | list[str]]:
        return {
            "status": self.status,
            "python_executable": self.python_executable,
            "torch_version": self.torch_version,
            "torch_cuda_version": self.torch_cuda_version,
            "cuda_available": self.cuda_available,
            "cuda_device_count": self.cuda_device_count,
            "cuda_device_names": list(self.cuda_device_names),
            "model_cache": self.model_cache,
            "model_cache_exists": self.model_cache_exists,
            "safetensor_shards": self.safetensor_shards,
            "train_data": self.train_data,
            "train_data_exists": self.train_data_exists,
            "test_data": self.test_data,
            "test_data_exists": self.test_data_exists,
            "nvidia_smi_status": self.nvidia_smi_status,
            "blockers": list(self.blockers),
        }


def inspect_llada_environment(config: LLaDADoctorConfig = LLaDADoctorConfig()) -> LLaDADoctorReport:
    model_cache = config.model_cache
    train_data = config.train_data
    test_data = config.test_data
    model_cache_exists = model_cache.exists()
    train_data_exists = train_data.exists()
    test_data_exists = test_data.exists()
    cuda_available = _cuda_available()
    device_count = _cuda_device_count(cuda_available)
    cuda_names = _cuda_device_names(device_count) if cuda_available else tuple()
    safetensor_shards = len(tuple(model_cache.rglob("*.safetensors"))) if model_cache_exists else 0
    nvidia_smi_status = _nvidia_smi_status()
    blockers = _blockers(
        cuda_available=cuda_available,
        device_count=device_count,
        model_cache_exists=model_cache_exists,
        safetensor_shards=safetensor_shards,
        train_data_exists=train_data_exists,
        test_data_exists=test_data_exists,
        nvidia_smi_status=nvidia_smi_status,
    )
    return LLaDADoctorReport(
        status="ready" if not blockers else "blocked",
        python_executable=sys.executable,
        torch_version=torch.__version__,
        torch_cuda_version=str(torch.version.cuda or "unavailable"),
        cuda_available=cuda_available,
        cuda_device_count=device_count,
        cuda_device_names=cuda_names,
        model_cache=str(model_cache),
        model_cache_exists=model_cache_exists,
        safetensor_shards=safetensor_shards,
        train_data=str(train_data),
        train_data_exists=train_data_exists,
        test_data=str(test_data),
        test_data_exists=test_data_exists,
        nvidia_smi_status=nvidia_smi_status,
        blockers=blockers,
    )


def _cuda_device_names(device_count: int) -> tuple[str, ...]:
    names: list[str] = []
    for device_idx in range(device_count):
        try:
            names.append(torch.cuda.get_device_name(device_idx))
        except RuntimeError:
            return tuple(names)
    return tuple(names)


def _cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except RuntimeError:
        return False


def _cuda_device_count(cuda_available: bool) -> int:
    if not cuda_available:
        return 0
    try:
        return int(torch.cuda.device_count())
    except RuntimeError:
        return 0


def _nvidia_smi_status() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
        )
    except FileNotFoundError:
        return "not_found"
    except subprocess.TimeoutExpired:
        return "timeout"
    if result.returncode == 0:
        return "ok"
    stderr = result.stderr.strip()
    return stderr if stderr else f"exit_{result.returncode}"


def _blockers(
    *,
    cuda_available: bool,
    device_count: int,
    model_cache_exists: bool,
    safetensor_shards: int,
    train_data_exists: bool,
    test_data_exists: bool,
    nvidia_smi_status: str,
) -> tuple[str, ...]:
    blockers: list[str] = []
    if not cuda_available:
        blockers.append("cuda unavailable")
    if device_count <= 0:
        blockers.append("no cuda devices")
    if nvidia_smi_status != "ok":
        blockers.append(f"nvidia-smi {nvidia_smi_status}")
    if not model_cache_exists:
        blockers.append("model cache missing")
    if safetensor_shards <= 0:
        blockers.append("model safetensor shards missing")
    if not train_data_exists:
        blockers.append("gsm8k train data missing")
    if not test_data_exists:
        blockers.append("gsm8k test data missing")
    return tuple(blockers)
