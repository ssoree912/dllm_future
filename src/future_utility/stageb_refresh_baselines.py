from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

from .records import JsonValue, RecordSchemaError

BaselineJsonValue: TypeAlias = JsonValue | list[str]
EXTERNAL_BASELINE_COMMANDS: Final = {
    "fast-dllm": "cd {repo} && python run_fast_dllm.py --stage-b-refresh-ledger {out}",
    "dkv-cache": "cd {repo} && python run_dkv_cache.py --stage-b-refresh-ledger {out}",
    "dllm-cache": "cd {repo} && python run_dllm_cache.py --stage-b-refresh-ledger {out}",
    "dyllm": "cd {repo} && python run_dyllm.py --stage-b-refresh-ledger {out}",
}


@dataclass(frozen=True, slots=True)
class StageBBaselineStatus:
    baseline: str
    status: str
    repo: str
    command_placeholder: str
    stage: str = "B"

    def to_jsonable(self) -> dict[str, BaselineJsonValue]:
        return {
            "stage": self.stage,
            "baseline": self.baseline,
            "status": self.status,
            "repo": self.repo,
            "command_placeholder": self.command_placeholder,
            "external_baselines": sorted(EXTERNAL_BASELINE_COMMANDS),
        }


def write_baseline_status(baseline: str, repo: Path, out: str | Path) -> StageBBaselineStatus:
    command = _baseline_command(baseline)
    status = "baseline_ready" if repo.exists() else "baseline_unavailable"
    result = StageBBaselineStatus(
        baseline=baseline,
        status=status,
        repo=str(repo),
        command_placeholder=command.format(repo=repo, out=out),
    )
    output_path = Path(out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_jsonable(), indent=2, sort_keys=True), encoding="utf-8")
    return result


def _baseline_command(baseline: str) -> str:
    if baseline not in EXTERNAL_BASELINE_COMMANDS:
        allowed = "|".join(sorted(EXTERNAL_BASELINE_COMMANDS))
        raise RecordSchemaError("baseline", allowed, baseline)
    return EXTERNAL_BASELINE_COMMANDS[baseline]
