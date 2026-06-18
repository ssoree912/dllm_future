#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/../.."

if [ "${ALLOW_LEGACY_SCORE_VALIDATION:-0}" != "1" ]; then
  cat >&2 <<'EOF'
EXP-20260617-score-validation is a legacy student-score validation script.
It is out of scope for .omo/plans/real-future-utility-teachers.md, which
explicitly excludes MLP student training. Existing run artifacts are retained
for history only and are not evidence for the real-teacher pipeline.

Set ALLOW_LEGACY_SCORE_VALIDATION=1 only when intentionally rerunning this
legacy student experiment outside the real-teacher plan.
EOF
  exit 2
fi

RUN_ROOT=/workspace/dllm/runs/EXP-20260617-score-validation
SRC_ROOT=/workspace/dllm/runs/EXP-20260617-300-teachers
PY=/opt/conda/envs/d2cache/bin/python
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=src
rm -rf "$RUN_ROOT"
mkdir -p "$RUN_ROOT/logs"
"$PY" - <<'PY'
from pathlib import Path
import random

run_root = Path("/workspace/dllm/runs/EXP-20260617-score-validation")
src_root = Path("/workspace/dllm/runs/EXP-20260617-300-teachers")
for teacher in ("attention", "gradient", "loo"):
    files = sorted((src_root / f"labels_{teacher}").glob("*.pt"))
    if len(files) != 300:
        raise SystemExit(f"{teacher}: expected 300 labels, got {len(files)}")
    rng = random.Random(42)
    rng.shuffle(files)
    for split, selected in (("train", files[:240]), ("val", files[240:])):
        out_dir = run_root / "splits" / teacher / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in selected:
            (out_dir / path.name).symlink_to(path)
PY
for teacher in attention gradient loo
do
  "$PY" -m future_utility.oracle_cli train-student \
    --labels "$RUN_ROOT/splits/$teacher/train" \
    --out "$RUN_ROOT/students/$teacher" \
    --steps "${STEPS:-20}" \
    --lr 0.05 \
    --scorer-dim 32 \
    > "$RUN_ROOT/logs/train_$teacher.log" 2>&1
  for retention in 0.10 0.25 0.50
  do
    tag=$(printf '%s' "$retention" | tr -d .)
    "$PY" -m future_utility.oracle_cli eval-student \
      --checkpoint "$RUN_ROOT/students/$teacher" \
      --labels "$RUN_ROOT/splits/$teacher/val" \
      --retention "$retention" \
      > "$RUN_ROOT/eval_student_${teacher}_${tag}.json"
    "$PY" -m future_utility.oracle_cli eval-teacher \
      --records "$RUN_ROOT/splits/$teacher/val" \
      --retention "$retention" \
      > "$RUN_ROOT/eval_teacher_${teacher}_${tag}.json"
  done
done
"$PY" - <<'PY'
from __future__ import annotations

import json
from pathlib import Path

import torch

from future_utility.records import load_teacher_artifact
from future_utility.student import FutureUtilityScorer
from future_utility.teachers import topk_keep_mask

run_root = Path("/workspace/dllm/runs/EXP-20260617-score-validation")
rows: list[dict[str, float | int | str | bool]] = []
for teacher in ("attention", "gradient", "loo"):
    scorer = FutureUtilityScorer.from_pretrained(run_root / "students" / teacher)
    artifacts = [
        load_teacher_artifact(path)
        for path in sorted((run_root / "splits" / teacher / "val").glob("*.pt"))
    ]
    for retention in (0.10, 0.25, 0.50):
        layer_overlaps: list[float] = []
        student_masses: list[float] = []
        teacher_masses: list[float] = []
        prefix_masses: list[float] = []
        student_beats_prefix: list[bool] = []
        for artifact in artifacts:
            local_candidates = torch.arange(artifact.candidate_indices.numel(), dtype=torch.long)
            artifact_student_mass = 0.0
            artifact_prefix_mass = 0.0
            for layer_offset, layer_idx in enumerate(artifact.layer_indices):
                target = artifact.teacher_norm[layer_offset]
                hidden = artifact.hidden_states[layer_offset].unsqueeze(0)
                with torch.no_grad():
                    scores = scorer.forward_layer(layer_idx, hidden, local_candidates)
                student_mask = topk_keep_mask(scores, retention=retention)[0]
                teacher_mask = topk_keep_mask(target.unsqueeze(0), retention=retention)[0]
                prefix_mask = torch.zeros_like(teacher_mask)
                prefix_mask[: int(teacher_mask.sum().item())] = True
                overlap = (student_mask & teacher_mask).sum().item() / teacher_mask.sum().item()
                layer_overlaps.append(float(overlap))
                artifact_student_mass += float(target.masked_select(student_mask).sum().item())
                artifact_prefix_mass += float(target.masked_select(prefix_mask).sum().item())
            student_masses.append(artifact_student_mass)
            teacher_mask_all = topk_keep_mask(artifact.teacher_norm, retention=retention)
            teacher_masses.append(float(artifact.teacher_norm.masked_select(teacher_mask_all).sum().item()))
            prefix_masses.append(artifact_prefix_mass)
            student_beats_prefix.append(artifact_student_mass > artifact_prefix_mass)
        tag = f"{retention:.2f}".replace(".", "")
        teacher_eval = json.loads((run_root / f"eval_teacher_{teacher}_{tag}.json").read_text())
        student_eval = json.loads((run_root / f"eval_student_{teacher}_{tag}.json").read_text())
        avg_student_mass = sum(student_masses) / len(student_masses)
        avg_teacher_mass = sum(teacher_masses) / len(teacher_masses)
        rows.append(
            {
                "teacher": teacher,
                "retention": retention,
                "val_samples": len(artifacts),
                "avg_topk_overlap": sum(layer_overlaps) / len(layer_overlaps),
                "eval_student_avg_topk_overlap": student_eval["avg_topk_overlap"],
                "student_retained_mass": avg_student_mass,
                "teacher_retained_mass": avg_teacher_mass,
                "prefix_retained_mass": sum(prefix_masses) / len(prefix_masses),
                "student_vs_teacher_mass_ratio": avg_student_mass / avg_teacher_mass,
                "student_beats_prefix_rate": sum(student_beats_prefix) / len(student_beats_prefix),
                "teacher_beats_prefix_rate": teacher_eval["beats_prefix_rate"],
                "uses_attention_at_inference": student_eval["uses_attention_at_inference"],
            }
        )
(run_root / "summary.json").write_text(json.dumps(rows, indent=2, sort_keys=True))
print(json.dumps(rows, indent=2, sort_keys=True))
PY
