# EXP-20260620 Block-Wise Future Utility

This experiment is the Stage-A runbook for
`../../../.omo/plans/dllm-blockwise-future-utility.md`. It uses dense semi-AR traces,
response non-active candidates, and active-query visibility intervention. Older
prompt/gold teacher-forced experiments are legacy only and are not evidence for
Stage-A.

Stage-A keeps full sequence state available and evaluates logical visibility
signals. Do not report resource-transfer wins from this experiment. Gate 4 is
deferred until the Stage-B implementation exists.

All output paths must be new. The scripts refuse to run into an existing
`--out-root`, and the dry-run mode only prints commands.

## Files

- `run_smoke.sh`: synthetic Stage-A smoke for trace, attention/gradient/LOO
  labels, signal eval, explicit student features, and student distillation.
- `run_pilot.sh`: pilot command planner for 300, 600, and 1200 prompt scales.
- `templates/gate-report.md`: copy for gate reports.
- `templates/pilot-manifest.md`: copy for pilot manifests.

## Doctor

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli doctor --json \
  --model-cache ../.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base
```

## Smoke

Preview without execution:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260620-blockwise-future-utility/run_smoke.sh --dry-run
```

Run into a fresh output directory:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260620-blockwise-future-utility/run_smoke.sh \
  --dataset ../data/gsm8k/test.jsonl \
  --out-root experiments/EXP-20260620-blockwise-future-utility/runs/smoke-$(date -u +%Y%m%dT%H%M%SZ)
```

## Pilot Scale Placeholders

These are placeholders for pilot planning. They use the same dense trace root
for all teacher extraction commands at each prompt count.

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260620-blockwise-future-utility/run_pilot.sh --dry-run --prompts 300
sh experiments/EXP-20260620-blockwise-future-utility/run_pilot.sh --dry-run --prompts 600
sh experiments/EXP-20260620-blockwise-future-utility/run_pilot.sh --dry-run --prompts 1200
```

## Real LLaDA Attention Pilot

Run doctor first. Continue only when the JSON reports `"status": "ready"`.
Use a fresh `RUN_ROOT`; the pilot commands below write one real eager-attention
trace, the three supported real attention labels, and a Stage-A Gate 1 signal
quality report.

```sh
cd /workspace/dllm/d_future
RUN_ROOT=experiments/EXP-20260620-blockwise-future-utility/runs/real-attention-limit1-$(date -u +%Y%m%dT%H%M%SZ)
TRACE_DIR="$RUN_ROOT/trace"
LABEL_ROOT="$RUN_ROOT/labels"
GATE_DIR="$RUN_ROOT/gates"
PYTHON_BIN="${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}"
mkdir -p "$GATE_DIR"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli doctor \
  --json --model-cache ../.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli collect-trace \
  --backend llada --model-path ../.hf_cache/hub/models--GSAI-ML--LLaDA-8B-Base \
  --model-name LLaDA-8B-Base --device cuda:0 --dtype bfloat16 --attention-impl eager \
  --dataset ../data/gsm8k/test.jsonl --limit 1 --max-new-tokens 128 --block-length 32 \
  --out "$TRACE_DIR"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli label \
  --teacher current-attention --records "$TRACE_DIR" --out "$LABEL_ROOT/current-attention"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli label \
  --teacher future-attention --records "$TRACE_DIR" --out "$LABEL_ROOT/future-attention"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli label \
  --teacher future-attention-value-norm --records "$TRACE_DIR" --out "$LABEL_ROOT/future-attention-value-norm"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "$PYTHON_BIN" -m future_utility.stagea_cli eval-signals \
  --records "$TRACE_DIR" --labels-root "$LABEL_ROOT" --retention 0.50 \
  --out "$GATE_DIR/gate-1-signal-quality.json"
```

This Stage-A eval is signal quality only. It does not claim resource transfer,
physical cache deletion, or serving performance.

## Gate Commands

Gate 0 intervention correctness:

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m unittest tests.future_utility.test_stagea_visibility.StageAVisibilityInterventionTests.test_all_keep_equals_dense_and_single_drop_masks_only_active_candidate_edges -v
```

Gate 1 signal quality:

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli eval-signals \
  --records experiments/EXP-20260620-blockwise-future-utility/runs/smoke/trace \
  --labels-root experiments/EXP-20260620-blockwise-future-utility/runs/smoke/labels \
  --retention 0.50 \
  --out experiments/EXP-20260620-blockwise-future-utility/runs/smoke/gates/gate-1-signal-quality.json
```

Gate 2 synthetic gradient/LOO fidelity; real backend deferred:

The commands below are synthetic Stage-A checks. Real LLaDA gradient and LOO
teachers are deferred until replay or ablation capture is implemented for the
real backend.

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli label \
  --teacher gradient \
  --records experiments/EXP-20260620-blockwise-future-utility/runs/smoke/trace \
  --out experiments/EXP-20260620-blockwise-future-utility/runs/smoke/labels/gradient
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli label \
  --teacher loo \
  --records experiments/EXP-20260620-blockwise-future-utility/runs/smoke/trace \
  --out experiments/EXP-20260620-blockwise-future-utility/runs/smoke/labels/loo
```

Gate 3 distillation:

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli build-student-features \
  --labels experiments/EXP-20260620-blockwise-future-utility/runs/smoke/labels/future-attention \
  --out experiments/EXP-20260620-blockwise-future-utility/runs/smoke/student-features/future-attention \
  --source synthetic-smoke
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli train-student \
  --labels experiments/EXP-20260620-blockwise-future-utility/runs/smoke/student-features/future-attention \
  --out experiments/EXP-20260620-blockwise-future-utility/runs/smoke/student \
  --steps 80 --device cpu
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli eval-student \
  --checkpoint experiments/EXP-20260620-blockwise-future-utility/runs/smoke/student \
  --labels experiments/EXP-20260620-blockwise-future-utility/runs/smoke/student-features/future-attention \
  --retention 0.50
```

Gate 4 deferred Stage-B transfer:

```sh
cd /workspace/dllm/d_future
mkdir -p experiments/EXP-20260620-blockwise-future-utility/runs/stage-b-deferred/gates
printf '%s\n' 'DEFERRED: Stage-B transfer is not implemented in Stage-A.' \
  > experiments/EXP-20260620-blockwise-future-utility/runs/stage-b-deferred/gates/gate-4-deferred.txt
```
