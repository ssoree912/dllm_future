# Stage-A Gate Report

Experiment: EXP-20260620-blockwise-future-utility
Run root:
Date:
Dataset:
Prompt count:
Trace source:

## Legacy Boundary

- Older prompt/gold teacher-forced outputs used: no
- Legacy artifact paths referenced: none
- If any legacy path was inspected, reason:

## Gate 0 Intervention Correctness

Command:

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m unittest tests.future_utility.test_stagea_visibility.StageAVisibilityInterventionTests.test_all_keep_equals_dense_and_single_drop_masks_only_active_candidate_edges -v
```

Observable:

Result:

## Gate 1 Oracle Gap

Command:

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli eval-signals --records "$RUN_ROOT/trace" \
  --labels-root "$RUN_ROOT/labels/future-attention" --retention 0.50 \
  --out "$RUN_ROOT/gates/gate-1-oracle-gap.json"
```

Observable:

Result:

## Gate 2 Gradient Fidelity

Command:

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m unittest tests.future_utility.test_stagea_gradient.StageAGradientTeacherTests.test_gate_or_gradxkv_labels_are_finite_nonuniform_and_clear_parameter_grads -v
```

Observable:

Result:

## Gate 3 Distillation

Command:

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli train-student --labels "$RUN_ROOT/labels/future-attention" \
  --out "$RUN_ROOT/student" --steps 80 --device cpu
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli eval-student --checkpoint "$RUN_ROOT/student" \
  --labels "$RUN_ROOT/labels/future-attention" --retention 0.50
```

Observable:

Result:

## Gate 4 Deferred Stage-B Transfer

Command:

```sh
cd /workspace/dllm/d_future
mkdir -p "$RUN_ROOT/gates"
printf '%s\n' 'DEFERRED: Stage-B transfer is not implemented in Stage-A.' \
  > "$RUN_ROOT/gates/gate-4-deferred.txt"
```

Observable:

Result: deferred
