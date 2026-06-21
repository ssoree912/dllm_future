# Stage-A Pilot Manifest

Experiment: EXP-20260620-blockwise-future-utility
Run root:
Prompt count: 300 | 600 | 1200
Dataset:
Trace directory:

## Commands

Doctor:

```sh
cd /workspace/dllm/d_future
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src "${DLLM_PYTHON:-/opt/conda/envs/dllm/bin/python}" \
  -m future_utility.stagea_cli doctor --json
```

Pilot dry-run:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260620-blockwise-future-utility/run_pilot.sh --dry-run --prompts 300
```

## Outputs

- Dense trace:
- Current-attention labels:
- Future-attention labels:
- Future-attention value-norm labels:
- Gate report:

## Notes

- Do not copy legacy prompt/gold teacher-forced artifacts into this run.
- Do not reuse an existing output root.
- Stage-B transfer remains deferred.
