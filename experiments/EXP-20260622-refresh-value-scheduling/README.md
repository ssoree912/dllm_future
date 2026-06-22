# EXP-20260622 Refresh-Value Scheduling

This is the Stage-B runbook for
`../../../.omo/plans/dllm-refresh-value-scheduling.md`. It is separate from
the Stage-A visibility/retention scaffold in
`../EXP-20260620-blockwise-future-utility/`.

Stage-B measures refresh scheduling over mixed-cache states. The action is
reuse versus refresh for response-side candidates, with active query positions
kept fresh. Reports are compute and latency oriented.

All run scripts write only to fresh output directories. They exit before doing
work when the requested output root already exists.

## Files

- `run_smoke.sh`: end-to-end synthetic smoke for trace collection, finite
  labels, gradient labels, proxy labels, student training, scheduler replay,
  E1-E5 eval, and paper JSON export.
- `run_pilot.sh`: E1-E5 pilot planner for 300, 600, and 1200 prompt scales.
- `run_llada_gated_smoke.sh`: doctor-gated real LLaDA command planner.
- `run_llada_benchmark.sh`: real LLaDA origin and local dLLMCache benchmark
  runner with the same dataset samples and JSON accuracy/latency summary.
- `run_baselines.sh`: local and external baseline command planner.
- `export_paper_json.sh`: converts eval, scheduler, and ledger artifacts into
  table/plot JSON.
- `related_work_ledger.json`: checked related-work status and baseline
  decisions.
- `paper_exports/*.json`: stable JSON table/plot schemas for paper writing.

## Synthetic Smoke

Preview without execution:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_smoke.sh --dry-run
```

Run into a fresh output directory:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_smoke.sh \
  --dataset ../data/gsm8k/test.jsonl \
  --out-root experiments/EXP-20260622-refresh-value-scheduling/runs/smoke-$(date -u +%Y%m%dT%H%M%SZ)
```

## Real LLaDA Doctor-Gated Smoke

Preview the real backend gate and command surface:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_llada_gated_smoke.sh --dry-run
```

Run the gate into a fresh output directory:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_llada_gated_smoke.sh \
  --dataset ../data/gsm8k/test.jsonl \
  --out-root experiments/EXP-20260622-refresh-value-scheduling/runs/llada-limit1-$(date -u +%Y%m%dT%H%M%SZ)
```

The script runs the LLaDA doctor first. If the current Stage-B CLI lacks the
real backend command surface, it writes a structured blocker artifact instead
of treating the run as successful.

## Real LLaDA Origin/Cache Benchmark

Preview the benchmark command:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_llada_benchmark.sh \
  --dry-run \
  --trace experiments/EXP-20260622-refresh-value-scheduling/runs/pilot-300/trace
```

Run one shared-sample benchmark into a fresh output directory:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_llada_benchmark.sh \
  --dataset ../data/gsm8k/test.jsonl \
  --out-root experiments/EXP-20260622-refresh-value-scheduling/runs/llada-benchmark-$(date -u +%Y%m%dT%H%M%SZ) \
  --limit 10 \
  --policies "origin dllm-cache-local refresh-value-online d2cache-local" \
  --attention-impl eager \
  --trace experiments/EXP-20260622-refresh-value-scheduling/runs/pilot-300/trace
```

The output file is `llada_benchmark.json`. It reports per-policy exact match,
latency, token throughput, CUDA peak memory, and per-sample predictions. Each
real-generate policy row also exposes the d2Cache-style metric names
`accuracy`, `throughput`, `tps`, `full_throughput`, `full_tps`, `latency`,
`total_time`, `input_length`, and `peak_memory_allocated_GB`, so origin,
dLLM-Cache-local, refresh-value-online, and d2Cache-local can be compared with
the same table schema used by d2Cache's `eval.py`. The
`origin`, `dllm-cache-local`, `refresh-value-online`, and `d2cache-local`
policies execute real LLaDA generation through this repository. d2Cache-local
requires `--attention-impl eager` because its attention rollout needs attention
weights. `refresh-value-online` is the Stage-B
online proxy runtime cache: active query positions are always refreshed, then a
cheap age/confidence/mask-state proxy chooses up to `--budget` extra response
positions between full refreshes. The benchmark sets `eviction_enabled` to
`false`; this Stage-B work is refresh scheduling, not KV eviction.

Official d2Cache runs write `results.json` from `/workspace/dllm/d2Cache/eval.py`.
When `--d2cache-results` is provided, this benchmark adds the d2Cache row under
`external_baseline_metrics` for cross-checking official lm-eval runs. The
normalized fields come from d2Cache's own output: task accuracy (`exact_match`,
`acc`, `math_verify`, or `pass@1`),
`throughput`, `tps`, `full_throughput`, `full_tps`, `latency`, `total_time`,
`input_length`, and `peak_memory_allocated_GB`.

## E1-E5 Pilot

Preview pilot commands:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_pilot.sh --dry-run --prompts 300
sh experiments/EXP-20260622-refresh-value-scheduling/run_pilot.sh --dry-run --prompts 600
sh experiments/EXP-20260622-refresh-value-scheduling/run_pilot.sh --dry-run --prompts 1200
```

Run a pilot into a fresh output directory:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_pilot.sh \
  --prompts 300 \
  --dataset ../data/gsm8k/test.jsonl \
  --out-root experiments/EXP-20260622-refresh-value-scheduling/runs/pilot-300-$(date -u +%Y%m%dT%H%M%SZ)
```

## Baseline Checks

Preview local and external baseline commands:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_baselines.sh --dry-run \
  --trace experiments/EXP-20260622-refresh-value-scheduling/runs/smoke/trace \
  --out-root experiments/EXP-20260622-refresh-value-scheduling/runs/baselines-DRY-RUN
```

Run checks after a trace exists:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/run_baselines.sh \
  --trace experiments/EXP-20260622-refresh-value-scheduling/runs/smoke/trace \
  --out-root experiments/EXP-20260622-refresh-value-scheduling/runs/baselines-$(date -u +%Y%m%dT%H%M%SZ)
```

External baselines require their repository path. Missing paths produce
structured `baseline_unavailable` JSON through the Stage-B CLI.

## Paper JSON Exports

Export from an existing E1-E5 eval:

```sh
cd /workspace/dllm/d_future
sh experiments/EXP-20260622-refresh-value-scheduling/export_paper_json.sh \
  --eval experiments/EXP-20260622-refresh-value-scheduling/runs/smoke/eval/e1-e5.json \
  --scheduler experiments/EXP-20260622-refresh-value-scheduling/runs/smoke/scheduler/online-proxy.json \
  --ledger experiments/EXP-20260622-refresh-value-scheduling/related_work_ledger.json \
  --out-dir experiments/EXP-20260622-refresh-value-scheduling/runs/smoke/paper_exports
```
