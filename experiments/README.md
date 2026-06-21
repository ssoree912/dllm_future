# Experiment Index

Scope note: `EXP-20260620-blockwise-future-utility` is the Stage-A experiment
record for `../../.omo/plans/dllm-blockwise-future-utility.md`. All older
prompt/gold or teacher-forced experiments are retained as legacy history only.
They are not evidence for Stage-A block-wise future utility because their
records predate dense semi-AR traces, response non-active candidates, and
active-query visibility intervention.

| ID | Date | Hypothesis | Result | Status |
|---|---|---|---|---|
| EXP-20260620-blockwise-future-utility | 2026-06-20 | Stage-A dense semi-AR block decisions can support gate checks for future-utility signals and student distillation | Runbook and gates added; outputs must live under fresh `runs/` paths | Active Stage-A runbook |
| EXP-20260616-001 | 2026-06-16 | Future-utility teacher contracts can share one text-only scorer/eviction interface | Contract scaffold only | Legacy; not evidence for Stage-A |
| EXP-20260617-300-teachers | 2026-06-17 | 300 GSM8K real oracle records can feed three teacher label jobs split across 3 GPUs | 300 oracle + 300 labels per teacher; eval-teacher complete | Legacy prompt/gold teacher-forced; not evidence for Stage-A |
| EXP-20260617-real-teacher-smoke | 2026-06-17 | 10 real oracle records can produce real attention, gradient, and grouped-LOO labels before a 300 rerun | 10-label smoke + ablation complete; 300 real rerun not run | Legacy prompt/gold teacher-forced; not evidence for Stage-A |
| EXP-20260618-real-teacher-300-eval | 2026-06-18 | Real 300-sample full-origin ablation can compare attention, gradient, and LOO teacher keep sets | 300 labels per teacher + full-origin ablation complete; LOO best by KL | Legacy prompt/gold teacher-forced; not evidence for Stage-A |
| EXP-20260618-gsm8k-acc-300 | 2026-06-18 | LLaDA-8B-Base vanilla full-origin generation can produce real GSM8K exact-match on 300 samples | Flexible EM 0.7067, strict EM 0.6967 | Legacy baseline; not Stage-A signal evidence |
| EXP-20260617-score-validation | 2026-06-17 | Legacy student-score validation over prior 300-label artifacts | Retained history only | Legacy; not evidence for Stage-A |
| EXP-20260617-ablation-smoke | 2026-06-17 | Small full-origin vs teacher-selected masked-input comparison can identify useful scores before training | 10-sample masked-input smoke complete; attention best by KL at r=0.50 | Legacy masked-input comparison; not evidence for Stage-A |
