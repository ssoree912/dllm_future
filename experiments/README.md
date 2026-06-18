# Experiment Index

Scope note: `EXP-20260617-real-teacher-smoke` is the experiment record for
`.omo/plans/real-future-utility-teachers.md`. The legacy
`EXP-20260617-score-validation` record is retained for prior student-score
validation history only; it is out of scope for the real-teacher plan and is
not evidence for the real gradient/LOO teacher pipeline.

| ID | Date | Hypothesis | Result | Status |
|---|---|---|---|---|
| EXP-20260616-001 | 2026-06-16 | Future-utility teacher contracts can share one text-only scorer/eviction interface | Contract scaffold only | Planned |
| EXP-20260617-300-teachers | 2026-06-17 | 300 GSM8K real oracle records can feed three teacher label jobs split across 3 GPUs | 300 oracle + 300 labels per teacher; eval-teacher complete | Done |
| EXP-20260617-real-teacher-smoke | 2026-06-17 | 10 real oracle records can produce real attention, gradient, and grouped-LOO labels before a 300 rerun | 10-label smoke + ablation complete; 300 real rerun not run | Done for smoke |
| EXP-20260618-real-teacher-300-eval | 2026-06-18 | Real 300-sample full-origin ablation can compare attention, gradient, and LOO teacher keep sets | 300 labels per teacher + full-origin ablation complete; LOO best by KL | Done |
| EXP-20260618-gsm8k-acc-300 | 2026-06-18 | LLaDA-8B-Base vanilla full-origin generation can produce real GSM8K exact-match on 300 samples | Flexible EM 0.7067, strict EM 0.6967 | Done |
| EXP-20260617-score-validation | 2026-06-17 | Legacy student-score validation over prior 300-label artifacts | Out of scope for `.omo/plans/real-future-utility-teachers.md`; retained history only | Legacy / not current-plan evidence |
| EXP-20260617-ablation-smoke | 2026-06-17 | Small full-origin vs teacher-selected masked-input comparison can identify useful scores before training | 10-sample masked-input smoke complete; attention best by KL at r=0.50 | Done |
