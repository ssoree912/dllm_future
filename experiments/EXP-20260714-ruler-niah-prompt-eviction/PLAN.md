# EXP-20260714-ruler-niah-prompt-eviction

## Question
Does **prompt/context-KV eviction** have headroom a *learned* scorer could capture — in a
genuinely long-context regime (RULER NIAH-single, 4k)? Every prior future-utility experiment
failed on short tasks (no eviction headroom) or from a prompt-truncation artifact, so this
core question was never actually tested. Training-free, 50 samples, LLaDA-8B-Base.

## Decisive comparison
**oracle_needle vs attention**, NOT oracle vs recency. On NIAH a known-needle oracle beats
recency almost by construction (strawman). The real question is whether cheap attention-mass
keeping (Sparse-dLLM lower bound) already finds the needle:
- attention ≈ oracle → attention already captures it → **direction dead**.
- oracle ≫ attention → genuine headroom → proceed to a prompt-candidate student.

## Metric
Lead with **needle_recall** (did the needle number survive eviction; lower-variance at n=50),
**exact_match** confirms. Behavioral: if the needle KV is evicted, the model cannot emit the
number, so needle_recall drops. The `oracle_needle − attention` gap decides.

## Policies (matched budget K = floor(keep_ratio · prompt_len))
| policy | keep-set | role |
|---|---|---|
| recency | sinks + last K | streaming-LLM baseline (weak) |
| attention | top-K prompt keys by attn mass from response rows | **decisive baseline** |
| oracle_needle | sinks + needle-window + recency fill | ceiling (retention 100%) |

Sweep `keep_ratio ∈ {0.1, 0.25, 0.5}`, `sink_tokens=4`. Full (no-cache) = reference.

## Run
```
bash run_sanity.sh   # HARD GATE: full-cache needle_recall must be high at 4k, else CTX=2048 retry
bash run_diag.sh     # policy x ratio sweep -> analyze.py table
```
All jobs pinned to **GPU 2** (`CUDA_VISIBLE_DEVICES=2`), one GPU only.

## Wiring
- Data: `tasks/ruler_niah/data/niah_4096_50.jsonl` (+ `.meta.json` marker ids).
- Task: `tasks/ruler_niah/{ruler_niah.yaml,utils.py}` (lm-eval auto-discovered).
- Cache: `cache=prompt_eviction_cache` → `src.cache.PromptEvictionCache`
  (`src/future_utility/runtime_prompt_eviction_cache.py`). Logical eviction via additive
  `-inf` on dropped prompt-key columns (H2O/SnapKV proxy; does not free KV memory).
- `oracle_needle` reads `NIAH_MARKER_META` (set by `run_diag.sh`) to locate the needle span.

## Out of scope
Student training on prompt candidates; real KV-memory freeing; >4k context / other models; VLM.
