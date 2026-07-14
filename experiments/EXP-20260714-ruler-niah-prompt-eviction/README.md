# RULER-NIAH Prompt-KV Eviction Diagnostic

Training-free diagnostic that asks one question: **does prompt/context-KV eviction have
headroom that a *learned* scorer could capture**, in a genuinely long-context regime
(RULER NIAH-single at 4k) on LLaDA-8B-Base?

Every prior future-utility experiment in this repo failed for reasons unrelated to the
eviction idea — short tasks with no eviction headroom, or a prompt-truncation artifact
(see the retrospective in `PLAN.md`). This is the first clean test of the core question.

## Data

Self-contained RULER-style **NIAH-single** (needle-in-a-haystack), generated with the
target model's own tokenizer so the token budget is exact.

- **Generator:** `tasks/ruler_niah/gen_niah.py` — deterministic given a seed.
  - Haystack: benign filler sentences repeated/assembled to a token budget.
  - Needle: `"The special magic {word} number is {number}."` inserted at depth
    ∈ {0.1, 0.5, 0.9} (start / middle / end of the haystack).
  - Question: `"What is the special magic {word} number ...? Answer with the number only."`
  - Answer: the `{number}` (7-digit, unique in the prompt → unambiguous scoring).
- **Dataset:** `tasks/ruler_niah/data/niah_4096_50.jsonl` — 50 samples, prompt ≈ 4040 tokens
  (+32 generated ≤ LLaDA's 4096 context). Fields: `input` (full prompt), `answer`,
  `needle_text`, `needle_char_span`, `needle_token_span`, `depth`, `word`.
- **Meta:** `tasks/ruler_niah/data/niah_4096_50.meta.json` — records `marker_token_ids`
  (the constant `"The special magic"` phrase, `[468, 3178, 14905]` for LLaDA) so the cache
  can locate the needle span at runtime without a per-sample side channel.
- Regenerate / change length:
  `python tasks/ruler_niah/gen_niah.py --model-path <LLaDA> --ctx 4096 --num-samples 50`.

## Structure

```
tasks/ruler_niah/
  gen_niah.py                       # data generator (importable: build_sample / build_dataset)
  ruler_niah.yaml                   # lm-eval task (auto-discovered; dataset_path: json)
  utils.py                          # doc_to_text + process_results (exact_match, needle_recall)
  data/niah_4096_50.jsonl(.meta.json)

src/future_utility/runtime_prompt_eviction_cache.py   # the cache (subclasses dCache)
src/cache/prompt_eviction_cache.py                     # Hydra-facing wrapper
src/cache/__init__.py                                  # registers PromptEvictionCache
configs/cache/prompt_eviction_cache.yaml               # cache=prompt_eviction_cache
configs/gen_args.py                                    # ruler/niah -> max_new_tokens=32

tests/future_utility/test_niah_generator.py            # 5 CPU tests (spans, depth, marker)
tests/future_utility/test_prompt_eviction_cache.py     # 9 CPU tests (keep-sets, masking, config)

experiments/EXP-20260714-ruler-niah-prompt-eviction/
  PLAN.md   README.md   run_sanity.sh   run_diag.sh   analyze.py
```

## The cache

`RuntimePromptEvictionCache` subclasses `dCache` directly (no KV reuse — a NoCacheLayer
recompute path), so logits equal the `cache=null` baseline **plus** an eviction mask.
Unlike every other cache here (which protects the prompt and evicts *response* tokens),
this one evicts **prompt/context KV** — the regime where eviction actually has headroom.

Eviction is **logical**: an additive `-inf` bias on dropped prompt-key columns
(`_add_prompt_mask`), the standard accuracy-under-eviction proxy (H2O / SnapKV / Sparse-dLLM).
It does not physically free KV memory — fine for a headroom diagnostic.

Four keep-set policies at a matched budget `K = floor(keep_ratio · prompt_len)`, each fixed
once at prefill:

| policy | keep-set | role |
|---|---|---|
| `full` | all prompt keys | sanity check (== no-eviction) |
| `recency` | `sink_tokens` sinks + last `K−s` prompt keys | streaming-LLM baseline (weak) |
| `attention` | top-`K` prompt keys by attention mass from the masked response query rows during prefill (SnapKV lower bound) | **the decisive baseline** |
| `oracle_needle` | sinks + marker-anchored needle window + recency fill to `K` | ceiling (needle retention = 100%) |

**Decision = `oracle_needle − attention` gap.** oracle ≫ attention ⇒ real headroom a learned
scorer could capture (proceed). attention ≈ oracle ⇒ cheap attention already finds the needle
(direction dead — a negative result established without another training run).

## Metric

Lead with **`needle_recall`** (did the needle number survive eviction; lower-variance at
n=50), **`exact_match`** confirms. Behavioral: if the needle KV is evicted, the model cannot
emit the number, so recall drops. Both come from `utils.process_results`.

## How to run (GPU 2 only on this box)

```bash
bash run_sanity.sh          # HARD GATE: full-cache needle_recall must be high at 4k
bash run_diag.sh            # policy × keep_ratio sweep -> analyze.py table
python analyze.py --run-root /workspace/dllm/runs/EXP-20260714-ruler-niah-prompt-eviction
```

`oracle_needle` reads the marker span from `NIAH_MARKER_META` (set by `run_diag.sh`).

## Verification status (as of commit)

- 14/14 CPU unit tests pass (`pytest tests/future_utility/test_{niah_generator,prompt_eviction_cache}.py`).
- Hydra config instantiation verified for all policies.
- GPU 2 smoke (3 samples, r=0.25): full **1.0/1.0**, recency **0.33/0.33**,
  attention **1.0/1.0**, oracle_needle **1.0/1.0**; peak mem 19.95 GB, ~45 s/sample.
  End-to-end path confirmed for all four policies. The 50-sample sweep is what decides.
