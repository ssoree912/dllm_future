# d_future — Future-Utility KV Eviction for Diffusion LLMs

Research fork of [d²Cache](https://github.com/Kamichanw/d2Cache) for studying **KV-cache
eviction driven by *future utility*** in diffusion language models (LLaDA / Dream / SDAR).
Built on the upstream unified evaluation stack (Hydra + lm-eval-harness) and adds:

- **Future-utility caches** — learned two-student eviction/refresh policies and their
  training-free baselines (`src/future_utility/`, `src/cache/*`).
- **A long-context prompt-KV eviction diagnostic** — RULER NIAH-single, to test whether
  prompt/context eviction has headroom a learned scorer could capture
  (`tasks/ruler_niah/`, `experiments/EXP-20260714-ruler-niah-prompt-eviction/`).

The core research question and the retrospective on why earlier short-task experiments were
inconclusive live in `experiments/EXP-20260714-ruler-niah-prompt-eviction/{PLAN,README}.md`.

---

## Repository structure

```
d_future/
├── eval.py                     # entry point: Hydra config -> lm-eval simple_evaluate
├── configs/                    # Hydra config tree
│   ├── eval.yaml               #   top eval config (max_length: 4096, eval_args, ...)
│   ├── default.yaml            #   base defaults (dataset, batch_size, cache: null, ...)
│   ├── gen_args.py             #   per-(task,model,cache) generation defaults
│   ├── model/                  #   llada-base/inst, llada-1.5, dream-*, sdar-* (path via env)
│   ├── generation/             #   vanilla, ar, klass, pc_sampler, eb_sampler, wino
│   └── cache/                  #   cache selection (see "Caches" below)
├── src/
│   ├── cache/                  # config-facing cache wrappers (_target_ classes)
│   │   ├── base.py             #   dCache lifecycle (on_step_start / attention / ...)
│   │   ├── d2cache.py, dllm_cache.py, prefix_cache.py, blockd_cache.py
│   │   ├── prompt_eviction_cache.py        # NEW: prompt/context-KV eviction
│   │   ├── retention_only_cache.py, eviction_only_cache.py
│   │   ├── hidden_eviction_only_cache.py, evict_refresh_cache.py, two_student_cache.py
│   ├── future_utility/         # runtime caches + student scorers + policies
│   │   ├── runtime_prompt_eviction_cache.py   # NEW: the diagnostic cache (subclasses dCache)
│   │   ├── runtime_retention_only_cache.py / runtime_evict_refresh_cache.py / ...
│   │   ├── stagea_retention_student.py / stageb_hidden_student.py / two_student_policy.py
│   ├── generation/             # decoding strategies (vanilla/semi-AR, ar, klass, ...)
│   ├── frame.py                # Frame: prompts + generated_tokens + confidence + steps
│   ├── models/  utils/  third_party/
├── tasks/                      # lm-eval task definitions (auto-discovered)
│   ├── ruler_niah/             # NEW long-context NIAH-single diagnostic
│   │   ├── gen_niah.py         #   generator (LLaDA tokenizer, exact token budget)
│   │   ├── ruler_niah.yaml     #   task (dataset_path: json, exact_match + needle_recall)
│   │   ├── utils.py            #   doc_to_text / process_results
│   │   └── data/               #   niah_4096_50.jsonl (+ .meta.json marker ids)
│   ├── math-500/  humaneval/  ...
├── experiments/                # per-experiment PLAN / RESULT / run scripts
│   └── EXP-20260714-ruler-niah-prompt-eviction/   # PLAN, README, run_sanity, run_diag, analyze
├── tests/future_utility/       # unit tests (CPU; includes the new NIAH + cache tests)
├── docs/                       # upstream code-reading / usage guides
├── requirements/  scripts/  outputs/
```

---

## Setup

```bash
# Environment (this workspace uses the `dllm` conda env)
conda activate dllm            # python 3.11 + torch(+cu) + lm-eval + hydra
# (fresh install: conda create -n dllm python=3.11 -y && pip install -r requirements/common.txt)

# Model paths & HF flags — copy the template and edit paths
cp .env.example .env
```

`.env` maps each model name to a local/HF path (resolved by `configs/model/*.yaml` via
`${oc.env:...}`). **This fork's future-utility research uses `llada-base` only:**

| var | model | config name |
|---|---|---|
| `LLADA_BASE_PATH` | GSAI-ML/LLaDA-8B-Base | `llada-base` |

> On this box, models are in the HF cache; export the snapshot dir, e.g.
> `LLADA_BASE_PATH=$(ls -d ~/.cache/huggingface/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/*/ | head -1)`.

> [!NOTE]
> The framework (inherited from d²Cache) also supports `llada-inst`, `llada-1.5`,
> `dream-base`/`dream-inst`, and `sdar-8b-chat` (configs under `configs/model/`), but they
> are **not used** in this research — the future-utility caches and the RULER-NIAH
> diagnostic are LLaDA-8B-Base only.

---

## Configuration model (Hydra)

`eval.py` composes `configs/eval.yaml` → `configs/default.yaml`, then applies CLI overrides.
Key knobs:

- `model=<name>` — one of `configs/model/*` (path from `.env`).
- `dataset.name=<task>` — any lm-eval task (incl. local `tasks/*`); `dataset.size=<N>` limits samples.
- `generation=<strategy>` — one of `configs/generation/*` (`vanilla`, `ar`, `klass`, ...).
- `cache=<name>` — one of `configs/cache/*` (omit for full cache; default `cache: null`).
- `generation.max_new_tokens` / `generation.block_length` — per-task defaults set in
  `configs/gen_args.py` (e.g. `ruler`/`niah` → `max_new_tokens=32`), overridable on the CLI.

Each `configs/cache/*.yaml` has a `_target_: src.cache.<Class>` instantiated as a partial and
called with `model.config`. Student-based caches read checkpoints from env vars
(`TWO_HEAD_STUDENT_CHECKPOINT`, `RETENTION_STUDENT_CHECKPOINT`, `HIDDEN_STUDENT_CHECKPOINT`,
`REFRESH_VALUE_STUDENT_CHECKPOINT`).

### Caches (`configs/cache/`)

| config | class | evicts | notes |
|---|---|---|---|
| *(none / `null`)* | — | — | full cache reference |
| `prefix`, `dllm`, `blockd` | Prefix/dLLM/Blockd | — | upstream KV-cache baselines |
| `two_student_cache` | `TwoStudentCache` | response | learned eviction **+** refresh |
| `retention_only_cache` | `RetentionOnlyCache` | response | learned keep-set only |
| `eviction_only_cache` | `EvictionOnlyCache` | response | learned drop-set only |
| `hidden_eviction_only_cache` | `HiddenEvictionOnlyCache` | response | hidden-state student |
| `evict_refresh_cache` | `EvictRefreshCache` | response | learned evict + periodic refresh |
| **`prompt_eviction_cache`** | **`PromptEvictionCache`** | **prompt/context** | **NEW** training-free diagnostic |

---

## Running an evaluation

```bash
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src HYDRA_FULL_ERROR=1
python eval.py \
  model=llada-base \
  dataset.name=gsm8k dataset.size=100 batch_size=1 \
  generation=vanilla \
  hydra.run.dir=/path/to/run              # results -> <run>/results.json
```

Add a cache with `cache=<name>` and override its fields, e.g.:

```bash
python eval.py model=llada-base dataset.name=ruler_niah dataset.size=50 \
  generation=vanilla \
  cache=prompt_eviction_cache cache.policy=attention cache.keep_ratio=0.25
```

Results land at `<hydra.run.dir>/results.json` (metrics under `results.<task>`).

---

## RULER-NIAH prompt-KV eviction diagnostic (new)

Training-free test of whether **prompt/context-KV eviction** has headroom in a long-context
regime (NIAH-single at 4k on LLaDA-8B-Base). Four keep-set policies at a matched budget
`K = floor(keep_ratio · prompt_len)`:

| policy | keep-set | role |
|---|---|---|
| `full` | all prompt keys | sanity (== no eviction) |
| `recency` | sinks + last `K` | streaming-LLM baseline |
| `attention` | top-`K` by attention mass (SnapKV lower bound) | **decisive baseline** |
| `oracle_needle` | sinks + needle window + recency fill | ceiling (retention 100%) |

**Decision = `oracle_needle − attention` gap** (large ⇒ headroom for a learned scorer;
~0 ⇒ attention already finds the needle, direction dead). Eviction is logical (additive
`-inf` on dropped prompt-key columns; does not free KV memory — standard H2O/SnapKV proxy).

```bash
cd experiments/EXP-20260714-ruler-niah-prompt-eviction
bash run_sanity.sh     # full-cache gate at 4k
bash run_diag.sh       # policy × keep_ratio sweep
python analyze.py --run-root /workspace/dllm/runs/EXP-20260714-ruler-niah-prompt-eviction
```

Data & full method: `tasks/ruler_niah/` and the experiment's `README.md` / `PLAN.md`.

---

## Tests

```bash
conda activate dllm
python -m pytest tests/future_utility/ -q         # CPU unit tests
```

---

## Acknowledgment

Built on [d²Cache](https://github.com/Kamichanw/d2Cache) and the model / baseline authors'
open-source work. See the upstream `docs/` for cache and decoding-strategy usage guides.
