## Experiment Plan

**ID**: EXP-20260616-001
**Author**: Codex
**Date**: 2026-06-16
**Status**: [x] Planned  [ ] Running  [ ] Done  [ ] Abandoned

### 1. Motivation

dLLM prefix KV eviction needs a text-only future-utility scaffold before expensive LLaDA oracle labeling is wired in. This experiment validates the shared contract for attention, gradient, and grouped leave-one-out teacher labels plus a lightweight scorer interface.

### 2. Hypothesis

The three teacher signals can produce identical normalized label shapes and top-k retention decisions, so later oracle collection can swap the teacher source without changing scorer training or inference selection.

### 3. What We Change

- Teacher source: attention, gradient, grouped leave-one-out.
- Retention ratio: smoke values 0.25 and 0.5.

### 4. What We Measure

- Normalized label row sums.
- Deterministic top-k keep indices.
- CLI success/error behavior.

### 5. What Stays The Same

- Synthetic CPU fixture.
- Frozen base model assumption.
- Text hidden-state scorer with no spatial branch.
- Seed 0.

### 6. Baselines

- No cache eviction baseline is measured in this scaffold.
- d2Cache and Sparse-dLLM comparisons are future benchmark work.

### 7. Expected Result

All three teacher paths emit finite normalized labels over the same candidates, and the scorer smoke path emits non-empty keep indices without attention at inference.

### 8. Success Criteria

- `python -m unittest discover -s tests/future_utility -p 'test_*.py'` passes with `PYTHONPATH=src`.
- `PYTHONPATH=src python -m future_utility.cli smoke --teacher attention --retention 0.5 --out <path>` writes JSON with keep indices.
- Invalid retention fails before writing output.

### 9. What This Cannot Prove

- Real LLaDA label quality.
- Gradient-to-LOO rank correlation.
- Accuracy, memory, or throughput gains on GSM8K, HumanEval, or RULER.
- Compatibility with production KV cache mutation under 8B model inference.

### 10. Runtime / Resources

- GPU: none.
- Expected time: under 10 seconds.
- Disk: under 1 MB for smoke outputs.
