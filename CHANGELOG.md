# Changelog

## 0.3.0

The v0.2 ranking was decided by constants, not experiments. This release makes every
design axis mechanistically real and every number in the docs reproducible.

**Fixed / changed (behaviour changes, see "Why" for each)**
- `identity` kernel was `abs(x)+0.1` (not an identity). It is now a true identity. Added `dpfp2`
  (Schlag et al. deterministic parameter-free projection, 4x feature width). `elwise` kept for
  compatibility but removed from the default grid.
- `normalize` now means L2-normalising phi(k) and phi(q) (valid for every kernel). v0.2 meant a
  linear-attention denominator; still available as `FastWeightMatrix(denominator=True)`.
- `delta_rule` was unstable and not Schlag's rule (raw phi with |phi|^2 > 1, then a normalised
  prediction). It is now `W += beta (v - W f) f^T` with L2-normalised f; with beta=1 it overwrites an
  address exactly (tested).
- `gated_outer_product` was numerically identical to `outer_product` in every benchmark (the gate was
  never supplied and a scalar gate cancels under normalisation). It is now a forgetting gate:
  `W <- decay W + beta v f^T`.
- `push_pull_dual` used an unrelated noisy "negative pair" write that the benchmark itself constructed.
  It is now the one-parameter family `W += beta (v - pull * W f) f^T`: pull=0 is the outer product,
  pull=1 the delta rule (both tested). The legacy `key_neg/value_neg` term is still accepted.
- `sequence_memorization_capacity` no longer multiplies by hand-set per-rule factors
  (1.00/1.18/1.12/1.28). It is a rule-independent upper bound.
- `associative_recall_score` / `composite_objective` now run the vectorised benchmark in `bench.py`.
  Before, `d_model`, `n_heads`, `learning_rate_schedule` and `write_mode` did not change the empirical
  score at all (verified), so 3/4 of the grid was duplicated work.
- `learning_rate_schedule="learned"` removed from the grid: it needs gradient training and cannot be
  evaluated zero-shot. `annealed` is beta_t = 1/sqrt(t+1). `write_mode="batched"` = chunks of 8 written
  against the chunk-start state.

**Added**
- `bench.py` (vectorised benchmark, multi-seed, reports metrics separately, never a single hidden scalar),
  `analysis.py` (Pareto front, main effects, interactions, inert-axis detector).
- `programmer.pull` axis (default `(0.5,)`, so the default grid stays 8,192 points).
- `examples/exhaustive_search.py` (resumable/shardable), `examples/refine_and_report.py` -> `RESULTS.md`.
- `results/results.jsonl.gz`: all 8,192 scored configurations.
- 20 tests, including reference-class vs vectorised equivalence.
