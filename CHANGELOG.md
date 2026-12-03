# Changelog

## 0.6.0

**Added**
- `CompiledModel` (`push_pull_fwp.model`): a compiled update rule together with its weights (slow
  projections `P`, `Vp`; programmed fast weights `W`). `from_seed`, `write`, `read`, `identify`, `reset`,
  `save`, `load`. With the same seed it reproduces the benchmark's identification accuracy exactly (tested).
- `.npz` format `push_pull_fwp.model/1`: loaded with `allow_pickle=False`; the rule is re-compiled from its
  source on load, shapes/finiteness/write-counter are validated; tampered files are rejected (tested).
- `weights/write_erase_dpfp2.npz` (example weights) and `examples/compiled_model.py`; `tests/test_v06.py`.
- Weights are random-projection slow weights plus programmed fast weights. Nothing is trained.

## 0.5.0

Compiler release; every v0.3/v0.4 number is unchanged (tested against the shipped results).

**Added**
- `push_pull_fwp.compiler`: `compile_rule(source)` turns an update rule written as a few lines
  (`err = v - erase * read(W, f)` ...) into a type-checked (scalar/vector/matrix) three-address IR that
  keeps **source order**. It is interpreted, never `exec`/`eval`'d; only `+ - *`, `read`, `outer` exist.
  `CompileError` carries the line number; `dump()` prints the ordered IR; `to_numpy_source()` prints
  equivalent NumPy text for reading. Warnings for unused locals and rules that never read `W`.
- `evaluate(..., program=rule)` scores a compiled rule (online writes only). Built-in rules compile to
  results identical to the hand-written reference (tested for all four rules).
- `examples/compile_rule.py`, `tests/test_v05.py`.

**Renamed (old names still accepted, nothing breaks)**
- "push" -> write, "pull" -> erase in docs and README. Rule `write_erase` == `push_pull_dual`;
  `evaluate(..., erase=)` / config key `programmer.erase` == `pull` / `programmer.pull`;
  `FastWeightMatrix.update(..., erase=)`. If a config sets both erase and pull to different values it raises.
- The Python package is still `push_pull_fwp` and the shipped results keep their legacy ids/keys;
  renaming the package would break imports and the results file, so it is a separate, deliberate step.

## 0.4.0

Builds on v0.3 without changing any v0.3 number: `key_corr=0` reproduces the shipped
`results/results.jsonl.gz` bit-for-bit (tested).

**Added**
- `evaluate(..., key_corr=rho)`: keys share a rank-8 structure (`K = sqrt(1-rho) N + sqrt(rho) z B`),
  addressing the v0.3 limitation that trained keys are correlated. Extra random draws happen after
  all v0.3 draws, so `rho=0` is unchanged. `rho` must be in [0, 1).
- `examples/correlation_study.py` -> `STUDY_v04.md`: kernel x rule and the push/pull sweep for
  rho in {0, .25, .5, .75, .9} on fresh seeds.
- `tests/test_v04.py`: bit-for-bit regression against the shipped results, determinism, validation.

**Findings (see `STUDY_v04.md`; synthetic, zero-shot)**
- Correlated keys lower absolute recall for every kernel/rule (e.g. best `dpfp2` + push_pull 0.95 -> 0.61 at rho=0.9).
- The v0.3 ranking is stable in this setup: `dpfp2` >= `identity` > `relu` > `elu+1`, and `push_pull_dual`
  (pull 0.2) beats `delta_rule` and `outer_product` at every rho tested.
- The interior optimum of `pull` persists: best pull stays in 0.1-0.3 for both kernels, and pull=0 or
  pull=1 is worse at every rho. Neighbouring pulls (0.2 vs 0.3) differ by less than the noise at some rho,
  so only the interior location is a claim, not the exact value.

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
