# Write-Erase Fast Weights

**Bridging the 1991 Fast Weight Programmer with modern Linear Transformers via exhaustive combinatorial search.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository formalizes a joint design space over:

1. **Fast-weight (programmed) axis** — architectural choices of a linear Transformer / Fast Weight matrix  
2. **Slow-programmer (write/erase) axis** — the update rule that writes into those fast weights

The goal is to *force-search* the Cartesian product of these discrete choices using **Brute Genius** (exhaustive MCP combinatorial search) and a thin adapter layer inspired by `reimagined-spoon`.

---

## 🧠 Technical Core — Fast Weights ≡ Linear Transformers

The 1991 Fast Weight Programmer (FWP) is the direct ancestor of the linear Transformer. A *slow* network learns to program the *fast* weights of a fast network through additive outer products of two activation vectors. In modern terminology these vectors are the **key** and **value**; the input **query** is multiplied by this dynamically changing fast-weight matrix.

This additive outer-product update is mathematically equivalent to a Transformer with linearized self-attention (an “unnormalised linear Transformer”). Standard softmax Transformers combine the same principle with a softmax normalization. The key insight is that the **fast-weight matrix is the attention state**; the Transformer’s “context-dependent weight vectors” are exactly the programmed fast weights of the 1991 formulation.

**Canonical references**
- Jürgen Schmidhuber. *Learning to Control Fast-Weight Memories*. TR FKI-147-91, 1991.  
- Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. *Linear Transformers Are Secretly Fast Weight Programmers*. ICML 2021. https://arxiv.org/abs/2102.11174

---

## 🔧 Tools for the Search

### Brute Genius
MCP server that performs **exhaustive** combinatorial search. Given a discrete space it enumerates the full Cartesian product, scores every combination against an objective, and returns a ranked list — it does **not** sample or prune.

- `brute_genius_plan` → cost estimate  
- `brute_genius_launch` → sharded execution  
- Source: https://github.com/ljrseals-dev/redesigned-fiesta

### reimagined-spoon spirit
A tiny transformation / binding layer. In this repo the same role is played by `GridAdapter`: it flattens the nested design axes into the flat key-value format expected by scoring harnesses and MCP tools.

---

## 🔄 The Write-Erase Design Paradigm

One update rule contains both movements (v0.5 names: **write** = formerly "push", **erase** = formerly "pull"; the old names still work everywhere). With `f = φ(k)` (L2-normalised) and learning rate β:

```
W ← W + β · ( v  −  erase · W f ) fᵀ
        write ↑     erase ↑
```

`erase = 0` is the 1991 outer-product programmer, `erase = 1` is the delta rule of Schlag et al.,
and everything between is a genuine write-erase dual. The slow network *writes* the new value in; the
fast memory *erases* the fraction of the old content at that address that you choose.

---

## 🚀 Quick Start

```bash
pip install -e ".[dev]"

python examples/demo_fast_weights.py       # primitives + the write/erase family
python examples/plan_and_launch.py         # small ranking demo

# the real thing: score the full 8,192-point grid (resumable; ~20 min on one CPU core)
python examples/exhaustive_search.py --out results.jsonl
python examples/refine_and_report.py results.jsonl --out RESULTS.md

pytest -q                                  # 61 test cases
```

The scored grid ships in `results/results.jsonl.gz`; the full write-up is `RESULTS.md`.
v0.5 adds a rule **compiler** (see below); v0.4 added a correlated-keys study (`python examples/correlation_study.py`, write-up in `STUDY_v04.md`).

---

## 🛠 Rule compiler (v0.5)

Update rules can be written as a few lines of source, compiled, inspected and scored. The lines run in
**source order** and are never reordered. Rules are *not* executed as Python: only `+ - *`, `read(M, V)`
and `outer(V, V)` exist, so a rule cannot touch files or the network.

```python
from push_pull_fwp import compile_rule, evaluate
rule = compile_rule("err = v - erase * read(W, f)\nW = decay * W + beta * outer(err, f)")
print(rule.dump())                       # ordered three-address IR with types (S/V/M) and source lines
evaluate(cfg, program=rule, erase=0.2)   # score it (write_mode must be 'online')
```

Type errors, undefined names, assigning to inputs, or never assigning `W` raise `CompileError` with the
line number. Built-in rules are available as `BUILTIN_RULES` and are tested to match the reference
implementation. Try `python examples/compile_rule.py`.

---

## ⚖️ Compiler + weights (v0.6)

`CompiledModel` bundles a compiled rule with its **weights**: the slow projections `P`, `Vp` and the
programmed fast-weight memory `W`. Write pairs, identify noisy queries, save and reload as one `.npz`.

```python
from push_pull_fwp import CompiledModel
m = CompiledModel.from_seed(cfg, seed=0, erase=0.2)      # or pass your own compiled rule
m.write(keys, values); m.identify(noisy_queries)
m.save("weights/my_model.npz"); m2 = CompiledModel.load("weights/my_model.npz")
```

`weights/write_erase_dpfp2.npz` is a ready-made example (128 pairs stored, ~0.99 identification accuracy
on noisy queries). Loading uses `allow_pickle=False`, re-compiles the rule from its source (only the
whitelisted operations exist) and validates shapes and finiteness. These are random-projection slow
weights plus programmed fast weights: nothing is trained. Run `python examples/compiled_model.py`.

---

## 📦 What is inside

```
src/push_pull_fwp/
├── fast_weights.py   # kernels (identity, elu+1, relu, dpfp2), FastWeightMatrix, linear-attention heads
├── space.py          # FastWeightAxis × ProgrammerAxis Cartesian product (8,192 points by default)
├── bench.py          # vectorised associative-recall benchmark; every axis has a mechanism
├── model.py          # v0.6: CompiledModel = compiled rule + weights, save/load .npz
├── compiler.py       # v0.5: update-rule compiler (source order -> typed IR -> interpreter)
├── objectives.py     # evaluate(), composite_objective() (convenience), capacity upper bound
├── analysis.py       # Pareto front, main effects, interactions, inert-axis detector
└── adapter.py        # GridAdapter (reimagined-spoon style flattening / stable ids)
```

### Update rules
| Rule                  | Update                                   |
|-----------------------|------------------------------------------|
| `outer_product`       | `W += β v fᵀ`  (1991 FWP)                |
| `delta_rule`          | `W += β (v − W f) fᵀ`  (Schlag et al.)   |
| `gated_outer_product` | `W = decay·W + β v fᵀ`  (forgetting)     |
| `write_erase` (legacy `push_pull_dual`) | `W += β (v − erase·W f) fᵀ` |

### Feature maps
`identity` (true identity), `elu+1`, `relu`, `dpfp2` (4× wider, parameter-free), plus legacy `elwise`.

---

## 📊 Measured findings (details and tables in `RESULTS.md`)

*These were measured under the v0.3 names; read `pull` as `erase` and `push_pull_dual` as `write_erase`.*

Random-key associative recall, zero-shot, 8,192 configurations × 4 seeds, then re-scored on fresh seeds
at 8× heavier load where the coarse benchmark saturates.

1. **No rule wins on average.** `outer_product` has the best mean recall-AUC (0.52), `gated_outer_product`
   by far the best recent-window accuracy (0.78 vs ≤0.39): a clean recall/recency trade-off.
2. **Normalisation is what makes delta-style rules work.** Unnormalised, `delta_rule` and
   `push_pull_dual` collapse (0.03 / 0.05); normalised they are the best two (0.59 / 0.63) on average.
3. **The best pull is kernel-dependent.** With `dpfp2` (kv_dim=128 → 512-wide feature map, 256–1024 stored pairs) recall-AUC is
   0.39 at pull=0, **0.87 at pull≈0.2**, 0.69 at pull=1: an interior optimum beats both endpoints
   (fresh seeds, s.e. ≈ 0.01). With the signed `identity` kernel the best pull is ≤0.1 (0.98) and large pulls hurt (0.75 at pull=1).
4. **Heavy-load winner:** one wide head + `dpfp2` + `push_pull_dual` (state 65,536). At equal d_model=128 and equal
   state (32,768), 2 heads × kv 64 beat 8 heads × kv 32 (0.68 vs 0.60 heavy-load AUC).
5. **Under a tiny state budget** (≤ 4,096) plain `identity` + `outer_product` is hard to beat.
6. `elu+1` is near chance on random keys (recall-AUC 0.09). Do not generalise this to trained models.

### Claims in v0.2 that did not survive measurement
- "`delta_rule` or `push_pull_dual` + moderate head count are the highest-scoring points": the v0.2
  ranking came from hand-set multipliers (1.18 / 1.28) in the capacity term, and four of the eight axes
  did not affect the empirical score at all. Both are fixed; see `CHANGELOG.md`.

### Limitations
- Synthetic keys and values; no training (v0.4 adds correlated keys via `key_corr`, still synthetic). Rankings describe the memory mechanism, not
  language-model quality. Trained keys are correlated and will reorder kernels.
- `learned` learning-rate schedules are not evaluable zero-shot and are not in the grid.
- Coarse loads (≤128 pairs) saturate for large configs; use the heavy-load refinement stage to rank them.
- Brute Genius integration is a data hand-off (`to_brute_genius_space`); it was not run here.

---

## Citation

```bibtex
@techreport{schmidhuber1991fwp,
  author      = {J{\"u}rgen Schmidhuber},
  title       = {Learning to Control Fast-Weight Memories: An Alternative to Recurrent Nets},
  institution = {Institut f{\"u}r Informatik, Technische Universit{\"a}t M{\"u}nchen},
  number      = {FKI-147-91},
  year        = {1991}
}

@inproceedings{schlag2021linear,
  title     = {Linear Transformers Are Secretly Fast Weight Programmers},
  author    = {Schlag, Imanol and Irie, Kazuki and Schmidhuber, J{\"u}rgen},
  booktitle = {ICML},
  year      = {2021}
}
```

---

## License

MIT
