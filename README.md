# Push-Pull Fast Weights

**Bridging the 1991 Fast Weight Programmer with modern Linear Transformers via exhaustive combinatorial search.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository formalizes a joint design space over:

1. **Fast-weight (programmed) axis** — architectural choices of a linear Transformer / Fast Weight matrix  
2. **Slow-programmer (push) axis** — the update rule that writes into those fast weights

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

## 🔄 The Push-Pull Design Paradigm

“Push-pull” refers to paired complementary pathways. In the FWP / Transformer setting:

- the **slow** network *pushes* updates into the fast weights  
- the **fast** network’s output *pulls* the representation toward task-relevant features

A push-pull search therefore optimises **both** sides of the loop simultaneously.

---

## 🚀 Quick Start

```bash
# from the unzipped repo
pip install -e ".[dev]"

# pure-Python ranking demo (no external services required)
python examples/plan_and_launch.py

# core Fast-Weight / Linear-Attention primitives
python examples/demo_fast_weights.py

# run tests
pytest -q
```

---

## 📦 What is inside

```
src/push_pull_fwp/
├── fast_weights.py   # FastWeightMatrix, LinearAttentionHead, MultiHeadLinearAttention
├── space.py          # FastWeightAxis × ProgrammerAxis Cartesian product
├── adapter.py        # GridAdapter (reimagined-spoon style)
└── objectives.py     # analytic capacity + empirical associative-recall scores
```

### Supported update rules
| Rule                  | Description                                      |
|-----------------------|--------------------------------------------------|
| `outer_product`       | Classic 1991 additive outer product              |
| `delta_rule`          | Residual correction (Schlag et al.)              |
| `gated_outer_product` | Gated write                                      |
| `push_pull_dual`      | Complementary push (+) and pull (−) signals      |

### Supported feature maps (kernels)
`identity`, `elwise`, `elu+1`, `relu`

---

## 🎯 Concrete Search Formulation

```python
from push_pull_fwp import DesignSpace, GridAdapter, composite_objective

space = DesignSpace()                    # full grid
# or space = DesignSpace().shrink()      # small demo grid

adapter = GridAdapter(space)
for key, config in adapter.materialize():
    score = composite_objective(config)
    ...
```

Hand the same space to Brute Genius:

```python
plan = brute_genius_plan(
    space=space.to_brute_genius_space(),
    objective="composite_objective",
    max_cost_usd=5.0,
)
```

---

## 📊 Local Ranking Example

Running `examples/plan_and_launch.py` on the shrunk space typically surfaces configurations that combine:

- `delta_rule` or `push_pull_dual` update  
- moderate head count + sufficient `kv_dim`  
- normalisation enabled  

as the highest-scoring points — exactly the region the analytic capacity arguments and empirical recall tests predict.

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
