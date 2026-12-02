# Push-Pull Fast Weights

**Bridging the 1991 Fast Weight Programmer with modern Linear Transformers via exhaustive combinatorial search.**

This repository formalizes a joint design space over:

1. **Fast-weight (programmed) axis** — architectural choices of a linear Transformer / Fast Weight matrix
2. **Slow-programmer (push) axis** — the update rule that writes into those fast weights

The goal is to *force-search* the Cartesian product of these discrete choices using **Brute Genius** (exhaustive MCP combinatorial search) and a thin adapter layer inspired by `reimagined-spoon`.

---

## 🧠 The Technical Core: Fast Weights are Linear Transformers

The 1991 Fast Weight Programmer (FWP) is the direct ancestor of the linear Transformer. A *slow* network learns to program the *fast* weights of a fast network through additive outer products of two activation vectors. In modern terminology these vectors are the **key** and **value**; the input **query** is multiplied by this dynamically changing fast-weight matrix.

This additive outer-product update is mathematically equivalent to a Transformer with linearized self-attention (an “unnormalised linear Transformer”). Standard softmax Transformers combine the same principle with a softmax normalization. The key insight is that the fast-weight matrix *is* the attention state; the Transformer’s “context-dependent weight vectors” are exactly the programmed fast weights of the 1991 formulation.

**Canonical reference**  
Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber.  
*Linear Transformers Are Secretly Fast Weight Programmers.*  
ICML 2021. https://arxiv.org/abs/2102.11174

---

## 🔧 The Tools for the Search

### Brute Genius
An MCP server that performs **exhaustive** combinatorial search. Given a discrete space it enumerates the full Cartesian product, scores every combination against an objective, and returns a ranked list — it does **not** sample or prune.

Lifecycle:
- `brute_genius_plan` — cost estimate before execution
- `brute_genius_launch` — sharded execution across accelerators
- `brute_genius_status` / `brute_genius_results` / `brute_genius_kill`

Source: https://github.com/ljrseals-dev/redesigned-fiesta

### reimagined-spoon
A very small PyPI utility package (v0.4.1). In this design it serves as a lightweight transformation / binding layer — a mapping between the discrete “weight / transformer” parameter grid and the scoring harness that Brute Genius expects.

```bash
pip install reimagined-spoon==0.4.1
```

---

## 🔄 The “Push-Pull” Design Paradigm

In neural design, “push-pull” typically refers to paired, complementary pathways: a push kernel and a pull kernel whose effects are combined (often subtractively) to create a more robust representation.

In the FWP / Transformer context this maps naturally onto the slow (programmer) ↔ fast (programmed) loop:

- the **slow** network *pushes* updates into the fast weights
- the **fast** network’s output *pulls* the representation toward task-relevant features

A push-pull search therefore means optimizing **both** sides of this loop simultaneously — not just the Transformer weights, but the mechanism that programs them.

---

## 🎯 Concrete Search Formulation

Define a discrete Cartesian space with two axes:

### 1. Fast-weight (Transformer) axis
Architectural choices such as:
- `d_model`
- number of linear-attention heads
- key / value dimension
- normalization on / off
- kernel function (elwise, elu+1, etc.)

### 2. Slow-programmer (Push-Pull) axis
The update rule for the fast weights, for example:
- `outer_product` (the classic 1991 rule)
- `delta_rule`
- `gated_outer_product`
- `push_pull_dual` (two complementary programming signals)

**Workflow**

```text
brute_genius_plan(space, objective, max_cost_usd)
→ if cost acceptable →
brute_genius_launch(...)
→ ranked list of (fast_config, programmer_rule, score)
```

**What “optimal” means**  
The winning combination is the one that best resolves the push-pull tension: the slow programmer must be expressive enough to write useful fast weights, yet the fast-weight update must remain stable and efficient. Because the design space is discrete and non-convex, exhaustive enumeration guarantees the global optimum *within the defined grid*.

---

## Repository Layout

```
push-pull-fast-weights/
├── README.md                 # this file
├── LICENSE
├── pyproject.toml
├── src/
│   └── push_pull_fwp/
│       ├── __init__.py
│       ├── space.py          # discrete axes definition
│       ├── adapter.py        # reimagined-spoon style binding layer
│       └── objectives.py     # scoring functions
├── examples/
│   └── plan_and_launch.py    # example Brute Genius workflow
├── docs/
│   └── design.md             # extended design notes
└── tests/
    └── test_space.py
```

---

## Quick Start

```bash
# clone / unzip
cd push-pull-fast-weights
pip install -e .

# define a tiny space and plan a search (requires Brute Genius MCP)
python examples/plan_and_launch.py
```

---

## Citation

If you use this design framing, please also cite the original 1991 FWP and the 2021 equivalence paper.

```
@techreport{schmidhuber1991fwp,
  author = {J{\"u}rgen Schmidhuber},
  title  = {Learning to Control Fast-Weight Memories: An Alternative to Recurrent Nets},
  institution = {Institut f{\"u}r Informatik, Technische Universit{\"a}t M{\"u}nchen},
  number = {FKI-147-91},
  year   = {1991}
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

MIT — see [LICENSE](LICENSE).
