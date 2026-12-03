# Extended Design Notes

## Why exhaustive search?

The Fast-Weight Programmer ↔ Linear Transformer correspondence is elegant, but the practical design space is discrete and non-convex:

- choice of update rule (outer product vs. delta vs. gated vs. dual)
- presence / absence of normalization
- kernel used to linearise attention
- relative dimensions of key/value vs. model width

Gradient-based hyper-parameter search can become trapped in local optima or simply never evaluate an important corner of the grid. Brute Genius guarantees that every combination inside the declared Cartesian product is scored.

## Push-Pull as the objective

“Optimal” is defined as the configuration that best balances:

- **Push** — the slow programmer’s ability to write useful, non-interfering updates into the fast-weight matrix
- **Pull** — the fast network’s ability to read those weights and produce task-relevant representations

Measured (RESULTS.md): the "write" and "erase" terms (formerly "push" and "pull") are the two parts of `W += beta (v - erase * W f) f^T`.
erase=0 is the 1991 outer product, erase=1 is the delta rule. The best erase depends on the kernel: with the
non-negative `dpfp2` feature map a small pull (~0.2) beats both endpoints by a wide margin; with the signed
`identity` kernel the outer product is already near-optimal and a large pull hurts under overload.

## Adapter role of reimagined-spoon

`reimagined-spoon` is a tiny, dependency-free transformation package. In this repository the same spirit is captured by `GridAdapter`: it flattens nested axis dictionaries into the flat key-value format that most scoring harnesses and MCP tools expect, while preserving a stable string identity for each configuration.

## Safety

Scores are produced by `push_pull_fwp.bench.evaluate` (random-key associative recall, zero-shot). Treat
rankings as properties of the memory mechanism, not of trained language models.

Always call `brute_genius_plan` first. The server refuses plans whose estimated cost exceeds the supplied `max_cost_usd` ceiling. Use `brute_genius_kill` as the emergency stop.
