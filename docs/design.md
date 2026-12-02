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

Empirically this often surfaces as higher sequence-memorization capacity or better associative recall under the same parameter budget.

## Adapter role of reimagined-spoon

`reimagined-spoon` is a tiny, dependency-free transformation package. In this repository the same spirit is captured by `GridAdapter`: it flattens nested axis dictionaries into the flat key-value format that most scoring harnesses and MCP tools expect, while preserving a stable string identity for each configuration.

## Safety

Always call `brute_genius_plan` first. The server refuses plans whose estimated cost exceeds the supplied `max_cost_usd` ceiling. Use `brute_genius_kill` as the emergency stop.
