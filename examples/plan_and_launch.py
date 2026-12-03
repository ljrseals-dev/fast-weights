#!/usr/bin/env python3
"""
Example workflow: define a design space, rank configurations locally,
and show how the same space would be handed to Brute Genius.
"""

from __future__ import annotations

import json
from typing import List, Tuple

from push_pull_fwp import (
    DesignSpace,
    GridAdapter,
    composite_objective,
    sequence_memorization_capacity,
    associative_recall_score,
)


def rank_space(space: DesignSpace, top_k: int = 12) -> List[Tuple[str, float, dict]]:
    adapter = GridAdapter(space)
    scored = []
    for key, flat in adapter.materialize():
        score = composite_objective(flat)
        scored.append((key, score, flat))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def main() -> None:
    space = DesignSpace().shrink()
    print(f"Design space size: {space.size():,} combinations")
    print("Axes:")
    print(json.dumps(space.to_brute_genius_space()["axes"], indent=2))
    print()

    print("Top configurations by composite_objective (mean of measured recall-AUC and recent-window accuracy).\nFor the real analysis use examples/exhaustive_search.py + examples/refine_and_report.py:\n")
    for rank, (key, score, flat) in enumerate(rank_space(space), 1):
        cap = sequence_memorization_capacity(flat)
        rec = associative_recall_score(flat, n_pairs=16, seed=0)
        print(f"{rank:2d}. score={score:.4f}  (cap={cap:6.1f}  recall={rec:.3f})")
        print(f"    {key}")
        print()

    print("--- Brute Genius integration sketch ---")
    print("plan = brute_genius_plan(")
    print("    space=space.to_brute_genius_space(),")
    print("    objective='composite_objective',")
    print("    max_cost_usd=5.0,")
    print(")")
    print("if plan.accepted:")
    print("    job = brute_genius_launch(plan_id=plan.id)")


if __name__ == "__main__":
    main()
