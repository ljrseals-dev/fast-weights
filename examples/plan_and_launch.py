#!/usr/bin/env python3
"""
Example workflow: define a design space, estimate cost with Brute Genius,
then (if acceptable) launch the exhaustive search.

This script is intentionally self-contained. When the Brute Genius MCP server
is connected it will call the real tools; otherwise it falls back to a pure
Python enumeration so you can inspect the ranking locally.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from push_pull_fwp import DesignSpace, GridAdapter, sequence_memorization_capacity


def local_exhaustive_rank(space: DesignSpace, top_k: int = 10) -> List[Tuple[str, float, Dict]]:
    """Pure-Python fallback when Brute Genius is not available."""
    adapter = GridAdapter(space)
    scored = []
    for key, flat in adapter.materialize():
        score = sequence_memorization_capacity(flat)
        scored.append((key, score, flat))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def main() -> None:
    # 1. Define a modest search space (full defaults are larger)
    space = DesignSpace(
        fast=DesignSpace().fast,  # keep defaults or shrink for demos
        programmer=DesignSpace().programmer,
    )

    print(f"Design space size: {space.size():,} combinations")
    print("Axes:")
    print(json.dumps(space.to_brute_genius_space()["axes"], indent=2))

    # 2. In a real MCP session you would call:
    #    plan = brute_genius_plan(
    #        space=space.to_brute_genius_space(),
    #        objective="sequence_memorization_capacity",
    #        max_cost_usd=5.0,
    #    )
    #    if plan.accepted:
    #        job = brute_genius_launch(plan_id=plan.id)
    #        ...

    # 3. Local ranking for inspection
    print("\nTop-10 configurations by sequence_memorization_capacity proxy:\n")
    for rank, (key, score, flat) in enumerate(local_exhaustive_rank(space), 1):
        print(f"{rank:2d}. score={score:7.2f}  {key}")


if __name__ == "__main__":
    main()
