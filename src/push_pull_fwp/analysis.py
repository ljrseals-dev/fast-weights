"""Pareto + main-effect analysis for exhaustive-search results."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

#: (metric, +1 maximise / -1 minimise)
DEFAULT_OBJECTIVES: Tuple[Tuple[str, int], ...] = (
    ("recall_auc", +1), ("recent_acc", +1), ("state", -1), ("params", -1),
)


def pareto_front(rows: Sequence[Dict[str, Any]],
                 objectives: Sequence[Tuple[str, int]] = DEFAULT_OBJECTIVES) -> List[Dict[str, Any]]:
    """Non-dominated rows (O(n^2) with a sort-based early exit; fine for ~10^4)."""
    M = np.array([[sgn * r[m] for m, sgn in objectives] for r in rows], dtype=float)
    order = np.lexsort(tuple(-M[:, j] for j in range(M.shape[1] - 1, -1, -1)))
    front: List[int] = []
    for i in order:
        dominated = False
        for j in front:
            if np.all(M[j] >= M[i]) and np.any(M[j] > M[i]):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return [rows[i] for i in front]


def main_effects(rows: Sequence[Dict[str, Any]], axes: Iterable[str],
                 metric: str = "recall_auc") -> Dict[str, Dict[Any, Tuple[float, int]]]:
    """Mean metric per level of each axis (marginalising over all others)."""
    out: Dict[str, Dict[Any, Tuple[float, int]]] = {}
    for ax in axes:
        buckets: Dict[Any, List[float]] = defaultdict(list)
        for r in rows:
            buckets[r[ax]].append(r[metric])
        out[ax] = {k: (float(np.mean(v)), len(v)) for k, v in buckets.items()}
    return out


def interaction(rows: Sequence[Dict[str, Any]], a: str, b: str, metric: str = "recall_auc"):
    cells: Dict[Tuple[Any, Any], List[float]] = defaultdict(list)
    for r in rows:
        cells[(r[a], r[b])].append(r[metric])
    return {k: float(np.mean(v)) for k, v in cells.items()}


def inert_axes(rows: Sequence[Dict[str, Any]], axes: Iterable[str], metric: str = "recall_auc",
               tol: float = 1e-3) -> List[str]:
    """Axes whose levels change the mean metric by less than ``tol``."""
    me = main_effects(rows, axes, metric)
    return [ax for ax, lv in me.items() if max(v[0] for v in lv.values()) - min(v[0] for v in lv.values()) < tol]
