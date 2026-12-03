"""
Objective functions for ranking (fast, programmer) combinations.

v0.3: scores are MEASURED by ``bench.evaluate``; nothing is hard-coded to favour
a rule.  Prefer ``evaluate`` (a metric vector) plus ``analysis.pareto_front`` over
a single scalar; ``composite_objective`` is kept only as a convenience.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .bench import Metrics, evaluate, cost  # re-exported
from .fast_weights import phi_dim

__all__ = ["evaluate", "cost", "Metrics", "sequence_memorization_capacity",
           "associative_recall_score", "composite_objective"]


def sequence_memorization_capacity(config: Dict[str, Any]) -> float:
    """Rule-independent UPPER BOUND on stored pairs (random keys).

    (v0.2 multiplied this by hand-set per-rule factors 1.0/1.18/1.12/1.28, which
    decided the ranking before any experiment ran; those are gone.)

    A linear associative memory cannot separate more than ~dim(phi) random keys
    per head, and heads add up.  For the identity kernel the keys span at most
    d_model directions, so the bound is also capped by d_model; non-linear
    kernels (relu, elu+1, dpfp2) lift keys to a higher-rank space and are not.
    """
    d_model = int(config.get("fast.d_model", 64))
    n_heads = int(config.get("fast.n_heads", 1))
    kv_dim = int(config.get("fast.kv_dim", 16))
    kernel = str(config.get("fast.kernel", "elu+1"))
    bound = float(n_heads * phi_dim(kernel, kv_dim))
    return min(bound, float(d_model)) if kernel == "identity" else bound


def associative_recall_score(
    config: Dict[str, Any],
    n_pairs: int = 32,
    key_dim: Optional[int] = None,
    value_dim: Optional[int] = None,   # kept for API compatibility; ignored
    noise: float = 0.05,
    seed: int = 0,
) -> float:
    """Top-1 identification accuracy with ``n_pairs`` stored (chance = 1/n_pairs). In [0, 1]."""
    cfg = dict(config)
    if key_dim is not None:
        cfg["fast.kv_dim"] = key_dim
    m = evaluate(cfg, seeds=(seed,), noise=noise, loads=(n_pairs,), recent_n=-1)
    return m.recall_acc[n_pairs]


def composite_objective(config: Dict[str, Any]) -> float:
    """Convenience scalar: mean of recall-AUC and recent-window accuracy. In [0, 1].

    Collapsing to one number hides the recall/recency trade-off; use ``evaluate``.
    """
    m = evaluate(config)
    return float(0.5 * m.recall_auc + 0.5 * m.recent_acc)
