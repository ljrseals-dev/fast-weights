"""
Objective functions for ranking (fast, programmer) combinations.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .fast_weights import FastWeightMatrix, KernelName


def sequence_memorization_capacity(config: Dict[str, Any]) -> float:
    """Analytic proxy for associative capacity. Higher is better."""
    d_model = int(config.get("fast.d_model", 64))
    n_heads = int(config.get("fast.n_heads", 1))
    kv_dim = int(config.get("fast.kv_dim", 16))
    normalize = bool(config.get("fast.normalize", True))
    rule = str(config.get("programmer.update_rule", "outer_product"))

    capacity = float(n_heads * kv_dim)
    if normalize:
        capacity *= 0.95

    multipliers = {
        "outer_product": 1.00,
        "delta_rule": 1.18,
        "gated_outer_product": 1.12,
        "push_pull_dual": 1.28,
    }
    capacity *= multipliers.get(rule, 1.0)
    capacity *= (d_model / 64.0) ** 0.5
    return capacity


def associative_recall_score(
    config: Dict[str, Any],
    n_pairs: int = 32,
    key_dim: Optional[int] = None,
    value_dim: Optional[int] = None,
    noise: float = 0.05,
    seed: int = 0,
) -> float:
    """
    Synthetic associative-recall benchmark that actually runs FastWeightMatrix.
    Returns score in [0, 1].
    """
    rng = np.random.default_rng(seed)
    d_key = key_dim or int(config.get("fast.kv_dim", 32))
    d_val = value_dim or d_key
    normalize = bool(config.get("fast.normalize", True))
    kernel: KernelName = config.get("fast.kernel", "elu+1")  # type: ignore
    rule = str(config.get("programmer.update_rule", "outer_product"))

    fw = FastWeightMatrix(d_key, d_val, normalize=normalize, kernel=kernel)
    keys = rng.standard_normal((n_pairs, d_key))
    values = rng.standard_normal((n_pairs, d_val))

    for i in range(n_pairs):
        if rule == "push_pull_dual":
            k_neg = keys[i] + rng.normal(0, 0.1, size=d_key)
            v_neg = values[i] * 0.3
            fw.update(keys[i], values[i], rule=rule, key_neg=k_neg, value_neg=v_neg)
        else:
            fw.update(keys[i], values[i], rule=rule)

    sims = []
    for i in range(n_pairs):
        q = keys[i] + rng.normal(0, noise, size=d_key)
        retrieved = fw.read(q)
        num = np.dot(retrieved, values[i])
        den = np.linalg.norm(retrieved) * np.linalg.norm(values[i]) + 1e-8
        sims.append(num / den)
    return float(np.mean(sims))


def composite_objective(config: Dict[str, Any]) -> float:
    """Balanced objective: analytic capacity + empirical recall."""
    cap = sequence_memorization_capacity(config)
    recall = associative_recall_score(config, n_pairs=24, seed=42)
    cap_norm = min(1.0, cap / 250.0)
    return 0.4 * cap_norm + 0.6 * recall
