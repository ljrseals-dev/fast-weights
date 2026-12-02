"""
Example objective functions for ranking (fast, programmer) combinations.

These are *proxies* intended for rapid iteration. Replace with real training /
evaluation loops when connecting to Brute Genius on accelerators.
"""

from __future__ import annotations

from typing import Any, Dict


def sequence_memorization_capacity(config: Dict[str, Any]) -> float:
    """
    Crude proxy for how well a linear-attention / fast-weight configuration
    can store key-value associations.

    Higher is better. Inspired by capacity analyses in Schlag et al. 2021.
    """
    d_model = config.get("fast.d_model", 64)
    n_heads = config.get("fast.n_heads", 1)
    kv_dim = config.get("fast.kv_dim", 16)
    normalize = config.get("fast.normalize", True)
    rule = config.get("programmer.update_rule", "outer_product")

    # base capacity scales with effective rank of the fast-weight matrix
    capacity = float(n_heads * kv_dim)

    # normalization helps stability but can reduce effective capacity slightly
    if normalize:
        capacity *= 0.95

    # delta_rule and push_pull_dual are known to improve associative recall
    if rule == "delta_rule":
        capacity *= 1.15
    elif rule == "push_pull_dual":
        capacity *= 1.25
    elif rule == "gated_outer_product":
        capacity *= 1.10

    # larger models have more headroom
    capacity *= (d_model / 64.0) ** 0.5

    return capacity


def validation_accuracy_proxy(config: Dict[str, Any]) -> float:
    """
    Extremely rough stand-in for downstream task accuracy.
    Used only for smoke-testing the ranking pipeline.
    """
    cap = sequence_memorization_capacity(config)
    # squash into [0, 1] range for convenience
    return min(1.0, cap / 200.0)
