"""
Push-Pull Fast Weights
======================

Discrete design space, Fast-Weight / Linear-Attention primitives,
and adapter for exhaustive search of programmer × programmed combinations.
"""

from .space import FastWeightAxis, ProgrammerAxis, DesignSpace
from .adapter import GridAdapter
from .objectives import (
    sequence_memorization_capacity,
    associative_recall_score,
    composite_objective,
)
from .fast_weights import (
    FastWeightMatrix,
    LinearAttentionHead,
    MultiHeadLinearAttention,
    apply_kernel,
)

__version__ = "0.2.0"
__all__ = [
    "FastWeightAxis",
    "ProgrammerAxis",
    "DesignSpace",
    "GridAdapter",
    "sequence_memorization_capacity",
    "associative_recall_score",
    "composite_objective",
    "FastWeightMatrix",
    "LinearAttentionHead",
    "MultiHeadLinearAttention",
    "apply_kernel",
]
