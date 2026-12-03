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
    evaluate,
    cost,
    Metrics,
)
from . import analysis
from .model import CompiledModel
from .compiler import compile_rule, CompiledRule, CompileError, BUILTIN_RULES
from .fast_weights import (
    FastWeightMatrix,
    LinearAttentionHead,
    MultiHeadLinearAttention,
    apply_kernel,
    phi_dim,
    canonical_rule,
)

__version__ = "0.6.0"
__all__ = [
    "FastWeightAxis",
    "ProgrammerAxis",
    "DesignSpace",
    "GridAdapter",
    "sequence_memorization_capacity",
    "associative_recall_score",
    "composite_objective",
    "evaluate",
    "cost",
    "Metrics",
    "analysis",
    "phi_dim",
    "FastWeightMatrix",
    "LinearAttentionHead",
    "MultiHeadLinearAttention",
    "apply_kernel",
    "canonical_rule",
    "compile_rule",
    "CompiledRule",
    "CompileError",
    "BUILTIN_RULES",
    "CompiledModel",
]
