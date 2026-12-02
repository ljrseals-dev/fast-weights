"""
Push-Pull Fast Weights
======================

Discrete design space and adapter for exhaustive search of
Fast Weight Programmer (slow) × Linear Transformer (fast) combinations.
"""

from .space import FastWeightAxis, ProgrammerAxis, DesignSpace
from .adapter import GridAdapter
from .objectives import sequence_memorization_capacity, validation_accuracy_proxy

__version__ = "0.1.0"
__all__ = [
    "FastWeightAxis",
    "ProgrammerAxis",
    "DesignSpace",
    "GridAdapter",
    "sequence_memorization_capacity",
    "validation_accuracy_proxy",
]
