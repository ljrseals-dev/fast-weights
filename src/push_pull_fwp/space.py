"""
Discrete Cartesian product of Fast-Weight (Transformer) and
Slow-Programmer (Push-Pull) axes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, Iterator, List, Sequence, Tuple


@dataclass(frozen=True)
class FastWeightAxis:
    """Architectural choices for the programmed (fast) network / linear attention."""

    d_model: Sequence[int] = (64, 128, 256)
    n_heads: Sequence[int] = (1, 2, 4, 8)
    kv_dim: Sequence[int] = (16, 32, 64)  # key/value dimension per head
    normalize: Sequence[bool] = (True, False)
    kernel: Sequence[str] = ("elwise", "elu+1", "identity")

    def points(self) -> List[Dict[str, Any]]:
        keys = ["d_model", "n_heads", "kv_dim", "normalize", "kernel"]
        values = [self.d_model, self.n_heads, self.kv_dim, self.normalize, self.kernel]
        return [dict(zip(keys, combo)) for combo in product(*values)]


@dataclass(frozen=True)
class ProgrammerAxis:
    """Update rules that the slow network uses to write into fast weights."""

    update_rule: Sequence[str] = (
        "outer_product",      # classic 1991 additive outer product
        "delta_rule",         # Schlag et al. correction
        "gated_outer_product",
        "push_pull_dual",     # two complementary programming signals
    )
    learning_rate_schedule: Sequence[str] = ("constant", "learned", "annealed")

    def points(self) -> List[Dict[str, Any]]:
        keys = ["update_rule", "learning_rate_schedule"]
        values = [self.update_rule, self.learning_rate_schedule]
        return [dict(zip(keys, combo)) for combo in product(*values)]


@dataclass
class DesignSpace:
    """Full Cartesian product ready for Brute Genius."""

    fast: FastWeightAxis = field(default_factory=FastWeightAxis)
    programmer: ProgrammerAxis = field(default_factory=ProgrammerAxis)

    def enumerate(self) -> Iterator[Dict[str, Any]]:
        """Yield every (fast_config, programmer_config) pair."""
        for f in self.fast.points():
            for p in self.programmer.points():
                yield {"fast": f, "programmer": p}

    def size(self) -> int:
        return len(self.fast.points()) * len(self.programmer.points())

    def to_brute_genius_space(self) -> Dict[str, Any]:
        """
        Convert to the discrete space format expected by brute_genius_plan.
        Axes are named so the ranking can be inspected later.
        """
        return {
            "axes": {
                "fast.d_model": list(self.fast.d_model),
                "fast.n_heads": list(self.fast.n_heads),
                "fast.kv_dim": list(self.fast.kv_dim),
                "fast.normalize": list(self.fast.normalize),
                "fast.kernel": list(self.fast.kernel),
                "programmer.update_rule": list(self.programmer.update_rule),
                "programmer.learning_rate_schedule": list(self.programmer.learning_rate_schedule),
            },
            "size": self.size(),
        }
