"""
Discrete Cartesian product of Fast-Weight (Transformer) and
Slow-Programmer (Push-Pull) axes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, Iterator, List, Sequence


@dataclass(frozen=True)
class FastWeightAxis:
    """Architectural choices for the programmed (fast) network / linear attention."""

    d_model: Sequence[int] = (64, 128, 256, 512)
    n_heads: Sequence[int] = (1, 2, 4, 8)
    kv_dim: Sequence[int] = (16, 32, 64, 128)
    normalize: Sequence[bool] = (True, False)
    kernel: Sequence[str] = ("identity", "elu+1", "relu", "dpfp2")

    def points(self) -> List[Dict[str, Any]]:
        keys = ["d_model", "n_heads", "kv_dim", "normalize", "kernel"]
        values = [self.d_model, self.n_heads, self.kv_dim, self.normalize, self.kernel]
        return [dict(zip(keys, combo)) for combo in product(*values)]


@dataclass(frozen=True)
class ProgrammerAxis:
    """Update rules that the slow network uses to write into fast weights."""

    update_rule: Sequence[str] = (
        "outer_product",
        "delta_rule",
        "gated_outer_product",
        "push_pull_dual",
    )
    # "learned" needs gradient training; the synthetic benchmark cannot evaluate it.
    learning_rate_schedule: Sequence[str] = ("constant", "annealed")
    write_mode: Sequence[str] = ("online", "batched")
    # pull strength of push_pull_dual: 0 = outer product, 1 = delta rule.  Only the
    # dual rule reads it, so widen it (e.g. (0.1, 0.25, 0.5)) with care: every value
    # multiplies the grid for ALL rules.  Default keeps the grid at 8,192 points.
    pull: Sequence[float] = (0.5,)

    def points(self) -> List[Dict[str, Any]]:
        keys = ["update_rule", "learning_rate_schedule", "write_mode", "pull"]
        values = [self.update_rule, self.learning_rate_schedule, self.write_mode, self.pull]
        return [dict(zip(keys, combo)) for combo in product(*values)]


@dataclass
class DesignSpace:
    """Full Cartesian product ready for Brute Genius."""

    fast: FastWeightAxis = field(default_factory=FastWeightAxis)
    programmer: ProgrammerAxis = field(default_factory=ProgrammerAxis)

    def enumerate(self) -> Iterator[Dict[str, Any]]:
        for f in self.fast.points():
            for p in self.programmer.points():
                yield {"fast": f, "programmer": p}

    def size(self) -> int:
        return len(self.fast.points()) * len(self.programmer.points())

    def to_brute_genius_space(self) -> Dict[str, Any]:
        return {
            "axes": {
                "fast.d_model": list(self.fast.d_model),
                "fast.n_heads": list(self.fast.n_heads),
                "fast.kv_dim": list(self.fast.kv_dim),
                "fast.normalize": list(self.fast.normalize),
                "fast.kernel": list(self.fast.kernel),
                "programmer.update_rule": list(self.programmer.update_rule),
                "programmer.learning_rate_schedule": list(self.programmer.learning_rate_schedule),
                "programmer.write_mode": list(self.programmer.write_mode),
                "programmer.pull": list(self.programmer.pull),
            },
            "size": self.size(),
        }

    def shrink(self, max_combos: int = 200) -> "DesignSpace":
        """Return a smaller space useful for local demos / CI."""
        return DesignSpace(
            fast=FastWeightAxis(
                d_model=(64, 128),
                n_heads=(2, 4),
                kv_dim=(16, 32),
                normalize=(True, False),
                kernel=("identity", "dpfp2"),
            ),
            programmer=ProgrammerAxis(
                update_rule=("outer_product", "delta_rule", "push_pull_dual"),
                learning_rate_schedule=("constant", "annealed"),
                write_mode=("online",),
                pull=(0.25, 0.5),
            ),
        )
