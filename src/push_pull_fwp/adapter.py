"""
Lightweight binding layer between the discrete design grid and a scoring harness.
Mirrors the spirit of the tiny `reimagined-spoon` utility: pure transformation,
no heavy dependencies.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

from .space import DesignSpace


class GridAdapter:
    """
    Maps a DesignSpace into a flat list of configurations that Brute Genius
    (or any exhaustive enumerator) can score.

    The adapter is deliberately thin: it only flattens nested dicts and
    attaches a stable string key so results can be ranked and inspected.
    """

    def __init__(self, space: DesignSpace | None = None):
        self.space = space or DesignSpace()

    def flatten(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Turn nested {'fast': {...}, 'programmer': {...}} into a flat dict."""
        flat: Dict[str, Any] = {}
        for axis, values in config.items():
            for k, v in values.items():
                flat[f"{axis}.{k}"] = v
        return flat

    def key(self, config: Dict[str, Any]) -> str:
        """Stable, human-readable identifier for a configuration."""
        flat = self.flatten(config)
        parts = [f"{k}={v}" for k, v in sorted(flat.items())]
        return "|".join(parts)

    def materialize(self) -> List[Tuple[str, Dict[str, Any]]]:
        """Return [(key, flat_config), ...] for the entire Cartesian product."""
        return [
            (self.key(c), self.flatten(c))
            for c in self.space.enumerate()
        ]

    def bind_scorer(
        self,
        scorer: Callable[[Dict[str, Any]], float],
    ) -> Callable[[Dict[str, Any]], float]:
        """
        Wrap a user-supplied scoring function so it accepts either nested or
        flat configurations.
        """

        def _wrapped(cfg: Dict[str, Any]) -> float:
            # accept both styles
            if "fast" in cfg:
                return scorer(self.flatten(cfg))
            return scorer(cfg)

        return _wrapped
