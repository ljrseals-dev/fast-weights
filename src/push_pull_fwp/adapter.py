"""
Lightweight binding layer between the discrete design grid and a scoring harness.
Mirrors the spirit of the tiny `reimagined-spoon` utility.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Tuple

from .space import DesignSpace


class GridAdapter:
    """Maps a DesignSpace into flat configurations for Brute Genius or local ranking."""

    def __init__(self, space: DesignSpace | None = None):
        self.space = space or DesignSpace()

    def flatten(self, config: Dict[str, Any]) -> Dict[str, Any]:
        flat: Dict[str, Any] = {}
        for axis, values in config.items():
            for k, v in values.items():
                flat[f"{axis}.{k}"] = v
        return flat

    def key(self, config: Dict[str, Any]) -> str:
        flat = self.flatten(config)
        parts = [f"{k}={v}" for k, v in sorted(flat.items())]
        return "|".join(parts)

    def materialize(self) -> List[Tuple[str, Dict[str, Any]]]:
        return [(self.key(c), self.flatten(c)) for c in self.space.enumerate()]

    def bind_scorer(self, scorer: Callable[[Dict[str, Any]], float]) -> Callable[[Dict[str, Any]], float]:
        def _wrapped(cfg: Dict[str, Any]) -> float:
            if "fast" in cfg:
                return scorer(self.flatten(cfg))
            return scorer(cfg)
        return _wrapped

    def to_jsonl(self, path: str) -> int:
        count = 0
        with open(path, "w", encoding="utf-8") as f:
            for key, flat in self.materialize():
                f.write(json.dumps({"id": key, **flat}) + "\n")
                count += 1
        return count
