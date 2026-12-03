"""Compiled model = compiled update rule + its WEIGHTS (v0.6).

A :class:`CompiledModel` bundles
  * the slow weights ``P`` (key projection) and ``Vp`` (value projection), shape (H, kv_dim, d_model),
  * the fast weights ``W`` (the programmed memory), shape (H, kv_dim, dim(phi)),
  * the compiled update rule (see ``compiler.py``) and its hyper-parameters,
and can write pairs, read/identify queries, and save/load everything as one ``.npz`` file.

Safety: files are loaded with ``allow_pickle=False`` (no code can ride inside), the rule is
re-compiled from its source on load (only the whitelisted operations exist), and shapes and
finiteness of the weights are validated.  Weights here are random-projection slow weights plus
the programmed fast weights; nothing is trained.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Union

import numpy as np

from .bench import DEFAULTS, _beta
from .compiler import BUILTIN_RULES, CompiledRule, compile_rule
from .fast_weights import apply_kernel, canonical_rule, l2_normalize, phi_dim

__all__ = ["CompiledModel", "FORMAT"]
FORMAT = "push_pull_fwp.model/1"


class CompiledModel:
    def __init__(self, config: Dict[str, Any], rule: CompiledRule, P: np.ndarray, Vp: np.ndarray,
                 *, erase: float = 0.5, decay: float = 0.95):
        c = {**DEFAULTS, **config}
        if c["programmer.write_mode"] != "online":
            raise ValueError("CompiledModel writes one pair at a time: write_mode must be 'online'")
        H, dh, dm = int(c["fast.n_heads"]), int(c["fast.kv_dim"]), int(c["fast.d_model"])
        if P.shape != (H, dh, dm) or Vp.shape != (H, dh, dm):
            raise ValueError(f"P and Vp must have shape {(H, dh, dm)}, got {P.shape} and {Vp.shape}")
        if not (np.isfinite(P).all() and np.isfinite(Vp).all()):
            raise ValueError("slow weights contain NaN/inf")
        self.config, self.rule = c, rule
        self.P, self.Vp = np.asarray(P, dtype=np.float64), np.asarray(Vp, dtype=np.float64)
        self.erase, self.decay = float(erase), float(decay)
        self.H, self.dh, self.dm = H, dh, dm
        self.W = np.zeros((H, dh, phi_dim(c["fast.kernel"], dh)))
        self.t = 0
        self._targets = np.zeros((0, H * dh))

    # ------------------------------------------------------------ construction
    @classmethod
    def from_seed(cls, config: Dict[str, Any], rule: Union[None, str, CompiledRule] = None, *,
                  seed: int = 0, erase: float = 0.5, decay: float = 0.95) -> "CompiledModel":
        """Draw the slow weights exactly as ``bench`` does (P then Vp from ``default_rng(seed)``)."""
        c = {**DEFAULTS, **config}
        H, dh, dm = int(c["fast.n_heads"]), int(c["fast.kv_dim"]), int(c["fast.d_model"])
        rng = np.random.default_rng(seed)
        P = rng.standard_normal((H, dh, dm)) / np.sqrt(dm)
        Vp = rng.standard_normal((H, dh, dm)) / np.sqrt(dm)
        if rule is None:
            name = canonical_rule(c["programmer.update_rule"])
            name = "write_erase" if name == "push_pull_dual" else name     # show the v0.5 name
            rule = compile_rule(BUILTIN_RULES[name], name)
        elif isinstance(rule, str):
            rule = compile_rule(rule)
        return cls(config, rule, P, Vp, erase=erase, decay=decay)

    # ------------------------------------------------------------ memory
    def _phi(self, x: np.ndarray) -> np.ndarray:
        f = apply_kernel(x, self.config["fast.kernel"])
        return l2_normalize(f) if self.config["fast.normalize"] else f

    def reset(self) -> None:
        self.W[:] = 0.0
        self.t = 0
        self._targets = np.zeros((0, self.H * self.dh))

    def write(self, keys: np.ndarray, values: np.ndarray) -> None:
        """Program the fast weights with (key, value) pairs, in order. Shapes (d_model,) or (n, d_model)."""
        K, V = np.atleast_2d(keys), np.atleast_2d(values)
        if K.shape != V.shape or K.shape[1] != self.dm:
            raise ValueError(f"keys/values must both have shape (n, {self.dm})")
        sched = self.config["programmer.learning_rate_schedule"]
        new = []
        for k, v in zip(K, V):
            fk = self._phi(np.einsum("hdm,m->hd", self.P, k))
            vh = np.einsum("hdm,m->hd", self.Vp, v)
            beta = float(_beta(sched, np.array([self.t]))[0])
            self.W = self.rule.step(self.W, fk, vh, beta=beta, erase=self.erase, decay=self.decay)
            t = vh.reshape(-1)
            new.append(t / (np.linalg.norm(t) + 1e-12))
            self.t += 1
        self._targets = np.vstack([self._targets] + new)

    def read(self, queries: np.ndarray) -> np.ndarray:
        """Retrieved (concatenated-head) value vectors, shape (n, H*kv_dim)."""
        Q = np.atleast_2d(queries)
        fq = self._phi(np.einsum("hdm,nm->nhd", self.P, Q))
        with np.errstate(all="ignore"):
            R = np.einsum("hvp,nhp->nhv", self.W, fq).reshape(len(Q), -1)
        return np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)

    def identify(self, queries: np.ndarray) -> np.ndarray:
        """Index of the stored pair whose value is closest (cosine) to each retrieval."""
        R = self.read(queries)
        R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        return np.argmax(R @ self._targets.T, axis=1)

    # ------------------------------------------------------------ save / load
    def save(self, path: str) -> None:
        meta = {"format": FORMAT, "config": self.config, "rule_name": self.rule.name,
                "rule_source": self.rule.source, "erase": self.erase, "decay": self.decay, "t": self.t}
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), P=self.P, Vp=self.Vp,
                            W=self.W, targets=self._targets)

    @classmethod
    def load(cls, path: str) -> "CompiledModel":
        with np.load(path, allow_pickle=False) as z:
            missing = {"meta", "P", "Vp", "W", "targets"} - set(z.files)
            if missing:
                raise ValueError(f"not a compiled-model file, missing {sorted(missing)}")
            meta = json.loads(str(z["meta"]))
            P, Vp, W, targets = z["P"], z["Vp"], z["W"], z["targets"]
        if meta.get("format") != FORMAT:
            raise ValueError(f"unsupported format {meta.get('format')!r} (expected {FORMAT})")
        rule = compile_rule(meta["rule_source"], meta.get("rule_name", "loaded"))   # re-validated
        m = cls(meta["config"], rule, P, Vp, erase=meta["erase"], decay=meta["decay"])
        if W.shape != m.W.shape:
            raise ValueError(f"fast weights have shape {W.shape}, expected {m.W.shape}")
        if targets.ndim != 2 or targets.shape[1] != m.H * m.dh or len(targets) != int(meta["t"]):
            raise ValueError("stored targets do not match the write counter")
        m.W, m.t, m._targets = W.astype(np.float64), int(meta["t"]), targets.astype(np.float64)
        return m
