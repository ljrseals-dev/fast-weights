"""
Core Fast Weight / Linear Attention primitives.

Implements the mathematical equivalence shown in Schlag, Irie & Schmidhuber
(ICML 2021): linearised self-attention is a Fast Weight Programmer whose
update is an outer product of key and value vectors.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np


KernelName = Literal["identity", "elwise", "elu+1", "relu", "dpfp2"]

#: feature-map output width as a multiple of the input width
KERNEL_EXPANSION = {"identity": 1, "elwise": 1, "elu+1": 1, "relu": 1, "dpfp2": 4}


def phi_dim(kernel: str, d: int) -> int:
    """Width of the feature map phi(x) for an input of width ``d``."""
    return KERNEL_EXPANSION[kernel] * d


def apply_kernel(x: np.ndarray, kernel: KernelName) -> np.ndarray:
    """Feature map phi applied along the last axis.

    v0.3 change: ``identity`` is now a true identity (signed).  Before it was
    ``abs(x)+0.1``, i.e. not an identity at all.  ``dpfp2`` is the deterministic
    parameter-free projection of Schlag et al. (nu=2): relu([x,-x]) multiplied
    with rolled copies of itself, giving 4x the width without extra projection
    parameters.  ``elwise`` is kept for backward compatibility only.
    """
    if kernel == "identity":
        return np.asarray(x, dtype=np.float64)
    if kernel == "elwise":
        return np.abs(x) + 1e-6
    if kernel == "elu+1":
        return np.where(x > 0, x + 1.0, np.exp(np.clip(x, -20, 20)))
    if kernel == "relu":
        return np.maximum(x, 0.0) + 1e-6
    if kernel == "dpfp2":
        r = np.concatenate([np.maximum(x, 0.0), np.maximum(-x, 0.0)], axis=-1)
        return np.concatenate([r * np.roll(r, j, axis=-1) for j in (1, 2)], axis=-1)
    raise ValueError(f"Unknown kernel: {kernel}")


def l2_normalize(f: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return f / (np.linalg.norm(f, axis=-1, keepdims=True) + eps)


# v0.5 naming: "push" = write, "pull" = erase.  Old names stay accepted everywhere.
RULE_ALIASES = {"write_erase": "push_pull_dual"}


def canonical_rule(name: str) -> str:
    """Map the v0.5 name ``write_erase`` onto the v0.3/v0.4 name ``push_pull_dual``."""
    return RULE_ALIASES.get(name, name)


class FastWeightMatrix:
    """
    The dynamic weight matrix W that is programmed by the slow network.

    With f = phi(k) (L2-normalised when ``normalize=True``) and learning rate
    beta, the update rules are:

      outer_product       W <- W + beta * v f^T                       (1991 FWP / unnormalised linear attention)
      delta_rule          W <- W + beta * (v - W f) f^T               (Schlag et al. 2021)
      gated_outer_product W <- decay * W + beta * v f^T               (forgetting gate)
      push_pull_dual      W <- W + beta * (v - pull * W f) f^T        (push the new value, pull out
                                                                       ``pull`` of what the address held)

    ``push_pull_dual`` is a one-parameter family: pull=0 is the outer product,
    pull=1 is the delta rule, anything between is a genuine dual.  (v0.2 used
    an unrelated noisy "negative pair" write; passing ``key_neg``/``value_neg``
    still adds that legacy term.)

    ``normalize`` (v0.3): L2-normalise phi(k) and phi(q).  v0.2 meant a linear-
    attention denominator z.q instead; that is still available as
    ``denominator=True`` for non-negative kernels.
    """

    def __init__(
        self,
        d_key: int,
        d_value: int,
        normalize: bool = True,
        kernel: KernelName = "elu+1",
        eps: float = 1e-5,
        denominator: bool = False,
    ):
        self.d_key = d_key
        self.d_value = d_value
        self.normalize = normalize
        self.kernel = kernel
        self.eps = eps
        self.denominator = denominator
        self.d_phi = phi_dim(kernel, d_key)
        self.W = np.zeros((d_value, self.d_phi), dtype=np.float64)
        self.z = np.zeros(self.d_phi, dtype=np.float64)

    def _phi(self, x: np.ndarray) -> np.ndarray:
        f = apply_kernel(np.asarray(x, dtype=np.float64), self.kernel)
        return l2_normalize(f) if self.normalize else f

    def update(
        self,
        key: np.ndarray,
        value: np.ndarray,
        rule: str = "outer_product",
        gate: Optional[float] = None,
        key_neg: Optional[np.ndarray] = None,
        value_neg: Optional[np.ndarray] = None,
        lr: float = 1.0,
        pull: float = 0.5,
        decay: float = 0.95,
        erase: Optional[float] = None,       # v0.5 name for ``pull``; wins if both are given
    ) -> None:
        rule = canonical_rule(rule)
        if erase is not None:
            pull = erase
        f = self._phi(key)
        v = np.asarray(value, dtype=np.float64)

        if rule == "outer_product":
            self.W += lr * np.outer(v, f)
            self.z += lr * f
        elif rule == "delta_rule":
            self.W += lr * np.outer(v - self.W @ f, f)
            self.z += lr * f
        elif rule == "gated_outer_product":
            d = decay if gate is None else float(gate)
            self.W = d * self.W + lr * np.outer(v, f)
            self.z = d * self.z + lr * f
        elif rule == "push_pull_dual":
            self.W += lr * np.outer(v - pull * (self.W @ f), f)
            self.z += lr * f
            if key_neg is not None and value_neg is not None:  # legacy v0.2 pull term
                self.W -= lr * np.outer(np.asarray(value_neg, dtype=np.float64), self._phi(key_neg))
        else:
            raise ValueError(f"Unknown update rule: {rule}")

    def read(self, query: np.ndarray) -> np.ndarray:
        q = self._phi(query)
        out = self.W @ q
        if self.denominator:
            out = out / (float(np.dot(self.z, q)) + self.eps)
        return out

    def reset(self) -> None:
        self.W.fill(0.0)
        self.z.fill(0.0)


class LinearAttentionHead:
    """Single head of linear (fast-weight) attention with online (causal) updates."""

    def __init__(
        self,
        d_model: int,
        d_head: int,
        normalize: bool = True,
        kernel: KernelName = "elu+1",
        update_rule: str = "outer_product",
        scale: float = 0.1,
    ):
        self.d_model = d_model
        self.d_head = d_head
        self.update_rule = update_rule
        self.scale = scale
        rng = np.random.default_rng(0)
        self.W_q = rng.normal(0, scale, size=(d_head, d_model))
        self.W_k = rng.normal(0, scale, size=(d_head, d_model))
        self.W_v = rng.normal(0, scale, size=(d_head, d_model))
        self.fw = FastWeightMatrix(d_head, d_head, normalize=normalize, kernel=kernel)

    def __call__(self, x: np.ndarray, *, write: bool = True) -> np.ndarray:
        Q = x @ self.W_q.T
        K = x @ self.W_k.T
        V = x @ self.W_v.T

        outputs = []
        self.fw.reset()
        for t in range(len(x)):
            if write:
                self.fw.update(K[t], V[t], rule=self.update_rule)
            outputs.append(self.fw.read(Q[t]))
        return np.stack(outputs, axis=0)


class MultiHeadLinearAttention:
    """Simple multi-head wrapper around LinearAttentionHead."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kv_dim: Optional[int] = None,
        normalize: bool = True,
        kernel: KernelName = "elu+1",
        update_rule: str = "outer_product",
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        d_head = kv_dim or max(1, d_model // n_heads)
        self.heads = [
            LinearAttentionHead(d_model, d_head, normalize, kernel, update_rule)
            for _ in range(n_heads)
        ]
        rng = np.random.default_rng(1)
        self.W_o = rng.normal(0, 0.1, size=(d_model, n_heads * d_head))

    def __call__(self, x: np.ndarray, *, write: bool = True) -> np.ndarray:
        head_outs = [h(x, write=write) for h in self.heads]
        concat = np.concatenate(head_outs, axis=-1)
        return concat @ self.W_o.T
