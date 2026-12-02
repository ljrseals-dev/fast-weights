"""
Core Fast Weight / Linear Attention primitives.

Implements the mathematical equivalence shown in Schlag, Irie & Schmidhuber
(ICML 2021): linearised self-attention is a Fast Weight Programmer whose
update is an outer product of key and value vectors.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np


KernelName = Literal["identity", "elwise", "elu+1", "relu"]


def apply_kernel(x: np.ndarray, kernel: KernelName) -> np.ndarray:
    """Feature map φ used to linearise attention. Always returns non-negative maps for stability."""
    if kernel == "identity":
        # shift into positive orthant for numerical safety with normalisation
        return np.abs(x) + 0.1
    if kernel == "elwise":
        return np.abs(x) + 1e-6
    if kernel == "elu+1":
        return np.where(x > 0, x + 1.0, np.exp(np.clip(x, -20, 20)))
    if kernel == "relu":
        return np.maximum(x, 0.0) + 1e-6
    raise ValueError(f"Unknown kernel: {kernel}")


class FastWeightMatrix:
    """
    The dynamic weight matrix W that is programmed by the slow network.

    Update rules:
      - outer_product : W ← W + φ(k) ⊗ v
      - delta_rule    : W ← W + φ(k) ⊗ (v − W φ(k))
      - gated         : W ← W + g · (φ(k) ⊗ v)
      - push_pull_dual: W ← W + φ(k₊) ⊗ v₊ − φ(k₋) ⊗ v₋
    """

    def __init__(
        self,
        d_key: int,
        d_value: int,
        normalize: bool = True,
        kernel: KernelName = "elu+1",
        eps: float = 1e-5,
    ):
        self.d_key = d_key
        self.d_value = d_value
        self.normalize = normalize
        self.kernel = kernel
        self.eps = eps
        self.W = np.zeros((d_value, d_key), dtype=np.float64)
        self.z = np.zeros(d_key, dtype=np.float64)

    def _phi(self, x: np.ndarray) -> np.ndarray:
        return apply_kernel(x, self.kernel)

    def update(
        self,
        key: np.ndarray,
        value: np.ndarray,
        rule: str = "outer_product",
        gate: Optional[float] = None,
        key_neg: Optional[np.ndarray] = None,
        value_neg: Optional[np.ndarray] = None,
        lr: float = 1.0,
    ) -> None:
        k = self._phi(key)
        v = np.asarray(value, dtype=np.float64)

        if rule == "outer_product":
            self.W += lr * np.outer(v, k)
            self.z += lr * k

        elif rule == "delta_rule":
            # residual write (Schlag et al.)
            pred = self.W @ k
            if self.normalize and np.dot(self.z, k) > self.eps:
                pred = pred / (np.dot(self.z, k) + self.eps)
            residual = v - pred
            self.W += lr * np.outer(residual, k)
            self.z += lr * k

        elif rule == "gated_outer_product":
            g = 1.0 if gate is None else float(gate)
            self.W += lr * g * np.outer(v, k)
            self.z += lr * g * k

        elif rule == "push_pull_dual":
            if key_neg is None or value_neg is None:
                raise ValueError("push_pull_dual requires key_neg and value_neg")
            k_pos = k
            k_neg = self._phi(key_neg)
            v_neg = np.asarray(value_neg, dtype=np.float64)
            self.W += lr * (np.outer(v, k_pos) - np.outer(v_neg, k_neg))
            self.z += lr * (k_pos + k_neg)  # keep normaliser positive

        else:
            raise ValueError(f"Unknown update rule: {rule}")

    def read(self, query: np.ndarray) -> np.ndarray:
        q = self._phi(query)
        out = self.W @ q
        if self.normalize:
            denom = float(np.dot(self.z, q)) + self.eps
            out = out / denom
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
