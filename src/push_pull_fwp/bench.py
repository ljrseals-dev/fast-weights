"""
Vectorised associative-memory benchmark in which EVERY design axis has a
mechanistic effect (nothing is hard-coded to favour a rule).

Task
----
Store ``max(loads)`` random (key, value) pairs, keys/values in R^{d_model}.
Each of ``n_heads`` heads projects keys/values to ``kv_dim`` dims with its own
random matrix, maps keys through the kernel phi (width x1 or x4 for dpfp2),
and writes into its own fast-weight matrix.  Retrieval concatenates the heads'
outputs; a query is a noisy copy of a stored key and counts as correct when the
retrieved vector is closest (cosine) to the TRUE value among ALL stored values
(top-1 identification, chance = 1/n).

Axes -> mechanism
-----------------
d_model      keys live in R^{d_model}; effective key rank <= d_model, so a small
             d_model throttles capacity when n_heads*kv_dim exceeds it.
n_heads      independent heads -> more total dimensions in the concatenated read.
kv_dim       per-head width of the fast-weight matrix.
kernel       phi; dpfp2 widens the matrix 4x (state cost rises accordingly).
normalize    L2-normalise phi(k)/phi(q).  Without it delta-style rules can diverge
             (reported as chance accuracy, not hidden).
update_rule  see FastWeightMatrix.
lr schedule  constant beta=1, or annealed beta_t = 1/sqrt(t+1) (primacy bias).
write_mode   online (chunk=1) or batched (chunk=8: every write in a chunk is
             computed against the memory state at the chunk start).

Metrics (reported separately, never collapsed by default)
---------------------------------------------------------
recall_acc[n]  top-1 identification accuracy with n pairs stored
recall_auc     mean of recall_acc over the load checkpoints
recent_acc     accuracy on the last ``recent_w`` of ``recent_n`` stored pairs
               (identification still among all ``recent_n``) -> recency/forgetting
params, state  parameter count of the attention block / fast-weight state size

``learned`` learning-rate schedules need gradient training and are NOT
evaluable by a synthetic zero-shot benchmark, so they are not in the grid.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Sequence

import numpy as np

from .fast_weights import apply_kernel, l2_normalize, phi_dim

LOADS = (16, 32, 64, 128)
CHUNK = {"online": 1, "batched": 8}
DEFAULTS = {
    "fast.d_model": 64, "fast.n_heads": 1, "fast.kv_dim": 32, "fast.normalize": True,
    "fast.kernel": "elu+1", "programmer.update_rule": "delta_rule",
    "programmer.learning_rate_schedule": "constant", "programmer.write_mode": "online",
    "programmer.pull": 0.5,
}


@dataclass
class Metrics:
    recall_acc: Dict[int, float]
    recall_auc: float
    recall_auc_se: float
    recent_acc: float
    params: int
    state: int
    n_seeds: int
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["recall_acc"] = {str(k): v for k, v in self.recall_acc.items()}
        return d


def cost(config: Dict[str, Any]) -> tuple[int, int]:
    """(parameter count of the attention block, fast-weight state size)."""
    c = {**DEFAULTS, **config}
    H, dh, dm = int(c["fast.n_heads"]), int(c["fast.kv_dim"]), int(c["fast.d_model"])
    params = 4 * H * dm * dh                      # W_q, W_k, W_v and output projection
    state = H * dh * phi_dim(c["fast.kernel"], dh)
    return params, state


def _beta(schedule: str, t: np.ndarray) -> np.ndarray:
    if schedule == "constant":
        return np.ones_like(t, dtype=np.float64)
    if schedule == "annealed":
        return 1.0 / np.sqrt(t + 1.0)
    raise ValueError(f"schedule {schedule!r} is not evaluable by the synthetic benchmark")


def _phi(x: np.ndarray, kernel: str, normalize: bool) -> np.ndarray:
    f = apply_kernel(x, kernel)
    return l2_normalize(f) if normalize else f


def write_chunk(W: np.ndarray, f: np.ndarray, v: np.ndarray, t: np.ndarray, rule: str,
                schedule: str, pull: float, decay: float) -> np.ndarray:
    """Apply one chunk of writes (all computed against the memory state ``W`` at chunk start).

    W (H,dv,dphi); f (c,H,dphi) phi-mapped keys; v (c,H,dv) values; t (c,) write indices.
    With c == 1 this is exactly ``FastWeightMatrix.update`` (tested).
    """
    b = _beta(schedule, t)
    if rule == "outer_product":
        return W + np.einsum("chv,chp,c->hvp", v, f, b)
    if rule == "delta_rule":
        pred = np.einsum("hvp,chp->chv", W, f)
        return W + np.einsum("chv,chp,c->hvp", v - pred, f, b)
    if rule == "push_pull_dual":
        pred = np.einsum("hvp,chp->chv", W, f)
        return W + np.einsum("chv,chp,c->hvp", v - pull * pred, f, b)
    if rule == "gated_outer_product":
        c_len = len(f)
        w = decay ** (c_len - 1 - np.arange(c_len)) * b
        return (decay ** c_len) * W + np.einsum("chv,chp,c->hvp", v, f, w)
    raise ValueError(f"Unknown update rule: {rule}")


def _run(c: Dict[str, Any], seed: int, noise: float, recent_n: int, recent_w: int,
         pull: float, decay: float, loads: Sequence[int]):
    rng = np.random.default_rng(seed)
    H, dh, dm = int(c["fast.n_heads"]), int(c["fast.kv_dim"]), int(c["fast.d_model"])
    kernel, normalize = c["fast.kernel"], bool(c["fast.normalize"])
    rule = c["programmer.update_rule"]
    sched, chunk = c["programmer.learning_rate_schedule"], CHUNK[c["programmer.write_mode"]]
    loads = tuple(sorted(set(loads)))
    n_max = max(loads)

    P = rng.standard_normal((H, dh, dm)) / np.sqrt(dm)
    Vp = rng.standard_normal((H, dh, dm)) / np.sqrt(dm)
    K = rng.standard_normal((n_max, dm))
    V = rng.standard_normal((n_max, dm))
    Qn = K + noise * rng.standard_normal((n_max, dm))

    Fk = _phi(np.einsum("hdm,nm->nhd", P, K), kernel, normalize)      # (n,H,dphi)
    Fq = _phi(np.einsum("hdm,nm->nhd", P, Qn), kernel, normalize)
    Vh = np.einsum("hdm,nm->nhd", Vp, V)                               # (n,H,dh)
    Tn = Vh.reshape(n_max, -1)
    Tn = Tn / (np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-12)

    W = np.zeros((H, dh, Fk.shape[-1]))
    acc, recent = {}, float("nan")

    def readout(n: int, idx: np.ndarray) -> float:
        R = np.einsum("hvp,nhp->nhv", W, Fq[idx]).reshape(len(idx), -1)
        R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
        R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        pred = np.argmax(R @ Tn[:n].T, axis=1)
        return float(np.mean(pred == idx))

    with np.errstate(all="ignore"):
        start = 0
        while start < n_max:
            stop = min(start + chunk, min(l for l in loads if l > start))
            sl = slice(start, stop)
            f, v = Fk[sl], Vh[sl]                                     # (c,H,*)
            W = write_chunk(W, f, v, np.arange(start, stop), rule, sched, pull, decay)
            n_done = stop
            start = stop
            if n_done in loads:
                acc[n_done] = readout(n_done, np.arange(n_done))
                if n_done == recent_n and recent_w <= n_done:
                    recent = readout(n_done, np.arange(n_done - recent_w, n_done))
    return acc, recent


def evaluate(
    config: Dict[str, Any],
    seeds: Sequence[int] = (0, 1, 2, 3),
    noise: float = 0.1,
    recent_n: int = 64,
    recent_w: int = 8,
    pull: float = 0.5,
    decay: float = 0.95,
    loads: Sequence[int] = LOADS,
) -> Metrics:
    """Run the benchmark for one flat config (``fast.*`` / ``programmer.*`` keys)."""
    c = {**DEFAULTS, **config}
    pull = float(config.get("programmer.pull", pull))   # explicit config key wins over the argument
    loads = tuple(sorted(set(loads)))
    runs = [_run(c, s, noise, recent_n, recent_w, pull, decay, loads) for s in seeds]
    acc = {n: float(np.mean([r[0][n] for r in runs])) for n in loads}
    aucs = np.array([np.mean([r[0][n] for n in loads]) for r in runs])
    params, state = cost(c)
    notes = []
    if c["programmer.update_rule"] in ("delta_rule", "push_pull_dual") and not c["fast.normalize"]:
        notes.append("unnormalised delta-style write: unstable when |phi(k)|^2*beta > 2")
    return Metrics(
        recall_acc=acc,
        recall_auc=float(aucs.mean()),
        recall_auc_se=float(aucs.std(ddof=1) / np.sqrt(len(aucs))) if len(aucs) > 1 else 0.0,
        recent_acc=float(np.mean([r[1] for r in runs])),  # nan if recent_n not in loads
        params=params, state=state, n_seeds=len(runs), notes=notes,
    )
