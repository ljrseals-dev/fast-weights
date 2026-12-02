#!/usr/bin/env python3
"""
Quick demonstration of the FastWeightMatrix and LinearAttentionHead.
Shows the classic outer-product programmer and the delta-rule improvement.
"""

from __future__ import annotations

import numpy as np

from push_pull_fwp import FastWeightMatrix, LinearAttentionHead


def demo_associative_memory():
    print("=== Associative Memory via Fast Weights ===\n")
    rng = np.random.default_rng(42)
    d = 32
    n = 20

    keys = rng.standard_normal((n, d))
    values = rng.standard_normal((n, d))

    for rule in ("outer_product", "delta_rule", "push_pull_dual"):
        fw = FastWeightMatrix(d, d, normalize=True, kernel="elu+1")
        for i in range(n):
            if rule == "push_pull_dual":
                fw.update(
                    keys[i], values[i],
                    rule=rule,
                    key_neg=keys[i] + 0.1 * rng.standard_normal(d),
                    value_neg=0.2 * values[i],
                )
            else:
                fw.update(keys[i], values[i], rule=rule)

        sims = []
        for i in range(n):
            retrieved = fw.read(keys[i])
            sim = np.dot(retrieved, values[i]) / (
                np.linalg.norm(retrieved) * np.linalg.norm(values[i]) + 1e-8
            )
            sims.append(sim)
        print(f"{rule:20s}  mean cosine similarity = {np.mean(sims):.4f}")


def demo_linear_attention():
    print("\n=== Causal Linear Attention Head ===\n")
    rng = np.random.default_rng(0)
    seq_len, d_model, d_head = 16, 64, 32
    x = rng.standard_normal((seq_len, d_model))

    head = LinearAttentionHead(
        d_model=d_model,
        d_head=d_head,
        normalize=True,
        kernel="elu+1",
        update_rule="delta_rule",
    )
    out = head(x, write=True)
    print(f"Input shape  : {x.shape}")
    print(f"Output shape : {out.shape}")
    print(f"Output mean  : {out.mean():.4f}  std: {out.std():.4f}")


if __name__ == "__main__":
    demo_associative_memory()
    demo_linear_attention()
