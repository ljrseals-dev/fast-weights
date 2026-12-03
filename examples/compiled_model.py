#!/usr/bin/env python3
"""Compiler + weights: build a model, program its memory, save the weights, reload, verify.

    python examples/compiled_model.py            # writes weights/write_erase_dpfp2.npz
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np  # noqa: E402
from push_pull_fwp import CompiledModel  # noqa: E402

CFG = {"fast.d_model": 128, "fast.n_heads": 1, "fast.kv_dim": 64, "fast.normalize": True,
       "fast.kernel": "dpfp2", "programmer.update_rule": "write_erase",
       "programmer.learning_rate_schedule": "constant", "programmer.write_mode": "online"}
OUT = os.path.join(HERE, "..", "weights", "write_erase_dpfp2.npz")

m = CompiledModel.from_seed(CFG, seed=0, erase=0.2)
print(m.rule.dump().splitlines()[0])
rng = np.random.default_rng(123)
K, V = rng.standard_normal((128, 128)), rng.standard_normal((128, 128))
m.write(K, V)
Q = K + 0.1 * rng.standard_normal(K.shape)
acc = float(np.mean(m.identify(Q) == np.arange(len(K))))
print(f"stored {m.t} pairs; identification accuracy with noisy queries: {acc:.3f}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
m.save(OUT)
m2 = CompiledModel.load(OUT)
same = np.array_equal(m.identify(Q), m2.identify(Q)) and np.array_equal(m.W, m2.W)
print(f"saved {os.path.getsize(OUT):,} bytes -> reloaded; identical predictions and fast weights: {same}")
