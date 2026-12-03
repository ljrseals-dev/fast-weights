#!/usr/bin/env python3
"""Compile update rules, inspect the ordered IR, and score them with the benchmark.

    python examples/compile_rule.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from push_pull_fwp import BUILTIN_RULES, CompileError, compile_rule, evaluate  # noqa: E402

CFG = {"fast.d_model": 128, "fast.n_heads": 1, "fast.kv_dim": 64, "fast.normalize": True,
       "fast.kernel": "dpfp2", "programmer.update_rule": "write_erase",
       "programmer.learning_rate_schedule": "constant", "programmer.write_mode": "online"}
KW = dict(seeds=(0, 1, 2, 3), loads=(64, 128, 256), recent_n=-1, erase=0.2)

rule = compile_rule(BUILTIN_RULES["write_erase"], "write_erase")
print(rule.dump(), "\n")
print(rule.to_numpy_source(), "\n")

print("built-in write_erase :", round(evaluate(CFG, **KW).recall_auc, 4))
print("compiled write_erase :", round(evaluate(CFG, program=rule, **KW).recall_auc, 4), "(must match)")

# your own rule: erase, then write, with slow forgetting
mine = compile_rule("err = v - erase * read(W, f)\nW = decay * W + beta * outer(err, f)", "forgetful_write_erase")
for decay in (1.0, 0.999, 0.99):
    print(f"forgetful (decay={decay}):", round(evaluate(CFG, program=mine, decay=decay, **KW).recall_auc, 4))

try:
    compile_rule("W = W + beta * outer(v, g)")
except CompileError as e:
    print("compile error ->", e)
