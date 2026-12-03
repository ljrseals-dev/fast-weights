#!/usr/bin/env python3
"""v0.4 study: do the v0.3 conclusions survive correlated keys?

v0.3 limitation: "Trained keys are correlated and will reorder kernels."  This script
re-measures (a) update rule x kernel and (b) the push/pull sweep while the key
correlation rho goes 0 -> 0.9 (``evaluate(..., key_corr=rho)``).  Fresh seeds (400+),
fixed mid-size config; every number in STUDY_v04.md is computed here.

    python examples/correlation_study.py --out STUDY_v04.md
"""
from __future__ import annotations
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from push_pull_fwp import evaluate  # noqa: E402

BASE = {"fast.d_model": 128, "fast.n_heads": 1, "fast.kv_dim": 64, "fast.normalize": True,
        "fast.kernel": "dpfp2", "programmer.update_rule": "push_pull_dual",
        "programmer.learning_rate_schedule": "constant", "programmer.write_mode": "online"}
RHOS = (0.0, 0.25, 0.5, 0.75, 0.9)
KERNELS = ("identity", "relu", "dpfp2", "elu+1")
RULES = (("outer_product", None), ("delta_rule", None), ("gated_outer_product", None),
         ("push_pull_dual", 0.2))
PULLS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
LOADS, SEEDS = (64, 128, 256), (400, 401, 402, 403)


def score(cfg, rho, pull=0.5):
    m = evaluate(cfg, seeds=SEEDS, loads=LOADS, recent_n=-1, pull=pull, key_corr=rho)
    return m.recall_auc, m.recall_auc_se


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="STUDY_v04.md")
    a = ap.parse_args(); L = []; w = L.append
    w("# v0.4 study: correlated keys\n")
    w("Config: d_model=128, 1 head, kv_dim=64, normalize=True, constant lr, online writes. "
      f"Metric: recall_auc over loads {LOADS}, mean of {len(SEEDS)} fresh seeds. "
      "`rho` = key correlation (0 = isotropic Gaussian as in v0.3; keys share a rank-8 structure as rho grows). "
      "Still synthetic and zero-shot: this probes how conclusions move with key geometry, "
      "it is not a trained-model result.\n")
    w("## A. Kernel x update rule, by rho\n")
    for rho in RHOS:
        w(f"\n**rho = {rho}**\n")
        w("| rule | " + " | ".join(KERNELS) + " |\n|---|" + "---|" * len(KERNELS))
        for rule, pull in RULES:
            cells = []
            for k in KERNELS:
                cfg = {**BASE, "fast.kernel": k, "programmer.update_rule": rule}
                cells.append(f"{score(cfg, rho, pull or 0.5)[0]:.3f}")
            label = rule + (f" (pull={pull})" if pull else "")
            w(f"| {label} | " + " | ".join(cells) + " |")
    w("\n## B. Push/pull strength by rho (push_pull_dual)\n")
    for k in ("dpfp2", "identity"):
        w(f"\n**kernel = {k}** (recall_auc; best pull in bold)\n")
        w("| rho | " + " | ".join(f"pull={p}" for p in PULLS) + " | best pull |\n|---|" + "---|" * (len(PULLS) + 1))
        for rho in RHOS:
            vals = [score({**BASE, "fast.kernel": k}, rho, p)[0] for p in PULLS]
            b = max(range(len(PULLS)), key=lambda i: vals[i])
            cells = [f"**{v:.3f}**" if i == b else f"{v:.3f}" for i, v in enumerate(vals)]
            w(f"| {rho} | " + " | ".join(cells) + f" | {PULLS[b]} |")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("wrote", a.out)


if __name__ == "__main__":
    main()
