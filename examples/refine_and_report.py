#!/usr/bin/env python3
"""Analyse an exhaustive-search JSONL and write RESULTS.md.

Stages: (1) main effects / interactions over the full grid, (2) Pareto front,
(3) re-score the SATURATED part of the front at 8x heavier load (the coarse
benchmark tops out at 1.0, so it cannot rank those), (4) sweep the push/pull
strength.  Everything printed in RESULTS.md is computed here.

    python examples/refine_and_report.py results.jsonl --out RESULTS.md
"""
from __future__ import annotations

import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np  # noqa: E402
from push_pull_fwp import analysis as A, evaluate  # noqa: E402

AX = ["fast.d_model", "fast.n_heads", "fast.kv_dim", "fast.normalize", "fast.kernel",
      "programmer.update_rule", "programmer.learning_rate_schedule", "programmer.write_mode"]
SHORT = {a: a.split(".")[1] for a in AX}
RULES = ["outer_product", "delta_rule", "gated_outer_product", "push_pull_dual"]
KERNELS = ["identity", "elu+1", "relu", "dpfp2"]


def cfg_of(r):
    return {k: v for k, v in r.items() if k.startswith(("fast.", "programmer."))}


def fmt_cfg(r):
    return ", ".join(f"{SHORT[a]}={r[a]}" for a in AX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results"); ap.add_argument("--out", default="RESULTS.md")
    ap.add_argument("--skip-sweep", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.results, encoding="utf-8") if l.strip()]
    L = []
    w = L.append

    w("# Measured results (v0.3)\n")
    w(f"Full grid: **{len(rows):,}** configurations, 4 seeds each, loads 16/32/64/128, query noise 0.1. "
      "Metrics: `recall_auc` = mean top-1 identification accuracy across loads; `recent_acc` = accuracy on the "
      "last 8 of 64 stored pairs; `state` = fast-weight state size; `params` = attention-block parameters. "
      f"Median seed standard error of `recall_auc`: {np.median([r['recall_auc_se'] for r in rows]):.3f}.\n")
    w("**Scope.** Random Gaussian keys/values, zero-shot (no training). This measures the *memory mechanism*, "
      "not language-model quality; trained keys are correlated, which changes kernel rankings.\n")

    w("## 1. Main effects (mean over all other axes)\n")
    w("| axis | level | recall_auc | recent_acc |\n|---|---|---|---|")
    me_a, me_r = A.main_effects(rows, AX, "recall_auc"), A.main_effects(rows, AX, "recent_acc")
    for ax in AX:
        for lv in me_a[ax]:
            w(f"| {SHORT[ax]} | {lv} | {me_a[ax][lv][0]:.3f} | {me_r[ax][lv][0]:.3f} |")
    w(f"\nInert axes (spread < 0.001): {A.inert_axes(rows, AX) or 'none'}\n")

    w("## 2. Update rule x kernel (recall_auc)\n")
    w("| rule | " + " | ".join(KERNELS) + " |\n|---|" + "---|" * len(KERNELS))
    I = A.interaction(rows, "programmer.update_rule", "fast.kernel")
    for r in RULES:
        w(f"| {r} | " + " | ".join(f"{I[(r, k)]:.3f}" for k in KERNELS) + " |")
    w("\n## 3. Update rule x normalize (recall_auc)\n")
    w("| rule | normalize=True | normalize=False |\n|---|---|---|")
    I = A.interaction(rows, "programmer.update_rule", "fast.normalize")
    for r in RULES:
        w(f"| {r} | {I[(r, True)]:.3f} | {I[(r, False)]:.3f} |")
    w("\nUnnormalised delta-style writes are unstable (they diverge once beta*|phi(k)|^2 > 2); "
      "the benchmark reports that as chance-level accuracy rather than hiding it.\n")

    front = A.pareto_front(rows)
    sat = [r for r in front if r["recall_auc"] >= 0.95]
    w("## 4. Pareto front\n")
    w(f"{len(front)} of {len(rows):,} configurations are non-dominated on (recall_auc, recent_acc, -state, -params). "
      f"{len(sat)} of them score >= 0.95 on the coarse benchmark, which is saturated there.\n")
    w("Best coarse recall_auc within a state budget:\n")
    w("| state <= | recall_auc | recent_acc | config |\n|---|---|---|---|")
    for lim in (1024, 4096, 16384, 65536, 262144):
        b = max((r for r in rows if r["state"] <= lim), key=lambda r: (r["recall_auc"], r["recent_acc"], -r["state"]))
        w(f"| {lim:,} | {b['recall_auc']:.3f} | {b['recent_acc']:.3f} | {fmt_cfg(b)} |")

    w("\n## 5. Heavy-load refinement of the saturated front (loads 256/512/1024, 2 fresh seeds)\n")
    hard = []
    for r in sat:
        m = evaluate(cfg_of(r), seeds=(200, 201), loads=(256, 512, 1024), recent_n=-1)
        hard.append((m.recall_auc, m.recall_acc, r))
    hard.sort(key=lambda x: -x[0])
    w("| hard_auc | acc@256 | acc@512 | acc@1024 | state | config |\n|---|---|---|---|---|---|")
    for auc, acc, r in hard[:10]:
        w(f"| {auc:.3f} | {acc[256]:.2f} | {acc[512]:.2f} | {acc[1024]:.2f} | {r['state']:,} | {fmt_cfg(r)} |")

    if not a.skip_sweep:
        w("\n## 6. Push/pull strength (pull=0 is outer product, pull=1 is the delta rule)\n")
        base = {"fast.d_model": 128, "fast.n_heads": 1, "fast.kv_dim": 128, "fast.normalize": True,
                "fast.kernel": "dpfp2", "programmer.update_rule": "push_pull_dual",
                "programmer.learning_rate_schedule": "constant", "programmer.write_mode": "online"}
        for name, cfg, loads in (("dpfp2, d_model=128, 1 head, kv_dim=128, loads 256/512/1024", base, (256, 512, 1024)),
                                 ("identity, d_model=256, 1 head, kv_dim=128, loads 64/128/256",
                                  {**base, "fast.kernel": "identity", "fast.d_model": 256}, (64, 128, 256))):
            w(f"\n{name} (4 fresh seeds)\n")
            w("| pull | auc | se |\n|---|---|---|")
            for pull in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
                m = evaluate(cfg, seeds=(300, 301, 302, 303), pull=pull, loads=loads, recent_n=-1)
                w(f"| {pull} | {m.recall_auc:.3f} | {m.recall_auc_se:.3f} |")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
