#!/usr/bin/env python3
"""Exhaustively score the FULL design space with the measured benchmark.

Resumable: results append to a JSONL file keyed by config id, so you can stop
and restart (or run on several machines with --shard i/n and concatenate).

    python examples/exhaustive_search.py --out results.jsonl [--max-seconds 240]
    python examples/exhaustive_search.py --small      # shrunk space, CI-sized
"""
from __future__ import annotations

import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from push_pull_fwp import DesignSpace, GridAdapter, evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--shard", default="0/1", help="i/n: evaluate configs where index %% n == i")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this budget (0 = no limit)")
    a = ap.parse_args()

    space = DesignSpace().shrink() if a.small else DesignSpace()
    grid = GridAdapter(space).materialize()
    si, sn = (int(x) for x in a.shard.split("/"))

    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}

    todo = [(i, k, c) for i, (k, c) in enumerate(grid) if i % sn == si and k not in done]
    print(f"space={len(grid):,}  already done={len(done):,}  to do (this shard)={len(todo):,}")
    t0 = time.time()
    n = 0
    with open(a.out, "a", encoding="utf-8") as f:
        for i, key, cfg in todo:
            m = evaluate(cfg, seeds=tuple(range(a.seeds)))
            f.write(json.dumps({"id": key, **cfg, **m.to_dict()}) + "\n")
            n += 1
            if n % 200 == 0:
                f.flush()
                print(f"  {n:,}/{len(todo):,}  {time.time() - t0:.0f}s", flush=True)
            if a.max_seconds and time.time() - t0 > a.max_seconds:
                break
    print(f"wrote {n:,} rows in {time.time() - t0:.0f}s -> {a.out}  "
          f"({'COMPLETE' if n == len(todo) else 'PARTIAL: rerun to resume'})")


if __name__ == "__main__":
    main()
