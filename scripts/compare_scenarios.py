"""Set the learned scenarios side by side against the pre-registered criteria.

    .venv/bin/python scripts/compare_scenarios.py

Reads reports/sweep/eval_<MODE>_s<seed>.json written by eval_marl.py.
"""
from __future__ import annotations
import json, glob, re
from pathlib import Path
import numpy as np

MODES = ["NONE", "DATA_STRIKE", "COORDINATED_ENTRY", "ROYALTY_POOL", "WAGE_STRIKE"]
W = ["t3", "t4", "t5", "ref"]
RE = re.compile(r"eval_(?P<mode>[A-Z_]+)_(?P<tag>s|sh|roy)(?P<seed>\d+)\.json")


def pick(rows):
    """The learned, deterministic row."""
    for r in rows:
        n = str(r.get("policy", r.get("name", ""))).lower()
        if "argmax" in n or "learned" in n or "determin" in n:
            return r
    return rows[0] if rows else None


def get(r, k, d=np.nan):
    v = r.get(k, d)
    return float(v) if isinstance(v, (int, float)) else d


def main():
    runs = {}
    for f in sorted(glob.glob("reports/sweep/eval_*.json")):
        m = RE.search(Path(f).name)
        if not m:
            continue
        data = json.loads(Path(f).read_text())
        rows = data if isinstance(data, list) else data.get("rows", [])
        r = pick(rows)
        if r:
            runs[(m["mode"], m["tag"] + m["seed"])] = r
    if not runs:
        print("no eval JSONs yet under reports/sweep/")
        return

    TAGNAME = {"s": "separate worker networks", "sh": "SHARED worker network",
           "roy": "royalty study"}
    seeds = sorted({s for _, s in runs})
    for seed in seeds:
        base = runs.get(("NONE", seed))
        print("=" * 104)
        tag = "".join(c for c in seed if c.isalpha())
        print(f"{TAGNAME.get(tag, tag)}, seed {seed.lstrip('abcdefghijklmnopqrstuvwxyz')}"
              f" — deterministic evaluation, 500 episodes, shared seeds")
        print("=" * 104)
        print(f"{'scenario':20s} {'workers':>12s} {'vs NONE':>14s} {'split':>8s} "
              f"{'platform':>11s} {'AI%':>6s} {'data':>6s} {'purity':>7s}")
        for mode in MODES:
            r = runs.get((mode, seed))
            if not r:
                continue
            wr, we = get(r, "worker_return_total"), get(r, "worker_return_total_sem")
            delta = ""
            if base is not None and mode != "NONE":
                b, be = get(base, "worker_return_total"), get(base, "worker_return_total_sem")
                d = wr - b
                se = float(np.hypot(we, be))
                sig = "***" if abs(d) > 3 * se else ("*" if abs(d) > 2 * se else "ns")
                delta = f"{d:+8.1f} {sig:>3s}"
            print(f"{mode:20s} {wr:8.1f}+-{we:<5.1f} {delta:>14s} "
                  f"{get(r,'surplus_split'):8.3f} {get(r,'platform_return'):11.0f} "
                  f"{100*get(r,'ai_job_share'):5.1f}% {get(r,'dataset_size'):6.1f} "
                  f"{get(r,'dataset_purity'):7.3f}")
        print()
        print(f"{'scenario':20s} " + " ".join(f"{w+' ret':>10s}" for w in W)
              + "   " + " ".join(f"{w+' join':>9s}" for w in W))
        for mode in MODES:
            r = runs.get((mode, seed))
            if not r:
                continue
            rets = " ".join(f"{get(r,f'worker_return_w{i}'):10.1f}" for i in range(4))
            joins = " ".join(f"{get(r,f'join_rate_w{i}'):9.2f}" for i in range(4))
            print(f"{mode:20s} {rets}   {joins}")
        print()
        print("*** = differs from NONE by more than 3 SEM (the pre-registered bar), * = 2 SEM, ns = not significant")
        print()


if __name__ == "__main__":
    main()
