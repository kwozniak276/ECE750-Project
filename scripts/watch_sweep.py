"""Health and behaviour of the collective-action sweep, from metrics on disk.

    .venv/bin/python scripts/watch_sweep.py              # text report
    .venv/bin/python scripts/watch_sweep.py --charts     # text + PNGs

Reads ``runs/<MODE>_s<seed>/metrics.jsonl``.  Touches no training process.
"""
from __future__ import annotations

import argparse, json, glob, os, re
from pathlib import Path
import numpy as np

MODES = ["NONE", "DATA_STRIKE", "COORDINATED_ENTRY", "ROYALTY_POOL", "WAGE_STRIKE"]
WORKERS = ["t3", "t4", "t5", "ref"]
# Validated categorical palette (slots 1-5), see dataviz references/palette.md
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

RUN_RE = re.compile(r"^(?P<mode>[A-Z_]+)_(?P<tag>s|sh|roy)(?P<seed>\d+)$")


def load(run_dir: Path) -> list[dict]:
    p = run_dir / "metrics.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass                      # a half-written last line while training
    return rows


def series(rows, path, default=np.nan):
    out = []
    for r in rows:
        cur = r
        for k in path:
            cur = cur.get(k, {}) if isinstance(cur, dict) else {}
        out.append(cur if isinstance(cur, (int, float)) else default)
    return np.array(out, dtype=float)


def trend(y, frac=0.34):
    """Slope per update over the last `frac` of the run, in units/update."""
    y = y[np.isfinite(y)]
    if len(y) < 8:
        return np.nan
    tail = y[-max(4, int(len(y) * frac)):]
    return float(np.polyfit(np.arange(len(tail)), tail, 1)[0])


def diagnose(rows) -> tuple[str, list[str]]:
    """Is this run healthy?  Returns (verdict, reasons)."""
    if len(rows) < 60:
        # A critic needs time.  Calling a run dead at update 30 of 600 is a
        # false alarm, and a false alarm that kills a good run is worse than
        # a late one.  Report what the numbers are; do not pass judgement.
        ev = np.nanmean(series(rows, ["agents", "platform", "explained_variance"])[-10:])
        note = [] if not np.isfinite(ev) else [f"platform ev {ev:.2f} so far (judged from update 60)"]
        return "early", note
    bad, warn = [], []
    agents = list(rows[-1].get("agents", {}))
    for a in agents:
        ev = series(rows, ["agents", a, "explained_variance"])
        ent = series(rows, ["agents", a, "entropy"])
        kl = series(rows, ["agents", a, "approx_kl"])
        n = series(rows, ["agents", a, "n"])
        # An agent the game has frozen out barely acts, so its statistics go
        # thin and then undefined.  That is a RESULT -- the platform stopped
        # offering it work -- not a broken run, and it must not be reported
        # as one.  Judge an agent's critic only while it still has decisions.
        n_t = np.nanmean(n[-20:]) if len(n) >= 5 else np.nan
        if np.isfinite(n_t) and n_t < 50:
            warn.append(f"{a}: INACTIVE -- {n_t:.0f} decisions/update "
                        f"(was {np.nanmean(n[:10]):.0f}); frozen out of the game, "
                        f"so its critic stats are meaningless")
            continue
        ev_t = np.nanmean(ev[-20:]) if len(ev) >= 5 else np.nan
        if np.isfinite(ev_t) and ev_t < 0.3:
            bad.append(f"{a}: explained variance {ev_t:.2f} < 0.30 (critic not learning)")
        e0, e1 = np.nanmax(ent[:max(3, len(ent)//10)]), np.nanmean(ent[-10:])
        if np.isfinite(e0) and np.isfinite(e1) and e0 > 0 and e1 < 0.05 * e0:
            warn.append(f"{a}: entropy collapsed {e0:.2f} -> {e1:.2f} (policy went deterministic)")
        if np.isfinite(np.nanmean(kl[-10:])) and np.nanmean(kl[-10:]) > 0.15:
            warn.append(f"{a}: approx KL {np.nanmean(kl[-10:]):.3f} very high (steps too big)")
        if not np.isfinite(ev[-5:]).any() or not np.isfinite(ent[-5:]).any():
            bad.append(f"{a}: metrics went NaN while still active ({n_t:.0f} decisions/update)")
    pr = series(rows, ["game", "platform_return"])
    if np.isfinite(trend(pr)) and trend(pr) < 0 and len(rows) > 40:
        warn.append(f"platform return trending DOWN ({trend(pr):+.1f}/update over the last third)")
    if bad:
        return "DIVERGING", bad + warn
    if warn:
        return "watch", warn
    return "healthy", []


def fmt(x, nd=2):
    return "   -  " if not np.isfinite(x) else f"{x:{nd+5}.{nd}f}"


def report(runs: dict[str, list[dict]]) -> None:
    print("=" * 108)
    print("SWEEP HEALTH")
    print("=" * 108)
    print(f"{'run':26s} {'upd':>5s} {'ep/s':>6s} {'plat ret':>10s} {'wkr ret':>9s} "
          f"{'split':>7s} {'ev(plat)':>9s} {'verdict':>10s}")
    for name, rows in sorted(runs.items()):
        if not rows:
            print(f"{name:26s}  (no metrics yet)"); continue
        g = rows[-1].get("game", {})
        verdict, reasons = diagnose(rows)
        ev = np.nanmean(series(rows, ["agents", "platform", "explained_variance"])[-20:])
        print(f"{name:26s} {rows[-1]['update']:5d} {rows[-1].get('episodes_per_sec', np.nan):6.1f} "
              f"{g.get('platform_return', np.nan):10.0f} {g.get('worker_return_total', np.nan):9.1f} "
              f"{g.get('surplus_split', np.nan):7.3f} {fmt(ev)} {verdict:>10s}")
        for r in reasons:
            print(f"{'':26s}   ! {r}")

    print()
    print("=" * 108)
    print("BEHAVIOUR  (last update)")
    print("=" * 108)
    print(f"{'run':26s} {'wage':>6s} {'AI%':>6s} {'data':>6s} {'purity':>7s} "
          f"{'q':>5s} {'lump':>7s} {'join t3/t4/t5/ref':>26s} {'appr':>6s}")
    for name, rows in sorted(runs.items()):
        if not rows:
            continue
        g = rows[-1].get("game", {})
        joins = " ".join(f"{g.get(f'join_rate_w{i}', np.nan):5.2f}" for i in range(4))
        print(f"{name:26s} {g.get('mean_wage', np.nan):6.1f} "
              f"{100*g.get('ai_job_share', np.nan):5.1f}% {g.get('dataset_size', np.nan):6.1f} "
              f"{g.get('dataset_purity', np.nan):7.3f} {g.get('mean_contract_q', np.nan):5.1f} "
              f"{g.get('mean_contract_lump', np.nan):7.1f} {joins:>26s} "
              f"{g.get('approval_rate', np.nan):6.2f}")
    print()
    print("join rate = fraction of membership decisions where that worker joined.")
    print("purity    = largest single contributor's share of the dataset (1.00 = one worker supplied it all).")
    print("appr      = collective's approve rate (DATA_STRIKE/WAGE_STRIKE); low = striking.")


def charts(runs: dict[str, list[dict]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10,
    })
    out.mkdir(parents=True, exist_ok=True)

    def line(ax, xs, ys, label, color, lw=2.0, tag=True):
        """One series.  `tag` draws the name at the line's end; turn it off
        where a legend already names the series and the ends sit close
        enough to collide."""
        ok = np.isfinite(ys)
        if ok.sum() < 2:
            return
        ax.plot(xs[ok], ys[ok], color=color, lw=lw, label=label, solid_capstyle="round")
        if tag:
            ax.annotate(label, (xs[ok][-1], ys[ok][-1]), xytext=(4, 0),
                        textcoords="offset points", color=color, fontsize=8,
                        va="center", fontweight="medium")

    # ---- one panel grid per run -------------------------------------- #
    for name, rows in sorted(runs.items()):
        if len(rows) < 3:
            continue
        x = np.array([r["update"] for r in rows], float)
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.2))
        fig.suptitle(f"{name}   —   {len(rows)} updates", fontsize=12, x=0.02, ha="left")

        ax = axes[0][0]; ax.set_title("Returns (one axis each — see panels)")
        line(ax, x, series(rows, ["game", "platform_return"]), "platform", C[0])
        ax.set_ylabel("platform return"); ax.set_xlabel("update")

        ax = axes[0][1]; ax.set_title("Worker return, total and each")
        line(ax, x, series(rows, ["game", "worker_return_total"]), "total", INK, 2.4)
        for i, w in enumerate(WORKERS):
            line(ax, x, series(rows, ["game", f"worker_return_w{i}"]), w, C[i])
        ax.set_ylabel("return"); ax.set_xlabel("update")

        ax = axes[0][2]; ax.set_title("Who the platform hires")
        for i, w in enumerate(WORKERS):
            line(ax, x, series(rows, ["game", f"hire_rate_w{i}"]), w, C[i])
        ax.set_ylabel("hire rate"); ax.set_xlabel("update"); ax.set_ylim(-0.02, 1.02)

        ax = axes[1][0]; ax.set_title("Critic health (0.3 = floor)")
        for i, a in enumerate(list(rows[-1].get("agents", {}))[:5]):
            line(ax, x, series(rows, ["agents", a, "explained_variance"]), a, C[i % 5])
        ax.axhline(0.3, color="#dc3c3d", lw=1.2, ls="--")
        ax.set_ylabel("explained variance"); ax.set_xlabel("update"); ax.set_ylim(-0.1, 1.02)

        ax = axes[1][1]; ax.set_title("Exploration (entropy)")
        for i, a in enumerate(list(rows[-1].get("agents", {}))[:5]):
            line(ax, x, series(rows, ["agents", a, "entropy"]), a, C[i % 5])
        ax.set_ylabel("entropy"); ax.set_xlabel("update")

        ax = axes[1][2]
        mode = name.split("_s")[0]
        if mode == "NONE":
            ax.set_title("AI share of jobs")
            line(ax, x, series(rows, ["game", "ai_job_share"]), "AI share", C[0])
            ax.set_ylabel("share of jobs"); ax.set_ylim(-0.02, 1.02)
        else:
            ax.set_title("Membership — does anyone join?")
            for i, w in enumerate(WORKERS):
                line(ax, x, series(rows, ["game", f"join_rate_w{i}"]), w, C[i])
            ap = series(rows, ["game", "approval_rate"])
            if np.isfinite(ap).sum() > 2:
                line(ax, x, ap, "approve", C[4], 1.6)
            ax.set_ylabel("rate"); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("update")

        for row in axes:
            for a in row:
                a.margins(x=0.12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f"{name}.png", dpi=130)
        plt.close(fig)

    # ---- cross-scenario comparison ----------------------------------- #
    byseed: dict[str, dict[str, list]] = {}
    for name, rows in runs.items():
        m = RUN_RE.match(name)
        if m and rows:
            byseed.setdefault(m["seed"], {})[m["mode"]] = rows
    for seed, modes in sorted(byseed.items()):
        if len(modes) < 2:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
        fig.suptitle(f"Scenario comparison, seed {seed}  —  does collective action move anything?",
                     fontsize=12, x=0.02, ha="left")
        panels = [("worker_return_total", "Total worker return"),
                  ("surplus_split", "Workers' share of surplus"),
                  ("platform_return", "Platform return")]
        for ax, (key, title) in zip(axes, panels):
            ax.set_title(title)
            for i, mode in enumerate([m for m in MODES if m in modes]):
                rows = modes[mode]
                x = np.array([r["update"] for r in rows], float)
                line(ax, x, series(rows, ["game", key]), mode.replace("_", " ").title(),
                     C[i % 5], tag=False)
            ax.set_xlabel("update"); ax.margins(x=0.04)
        for ax in axes:
            ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="best")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out / f"_compare_s{seed}.png", dpi=130)
        plt.close(fig)
    print(f"\ncharts -> {out}/")
    for f in sorted(out.glob("*.png")):
        print(f"  {f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--out", default="reports/sweep")
    ap.add_argument("--all", action="store_true", help="include non-sweep run dirs")
    a = ap.parse_args()
    runs = {}
    for d in sorted(Path(a.runs).glob("*/")):
        if not a.all and not RUN_RE.match(d.name):
            continue
        if (d / "PLACEHOLDER.txt").exists():
            continue              # a skip-marker, not a run
        runs[d.name] = load(d)
    if not runs:
        print(f"no sweep runs found under {a.runs}/ "
              f"(expected <MODE>_s<seed>/; use --all to include others)")
        return
    report(runs)
    if a.charts:
        charts(runs, Path(a.out))


if __name__ == "__main__":
    main()
