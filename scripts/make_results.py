#!/usr/bin/env python
"""Turn per-turn traces into the results folder: charts plus the tables.

Reads whatever ``scripts/trace_episodes.py`` wrote into ``results/traces`` and
writes charts to ``results/charts`` and tables to ``results/``.

    .venv/bin/python scripts/make_results.py

Two populations are plotted and they answer different questions.  *Per-turn*
curves say what happens as a game runs -- the wage falling, the AI improving,
the humans being dropped.  *Per-episode* distributions say how much the games
differ from each other, which the means in ``eval_*.json`` cannot show.

Colour is assigned per scenario and never by rank, so a scenario keeps its hue
across every chart.  The palette is the validated default categorical order.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Validated categorical slots 1-5 (light mode).  Fixed order, never cycled.
ORDER = ["NONE", "DATA_STRIKE", "COORDINATED_ENTRY", "ROYALTY_POOL",
         "WAGE_STRIKE"]
COLOR = {
    "NONE": "#257de0", "DATA_STRIKE": "#f47230", "COORDINATED_ENTRY": "#00b894",
    "ROYALTY_POOL": "#f2a600", "WAGE_STRIKE": "#ee7fac",
}
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1b64be",
       "#1757ac", "#0f4a96", "#0e3d7e"]
#: Workers are identities, not an ordered magnitude, so they take categorical
#: hues rather than steps of one ramp -- a blue ramp made the four
#: indistinguishable.  Fixed order, assigned by roster position, so a worker
#: keeps its hue across charts.  Scenario hues live in COLOR; the two sets
#: overlap, which is safe only because no chart encodes both at once.
WORKER = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, RULE = "#191919", "#666666", "#c2c2c2"
#: A per-turn mean is only plotted while this many episodes are still running.
#: Episodes end on a geometric hazard, so the sample shrinks with the turn
#: index and the far tail is a survivorship-biased minority of long games.
#: 50 of 500 is the 10% floor; every per-turn chart says where it stopped.
MIN_ALIVE = 50

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": RULE, "axes.linewidth": 0.8,
    "grid.color": RULE, "grid.linewidth": 0.5, "grid.alpha": 0.45,
    "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
})


# ------------------------------------------------------------------ loading

def load(trace_dir: Path) -> dict:
    runs = {}
    for p in sorted(trace_dir.glob("trace_*.json.gz")):
        with gzip.open(p, "rt") as fh:
            d = json.load(fh)
        runs[d["meta"]["tag"]] = d
    return {k: runs[k] for k in ORDER if k in runs}


def tidy(name: str) -> str:
    return name.replace("_", " ").title().replace("Ai", "AI")


# ------------------------------------------------------- per-episode table

def episode_rows(runs: dict) -> list[dict]:
    """One row per played episode, with the quantities worth distributions."""
    rows = []
    for tag, d in runs.items():
        roster = d["meta"]["roster"]
        n = len(roster)
        for ep in d["episodes"]:
            tr = ep.get("trace") or []
            if not tr:
                continue
            wages = np.array([t["base_wage"] for t in tr], dtype=float)
            human = np.array([t["human_jobs"] for t in tr], dtype=float)
            ai = np.array([t["ai_jobs"] for t in tr], dtype=float)
            # First turn after which no human ever works again.  len(tr) means
            # the humans were never fully displaced in this episode.
            auto = len(tr)
            for i in range(len(tr) - 1, -1, -1):
                if human[i] > 0:
                    break
                auto = i
            row = {
                "scenario": tag, "seed": ep.get("seed"),
                "turns": len(tr),
                "platform_return": ep.get("platform_return", float("nan")),
                "worker_return_total": ep.get("worker_return_total",
                                              float("nan")),
                "surplus_split": ep.get("surplus_split", float("nan")),
                "collective_return": ep.get("collective_return", 0.0),
                "mean_wage": float(np.nanmean(wages)) if len(wages) else np.nan,
                "final_wage": float(wages[-1]) if len(wages) else np.nan,
                "ai_jobs": float(ai.sum()), "human_jobs": float(human.sum()),
                "ai_job_share": float(ai.sum() / max(1.0, ai.sum() + human.sum())),
                "final_ai_valuation": float(tr[-1]["ai_mean_valuation"]),
                "dataset_size": float(tr[-1]["dataset_size"]),
                "retrains": float(sum(t["retrained"] for t in tr)),
                "automation_turn": int(auto),
                "fully_automated": int(auto < len(tr)),
                "mean_members": float(np.mean([t["member_count"] for t in tr])),
                "forced_refusals": float(sum(sum(t["forced_refusals"])
                                             for t in tr)),
                "forced_withholds": float(sum(sum(t["forced_withholds"])
                                              for t in tr)),
            }
            for i in range(n):
                row[f"return_{roster[i]}"] = ep.get(f"worker_return_w{i}", 0.0)
                row[f"hire_{roster[i]}"] = float(
                    sum(t["accepted"][i] for t in tr)) / max(1, len(tr))
                # Two different questions, and they were being conflated:
                # how much of the episode a worker spends inside the
                # collective, versus how often they say yes when actually
                # asked.  Contract-window modes only ask on the turn a
                # contract opens, so the denominators differ by ~8x.
                row[f"join_{roster[i]}"] = float(
                    np.mean([t["members"][i] for t in tr]))
                windows = sum(t.get("window_opened", 0) for t in tr)
                joined = sum(t.get("joined_now", [0] * n)[i] for t in tr)
                row[f"joinwin_{roster[i]}"] = (joined / windows
                                               if windows else float("nan"))
            rows.append(row)
    return rows


def per_turn(d: dict, key: str, idx: int | None = None):
    """Mean of ``key`` at each turn index, over episodes still running."""
    eps = [e.get("trace") or [] for e in d["episodes"]]
    longest = max((len(t) for t in eps), default=0)
    xs, ys, ns = [], [], []
    for t in range(longest):
        vals = []
        for tr in eps:
            if t < len(tr):
                v = tr[t][key]
                vals.append(float(v[idx]) if idx is not None else float(v))
        if len(vals) < MIN_ALIVE:
            break
        xs.append(t); ys.append(float(np.mean(vals))); ns.append(len(vals))
    return np.array(xs), np.array(ys), np.array(ns)


# ------------------------------------------------------------------- charts

def _wrap(s: str, width: int = 96) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(s, width))


def _alive_note(runs) -> str:
    """Say where the per-turn curves stop, so the tail is not over-read."""
    ends = [int(per_turn(d, "base_wage")[0][-1]) for d in runs.values()]
    mean_turns = np.mean([len(e.get("trace") or [])
                          for d in runs.values() for e in d["episodes"]])
    return (f"Curves stop once fewer than {MIN_ALIVE} of 500 episodes are "
            f"still running (turn {min(ends)}-{max(ends)}); the mean episode "
            f"is {mean_turns:.0f} turns, so the right-hand tail is a "
            f"minority of long games.")


def _finish(ax, title, xlab, ylab, legend=True):
    ax.set_title(title, loc="left", pad=8)
    if xlab:
        ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    if legend:
        ax.legend(labelcolor=INK, fontsize=8)


def chart_escape_route(runs, out):
    """The thesis in one figure: wage, AI skill, and who does the work.

    Three panels sharing a turn axis rather than one chart with two y-scales:
    the quantities have different units and a dual axis would invent a
    relationship between them.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 8.4), sharex=True)
    panels = [("base_wage", "Mean posted wage", "wage"),
              ("ai_mean_valuation", "AI mean valuation", "valuation (0-1)"),
              (None, "Human share of jobs done", "share of jobs")]
    for ax, (key, title, ylab) in zip(axes, panels):
        for tag, d in runs.items():
            if key is None:
                x, h, _ = per_turn(d, "human_jobs")
                _, a, _ = per_turn(d, "ai_jobs")
                m = min(len(h), len(a))
                y = h[:m] / np.maximum(1e-9, h[:m] + a[:m])
                x = x[:m]
            else:
                x, y, _ = per_turn(d, key)
            ax.plot(x, y, color=COLOR[tag], lw=2, label=tidy(tag))
        _finish(ax, title, None, ylab, legend=(ax is axes[0]))
    axes[-1].set_xlabel("turn within episode")
    axes[-1].text(0.0, -0.30, _wrap(_alive_note(runs)),
                  transform=axes[-1].transAxes, fontsize=7.5, color=INK2,
                  va="top")
    fig.suptitle("The price-cut escape route: the platform lowers the wage "
                 "instead of firing", x=0.01, ha="left", fontsize=12,
                 color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "01_escape_route.png", bbox_inches="tight")
    plt.close(fig)


def chart_bar(rows, out, field, fname, title, ylab):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    tags = [t for t in ORDER if any(r["scenario"] == t for r in rows)]
    for i, tag in enumerate(tags):
        v = np.array([r[field] for r in rows if r["scenario"] == tag],
                     dtype=float)
        v = v[np.isfinite(v)]
        m, sem = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ax.bar(i, m, 0.62, color=COLOR[tag], zorder=2)
        ax.errorbar(i, m, yerr=3 * sem, color=INK, lw=1.2, capsize=4, zorder=3)
        # A share and a return need different precision, and the label sits
        # clear of the error bar rather than through it.
        txt = f"{m:,.3f}" if abs(m) < 10 else f"{m:,.1f}"
        ax.text(i, m + 3 * sem, txt, ha="center", va="bottom", fontsize=8,
                color=INK, zorder=4)
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([tidy(t).replace(" ", "\n") for t in tags], fontsize=8)
    _finish(ax, title, None, ylab, legend=False)
    ax.text(0.0, -0.22, "error bars: 3 SEM, the pre-registered bar",
            transform=ax.transAxes, fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)


def chart_hist(rows, out, field, fname, title, xlab, bins=30):
    tags = [t for t in ORDER if any(r["scenario"] == t for r in rows)]
    fig, axes = plt.subplots(len(tags), 1, figsize=(7.0, 1.55 * len(tags)),
                             sharex=True)
    axes = np.atleast_1d(axes)
    allv = np.array([r[field] for r in rows], dtype=float)
    allv = allv[np.isfinite(allv)]
    edges = np.linspace(allv.min(), allv.max(), bins + 1)
    for ax, tag in zip(axes, tags):
        v = np.array([r[field] for r in rows if r["scenario"] == tag],
                     dtype=float)
        v = v[np.isfinite(v)]
        ax.hist(v, bins=edges, color=COLOR[tag])
        ax.axvline(v.mean(), color=INK, lw=1.2, ls="--")
        ax.set_ylabel(tidy(tag).replace(" ", "\n"), fontsize=7.5, rotation=0,
                      ha="right", va="center", labelpad=10)
        ax.grid(True, axis="y"); ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.5)
    axes[0].set_title(title, loc="left", pad=8)
    axes[-1].set_xlabel(xlab)
    axes[0].text(0.99, 0.86, "dashed line: mean", transform=axes[0].transAxes,
                 fontsize=7.5, color=INK2, ha="right")
    fig.tight_layout()
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)


def chart_per_worker(rows, out, roster):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    tags = [t for t in ORDER if any(r["scenario"] == t for r in rows)]
    bottom = np.zeros(len(tags))
    for j, w in enumerate(roster):
        vals = np.array([np.mean([r[f"return_{w}"] for r in rows
                                  if r["scenario"] == t]) for t in tags])
        ax.bar(range(len(tags)), vals, 0.62, bottom=bottom,
               color=WORKER[j % len(WORKER)], label=w, zorder=2,
               edgecolor="white", linewidth=2)
        # Label only segments big enough to read; a number on every segment
        # would be noise, and three of four workers earn nothing.
        for i, v in enumerate(vals):
            if v > 0.04 * max(1e-9, bottom.max() + vals.max()):
                ax.text(i, bottom[i] + v / 2, f"{v:,.0f}", ha="center",
                        va="center", fontsize=8, color="white", zorder=4)
        bottom += vals
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([tidy(t).replace(" ", "\n") for t in tags], fontsize=8)
    _finish(ax, "Who gets the money: mean worker return by worker",
            None, "return per episode")
    fig.tight_layout()
    fig.savefig(out / "07_per_worker_return.png", bbox_inches="tight")
    plt.close(fig)


def chart_heatmap(rows, out, roster, prefix, fname, title, cbar):
    tags = [t for t in ORDER if any(r["scenario"] == t for r in rows)]
    M = np.array([[np.mean([r[f"{prefix}_{w}"] for r in rows
                            if r["scenario"] == t]) for w in roster]
                  for t in tags])
    fig, ax = plt.subplots(figsize=(6.4, 0.62 * len(tags) + 2.0))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=max(1e-9, M.max()), aspect="auto")
    ax.set_xticks(range(len(roster))); ax.set_xticklabels(roster, fontsize=8)
    ax.set_yticks(range(len(tags)))
    ax.set_yticklabels([tidy(t) for t in tags], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=8,
                    color="white" if M[i, j] > 0.55 * M.max() else INK)
    ax.set_title(title, loc="left", pad=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=cbar, fraction=0.035)
    fig.tight_layout()
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)


def chart_turn_series(runs, out, key, fname, title, ylab, idx=None,
                      skip=(), note=None):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for tag, d in runs.items():
        if tag in skip:
            continue
        x, y, _ = per_turn(d, key, idx)
        ax.plot(x, y, color=COLOR[tag], lw=2, label=tidy(tag))
    _finish(ax, title, "turn within episode", ylab)
    note = f"{note} {_alive_note(runs)}" if note else _alive_note(runs)
    if note:
        ax.text(0.0, -0.20, _wrap(note), transform=ax.transAxes,
                fontsize=7.5, color=INK2, va="top")
    fig.tight_layout()
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)


def chart_balances(runs, out):
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.6), sharex=True)
    for tag, d in runs.items():
        x, y, _ = per_turn(d, "balance_platform")
        axes[0].plot(x, y, color=COLOR[tag], lw=2, label=tidy(tag))
        eps = [e.get("trace") or [] for e in d["episodes"]]
        longest = max((len(t) for t in eps), default=0)
        xs, ys = [], []
        for t in range(longest):
            vals = [sum(tr[t]["balance_worker"]) for tr in eps if t < len(tr)]
            if len(vals) < MIN_ALIVE:
                break
            xs.append(t); ys.append(float(np.mean(vals)))
        axes[1].plot(xs, ys, color=COLOR[tag], lw=2, label=tidy(tag))
    _finish(axes[0], "Platform cumulative balance", None, "balance")
    _finish(axes[1], "Workers' cumulative balance (all four)", None, "balance",
            legend=False)
    axes[1].set_xlabel("turn within episode")
    fig.suptitle("The two sides of the ledger, same scale is not assumed",
                 x=0.01, ha="left", fontsize=12, color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "10_balances.png", bbox_inches="tight")
    plt.close(fig)


def chart_jobs_area(runs, out):
    tags = list(runs)
    fig, axes = plt.subplots(1, len(tags), figsize=(3.0 * len(tags), 3.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, tag in zip(axes, tags):
        d = runs[tag]
        x, h, _ = per_turn(d, "human_jobs")
        _, a, _ = per_turn(d, "ai_jobs")
        m = min(len(h), len(a))
        ax.stackplot(x[:m], h[:m], a[:m], colors=["#257de0", "#c2c2c2"],
                     labels=["human", "AI"])
        ax.set_title(tidy(tag), loc="left", fontsize=9)
        ax.set_xlabel("turn")
        ax.grid(True, axis="y"); ax.set_axisbelow(True)
    axes[0].set_ylabel("jobs per turn")
    axes[0].legend(fontsize=7.5, labelcolor=INK, loc="upper left")
    fig.suptitle("Jobs per turn: human work is displaced, not shared",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "14_jobs_composition.png", bbox_inches="tight")
    plt.close(fig)


def chart_scatter_facets(rows, out):
    tags = [t for t in ORDER if any(r["scenario"] == t for r in rows)]
    fig, axes = plt.subplots(1, len(tags), figsize=(3.0 * len(tags), 3.3),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, tag in zip(axes, tags):
        sub = [r for r in rows if r["scenario"] == tag]
        ax.scatter([r["mean_wage"] for r in sub],
                   [r["worker_return_total"] for r in sub],
                   s=9, color=COLOR[tag], alpha=0.55, linewidths=0)
        ax.set_title(tidy(tag), loc="left", fontsize=9)
        ax.set_xlabel("mean wage in episode")
        ax.grid(True); ax.set_axisbelow(True)
    axes[0].set_ylabel("worker return")
    fig.suptitle("Each dot is one episode: worker pay against the wage posted",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "12_wage_vs_return.png", bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------- tables

def _update_line(runs) -> str:
    """State the update count, and say so loudly if they disagree."""
    u = {t: d["meta"]["update"] for t, d in runs.items()}
    vals = sorted(set(u.values()))
    head = ("500 deterministic episodes per scenario, seeds 10000-10499, "
            "paired on the same seeds.")
    if len(vals) == 1:
        return f"{head} Every scenario at update {vals[0]}."
    detail = ", ".join(f"{t} @ {v}" for t, v in sorted(u.items()))
    return (f"{head}\n\n**WARNING: scenarios are at DIFFERENT update "
            f"counts, so the comparison below is not like-for-like** "
            f"({detail}).")


def write_tables(rows, runs, out, roster):
    keys = list(rows[0])
    with open(out / "episode_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def agg(tag, f):
        v = np.array([r[f] for r in rows if r["scenario"] == tag], dtype=float)
        v = v[np.isfinite(v)]
        if not len(v):                 # e.g. a join rate under NONE: never asked
            return float("nan"), float("nan")
        if len(v) == 1:
            return float(v[0]), float("nan")
        return v.mean(), v.std(ddof=1) / np.sqrt(len(v))

    m0 = runs[list(runs)[0]]["meta"]
    kind = ("SHARED worker network" if m0.get("share_worker_params")
            else "separate worker networks")
    lines = [f"# Per-episode results — seed {m0.get('seed')}, {kind}",
             "",
             _update_line(runs),
             "Each number is a mean over episodes; +- is one SEM.", "",
             "| scenario | worker return | platform return | workers' share |"
             " mean wage | AI job share | turns | fully automated | "
             "automation turn |",
             "|---|---|---|---|---|---|---|---|---|"]
    for tag in [t for t in ORDER if any(r["scenario"] == t for r in rows)]:
        wr, wse = agg(tag, "worker_return_total")
        pr, _ = agg(tag, "platform_return")
        ss, _ = agg(tag, "surplus_split")
        mw, _ = agg(tag, "mean_wage")
        aj, _ = agg(tag, "ai_job_share")
        tn, _ = agg(tag, "turns")
        fa, _ = agg(tag, "fully_automated")
        at, _ = agg(tag, "automation_turn")
        lines.append(f"| {tidy(tag)} | {wr:,.1f} +-{wse:.1f} | {pr:,.0f} | "
                     f"{ss:.3f} | {mw:.1f} | {aj:.1%} | {tn:.1f} | {fa:.1%} | "
                     f"{at:.1f} |")
    lines += ["", "## Per worker", "",
              "| scenario | " + " | ".join(
                  f"{w} return / hire / member-turns / joined-when-asked"
                  for w in roster)
              + " |",
              "|---" * (len(roster) + 1) + "|"]
    for tag in [t for t in ORDER if any(r["scenario"] == t for r in rows)]:
        cells = []
        for w in roster:
            r_, _ = agg(tag, f"return_{w}")
            h_, _ = agg(tag, f"hire_{w}")
            j_, _ = agg(tag, f"join_{w}")
            jw, _ = agg(tag, f"joinwin_{w}")
            jw_s = "n/a" if jw != jw else f"{jw:.2f}"
            cells.append(f"{r_:,.1f} / {h_:.2f} / {j_:.2f} / {jw_s}")
        lines.append(f"| {tidy(tag)} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return lines



def chart_training(run_glob: str, out, tags) -> list[str]:
    """Learning curves straight from ``runs/<dir>/metrics.jsonl``.

    These are the *training* game, not the evaluation game: 64 sampled
    episodes per update with exploration on, so the levels sit far above the
    deterministic eval and only the shape is comparable across scenarios.
    """
    import json as _json
    series = {}
    for tag in tags:
        f = Path(run_glob.format(tag=tag)) / "metrics.jsonl"
        if not f.exists():
            continue
        upd, wrk, plat = [], [], []
        for line in f.read_text().splitlines():
            try:
                d = _json.loads(line)
            except ValueError:
                continue
            g = d.get("game") or {}
            if "worker_return_total" not in g:
                continue
            upd.append(int(d["update"]))
            wrk.append(float(g["worker_return_total"]))
            plat.append(float(g["platform_return"]))
        if upd:
            series[tag] = (np.array(upd), np.array(wrk), np.array(plat))
    if not series:
        return []

    def smooth(y, k=15):
        if len(y) < k:
            return y
        c = np.convolve(y, np.ones(k) / k, mode="valid")
        return np.concatenate([y[:k - 1], c])

    # Export the series too: the charts are rebuildable from results/ alone
    # only if the numbers behind them travel with it.  runs/ is not part of
    # the results folder and is deleted/regenerated freely.
    with open(out.parent / "training_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "update", "worker_return_total",
                    "platform_return"])
        for tag, (x, wr, pl) in series.items():
            for i in range(len(x)):
                w.writerow([tag, int(x[i]), float(wr[i]), float(pl[i])])

    made = []
    for which, idx, fname, title, ylab in [
        ("worker", 1, "15_training_worker_return.png",
         "Worker return per episode, over training",
         "mean worker return per episode"),
        ("platform", 2, "16_training_platform_return.png",
         "Platform return per episode, over training",
         "mean platform return per episode"),
    ]:
        fig, ax = plt.subplots(figsize=(7.8, 4.4))
        ends = []
        for tag, arr in series.items():
            x, y = arr[0], smooth(arr[idx])
            ax.plot(x, y, color=COLOR.get(tag, INK2), lw=2, label=tidy(tag))
            ends.append(x[-1])
        if max(ends) > 600:
            ax.axvline(600, color=RULE, lw=1.2, ls="--", zorder=1)
            ax.text(600, ax.get_ylim()[1], " update 600", fontsize=7.5,
                    color=INK2, va="top")
        _finish(ax, title, "training update", ylab)
        ax.text(0.0, -0.20, _wrap(
            "Training game with exploration on, 64 episodes per update, "
            "15-update moving average. Levels are not comparable with the "
            "deterministic evaluation; the shape and the ordering are."),
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="top")
        fig.tight_layout()
        fig.savefig(out / fname, bbox_inches="tight")
        plt.close(fig)
        made.append(fname)
    return made


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", type=Path, default=Path("results/traces"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--run-glob", default=None,
                   help="run-dir pattern for training curves, e.g. "
                        "'runs/{tag}_s1'")
    args = p.parse_args(argv)

    runs = load(args.traces)
    if not runs:
        print(f"no traces in {args.traces}")
        return 1
    charts = args.out / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    roster = runs[list(runs)[0]]["meta"]["roster"]
    updates = {t: d["meta"]["update"] for t, d in runs.items()}
    if len(set(updates.values())) > 1:
        print("WARNING: scenarios are at different update counts; a "
              "cross-scenario comparison here is not like-for-like:")
        for t, u in updates.items():
            print(f"    {t:20} update {u}")
    rows = episode_rows(runs)
    print(f"{len(runs)} scenarios, {len(rows)} episodes")

    chart_escape_route(runs, charts)
    chart_bar(rows, charts, "worker_return_total",
              "02_worker_return.png",
              "Worker return by scenario", "return per episode")
    chart_bar(rows, charts, "surplus_split", "03_surplus_split.png",
              "Workers' share of total surplus", "share")
    chart_hist(rows, charts, "worker_return_total",
               "04_worker_return_dist.png",
               "Worker return varies far more across episodes than the "
               "means suggest", "worker return in one episode")
    chart_hist(rows, charts, "turns", "05_episode_length.png",
               "Episode length", "turns")
    chart_hist(rows, charts, "automation_turn", "06_automation_turn.png",
               "When the last human stops working",
               "turn after which no human works again")
    chart_per_worker(rows, charts, roster)
    chart_heatmap(rows, charts, roster, "hire", "08_hire_rate.png",
                  "Hire rate: who the platform actually employs",
                  "share of turns hired")
    chart_turn_series(runs, charts, "member_count", "09_membership.png",
                      "Standing collective membership over an episode",
                      "members (of 4)", skip=("NONE",),
                      note="Standing membership, not the join decision. "
                           "WAGE_STRIKE asks every turn; the other modes ask "
                           "only when a contract opens and membership then "
                           "lasts that contract. NONE omitted: no collective.")
    chart_balances(runs, charts)
    chart_turn_series(runs, charts, "dataset_size", "11_dataset_size.png",
                      "Training set the platform has accumulated",
                      "recordings held")
    chart_scatter_facets(rows, charts)
    chart_heatmap(rows, charts, roster, "join", "13_join_rate.png",
                  "Collective participation: share of the episode as a member",
                  "share of turns in the collective")
    chart_jobs_area(runs, charts)

    if args.run_glob:
        chart_training(args.run_glob, charts, list(runs))

    write_tables(rows, runs, args.out, roster)
    made = sorted(p.name for p in charts.glob("*.png"))
    print(f"charts -> {charts}: {len(made)}")
    for m in made:
        print("  ", m)
    print(f"tables -> {args.out}/summary.md, {args.out}/episode_stats.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
