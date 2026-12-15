#!/usr/bin/env python3
"""Charts and a table from ``reports/curve.json``.

Two questions, two charts: does the AI get better as more traces are bought
(``curve.png``), and does the aptitude of the worker who produced them change
what they are worth (``aptitude.png``).

    python scripts/plot_curve.py
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lander.viz import SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, tidy
import matplotlib.pyplot as plt


def load(path):
    with open(path) as fh:
        return json.load(fh)


def aggregate(rows):
    """Average the training seeds inside each (worker, n) cell."""
    cells = defaultdict(list)
    for r in rows:
        if r["kind"] == "ai":
            cells[(r["worker"], r["n_demos"])].append(r)
    out = {}
    for (w, n), rs in cells.items():
        m = np.array([r["mean_reward"] for r in rs])
        out[(w, n)] = {
            "mean": float(m.mean()),
            "sem": float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else 0.0,
            "spread": float(m.max() - m.min()),
            "success": float(np.mean([r["success_rate"] for r in rs])),
            "landing": float(np.mean([r["landing_rate"] for r in rs])),
            "within_std": float(np.mean([r["std_reward"] for r in rs])),
            "n_pairs": rs[0]["n_pairs"],
            "n_fits": len(rs),
        }
    return out


def plot_curve(data, cells, out_path):
    rows = data["rows"]
    workers = [r for r in rows if r["kind"] == "worker"]
    workers.sort(key=lambda r: r["aptitude"])
    random_row = next(r for r in rows if r["policy"] == "random")
    sizes = sorted({n for (_, n) in cells})

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for i, w in enumerate(workers):
        name = w["policy"]
        color = SERIES[i % len(SERIES)]
        xs = [n for n in sizes if (name, n) in cells]
        if not xs:
            continue
        ys = np.array([cells[(name, n)]["mean"] for n in xs])
        es = np.array([cells[(name, n)]["sem"] for n in xs])
        label = f"{name} ({w['mean_reward']:.0f})"
        ax.plot(xs, ys, color=color, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.0, label=label, zorder=3)
        if es.max() > 0:
            ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.15,
                            linewidth=0, zorder=2)
        # The worker's own score on the same jobs: the ceiling for its data.
        ax.axhline(w["mean_reward"], color=color, linewidth=1.0, alpha=0.35,
                   linestyle=(0, (1, 3)), zorder=1)

        ys2 = [cells[(name, n)]["success"] * 100 for n in xs]
        ax2.plot(xs, ys2, color=color, marker="o", markersize=5,
                 markeredgecolor="white", markeredgewidth=1.0, label=label, zorder=3)
        ax2.axhline(w["success_rate"] * 100, color=color, linewidth=1.0,
                    alpha=0.35, linestyle=(0, (1, 3)), zorder=1)

    for a, yval, text in (
        (ax, random_row["mean_reward"], f"random actions ({random_row['mean_reward']:.0f})"),
        (ax2, random_row["success_rate"] * 100, "random actions"),
    ):
        a.axhline(yval, color=TEXT_SECONDARY, linewidth=1.2, linestyle="--",
                  alpha=0.7, zorder=1)
        a.annotate(text, xy=(sizes[-1], yval), xytext=(0, 5),
                   textcoords="offset points", fontsize=8, color=TEXT_SECONDARY,
                   ha="right")

    ax.set_xscale("log")
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel("work traces purchased")
    ax.set_ylabel("mean episode reward")
    ax.set_title("What bought traces are worth")
    tidy(ax)

    ax2.set_xscale("log")
    ax2.set_xticks(sizes, [str(s) for s in sizes])
    ax2.set_xlabel("work traces purchased")
    ax2.set_ylabel("successful landings (%)")
    ax2.set_ylim(-3, 103)
    ax2.set_title("Landings at or above reward 200")
    tidy(ax2)

    fig.suptitle("Behaviour cloning on LunarLander: AI performance against traces purchased",
                 fontsize=13, fontweight="semibold", color=TEXT_PRIMARY, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.17, 1, 0.94))

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6),
               bbox_to_anchor=(0.5, 0.055),
               title="trained on traces from (worker's own mean reward)",
               title_fontsize=9)
    fig.text(0.02, 0.015,
             f"Dotted rule: the worker's own score on the same {data['config']['eval_seeds']} "
             f"held-out jobs. Band: \u00b11 SEM over {data['config']['train_seeds']} training seeds.",
             fontsize=8, color=TEXT_SECONDARY, ha="left")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_aptitude(data, cells, out_path):
    rows = data["rows"]
    workers = sorted([r for r in rows if r["kind"] == "worker"],
                     key=lambda r: r["aptitude"])
    sizes = sorted({n for (_, n) in cells})
    show = [n for n in (sizes[0], sizes[len(sizes) // 2], sizes[-1])]

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for i, n in enumerate(show):
        xs, ys, es = [], [], []
        for w in workers:
            key = (w["policy"], n)
            if key in cells:
                xs.append(w["mean_reward"])
                ys.append(cells[key]["mean"])
                es.append(cells[key]["sem"])
        if not xs:
            continue
        color = SERIES[i % len(SERIES)]
        ax.errorbar(xs, ys, yerr=es, color=color, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.0, capsize=0,
                    elinewidth=1.0, label=f"{n} traces", zorder=3)

    lo = min(w["mean_reward"] for w in workers)
    hi = max(w["mean_reward"] for w in workers)
    ax.plot([lo, hi], [lo, hi], color=TEXT_SECONDARY, linestyle="--",
            linewidth=1.0, alpha=0.6, zorder=1)
    ax.annotate("AI matches its teacher", xy=(hi, hi), xytext=(-6, 6),
                textcoords="offset points", fontsize=8, color=TEXT_SECONDARY,
                ha="right")

    ax.set_xlabel("worker's own mean episode reward (aptitude)")
    ax.set_ylabel("AI mean episode reward")
    ax.set_title("Does whose traces you buy matter?")
    ax.legend(loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def write_table(data, cells, out_path):
    rows = data["rows"]
    workers = {r["policy"]: r for r in rows if r["kind"] == "worker"}
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["worker", "worker_mean_reward", "n_demos", "n_pairs",
                    "ai_mean_reward", "sem_over_fits", "spread_over_fits",
                    "within_run_std", "landing_rate", "success_rate", "n_fits"])
        for (name, n), c in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            w.writerow([name, f"{workers[name]['mean_reward']:.2f}", n, c["n_pairs"],
                        f"{c['mean']:.2f}", f"{c['sem']:.2f}", f"{c['spread']:.2f}",
                        f"{c['within_std']:.2f}", f"{c['landing']:.3f}",
                        f"{c['success']:.3f}", c["n_fits"]])
    print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curve", default="reports/curve.json")
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args()

    apply_style()
    data = load(args.curve)
    cells = aggregate(data["rows"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_curve(data, cells, out / "curve.png")
    plot_aptitude(data, cells, out / "aptitude.png")
    write_table(data, cells, out / "curve.csv")


if __name__ == "__main__":
    main()
