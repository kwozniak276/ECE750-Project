"""Snapshot finished runs with enough metadata to analyse them months later.

    .venv/bin/python scripts/archive_runs.py --label seed1_separate_weights \
        --note "First full sweep. One network per worker."

Copies each run's config, metrics, final checkpoint and eval into
``reports/archive/<date>_<label>/`` and writes a MANIFEST.md recording the
constants, the surrogate, the code state and the headline numbers.  Nothing is
moved or deleted; the live runs/ directory is untouched.
"""
from __future__ import annotations
import argparse, json, re, shutil, subprocess, sys
from datetime import date
from pathlib import Path
import numpy as np

RUN_RE = re.compile(r"^(?P<mode>[A-Z_]+)_(?P<tag>s|sh|roy)(?P<seed>\d+)$")
KEEP = ("config.json", "metrics.jsonl", "ckpt_final.pt", "ckpt_latest.pt", "DONE")


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:
        return "(unavailable)"


def last_metrics(run: Path) -> dict:
    p = run / "metrics.jsonl"
    if not p.exists():
        return {}
    rows = [l for l in p.read_text().splitlines() if l.strip()]
    for line in reversed(rows):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="short name for this batch")
    ap.add_argument("--note", default="", help="why this batch exists")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dest", default="reports/archive")
    ap.add_argument("--only-finished", action="store_true", default=True)
    a = ap.parse_args()

    dest = Path(a.dest) / f"{date.today().isoformat()}_{a.label}"
    dest.mkdir(parents=True, exist_ok=True)

    runs = []
    for d in sorted(Path(a.runs).glob("*/")):
        if not RUN_RE.match(d.name):
            continue
        if (d / "PLACEHOLDER.txt").exists():
            continue
        if a.only_finished and not (d / "DONE").exists():
            print(f"  skip {d.name} (not finished)")
            continue
        runs.append(d)
    if not runs:
        print("nothing to archive")
        return

    lines = [f"# {a.label}", "", f"Archived {date.today().isoformat()}.", ""]
    if a.note:
        lines += [a.note, ""]

    cfg0 = json.loads((runs[0] / "config.json").read_text())
    lines += ["## Code and data state", "",
              f"- git HEAD: `{sh('git rev-parse --short HEAD') or 'not a repo / uncommitted'}`",
              f"- uncommitted files: {len(sh('git status --porcelain').splitlines())}",
              f"- surrogate calibration: `{cfg0.get('calibration')}`",
              f"- surrogate curve: `{cfg0.get('curve')}`",
              f"- mixing rule: `{cfg0.get('mixing')}`",
              f"- roster: {cfg0.get('roster')}",
              f"- shared worker params: **{cfg0.get('share_worker_params')}**",
              f"- updates x episodes: {cfg0.get('updates')} x {cfg0.get('episodes_per_update')}",
              f"- horizon: {cfg0.get('horizon_mode')} {cfg0.get('horizon')}, "
              f"gae lambda {cfg0.get('gae_lambda')}, lr {cfg0.get('lr')}",
              f"- game overrides: `{cfg0.get('game_overrides')}`", ""]

    try:
        from labor import GameConfig
        g = GameConfig()
        lines += ["## GameConfig constants in force", "", "```"]
        for f in ("n_workers", "jobs_per_turn", "gross_revenue", "min_wage",
                  "worker_cost", "ai_cost", "train_cost_per_sample",
                  "payment_mode", "contract_duration", "max_ai_tests",
                  "termination_prob", "wage_options", "lump_sum_options",
                  "royalty_options", "recording_options"):
            lines.append(f"{f} = {getattr(g, f)}")
        lines += ["```", ""]
    except Exception as e:                                # pragma: no cover
        lines += [f"(could not read GameConfig: {e})", ""]

    lines += ["## Runs", "",
              "| run | updates | platform | workers | split | AI share | dataset | purity |",
              "|---|---|---|---|---|---|---|---|"]
    for d in runs:
        out = dest / d.name
        out.mkdir(exist_ok=True)
        for f in KEEP:
            if (d / f).exists():
                shutil.copy2(d / f, out / f)
        log = Path(a.runs) / f"{d.name}.log"
        if log.exists():
            shutil.copy2(log, dest / log.name)
        for ev in Path("reports/sweep").glob(f"eval_{d.name}.json"):
            shutil.copy2(ev, out / ev.name)
        m = last_metrics(d)
        gm = m.get("game", {})
        lines.append(
            f"| {d.name} | {m.get('update','?')} | {gm.get('platform_return',float('nan')):.0f} "
            f"| {gm.get('worker_return_total',float('nan')):.1f} "
            f"| {gm.get('surplus_split',float('nan')):.3f} "
            f"| {100*gm.get('ai_job_share',float('nan')):.1f}% "
            f"| {gm.get('dataset_size',float('nan')):.1f} "
            f"| {gm.get('dataset_purity',float('nan')):.3f} |")
        print(f"  archived {d.name}")

    lines += ["", "## Reading these numbers", "",
              "The table above is the LAST TRAINING UPDATE, which is not evidence.",
              "Use the `eval_*.json` beside each run: deterministic argmax play on",
              "shared episode seeds, with every hand-coded policy pair on the same",
              "seeds for comparison. `scripts/compare_scenarios.py` reduces them to",
              "the pre-registered criteria in `sandbox/plan/EVALUATION.md`.", ""]
    (dest / "MANIFEST.md").write_text("\n".join(lines) + "\n")
    print(f"\n-> {dest}/MANIFEST.md")


if __name__ == "__main__":
    main()
