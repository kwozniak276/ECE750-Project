#!/usr/bin/env bash
# Phase 2: attack the two things that could overturn the negative result.
#
#   setsid nohup bash scripts/autopilot2.sh >> runs/autopilot2.log 2>&1 < /dev/null &
#
# 1. CONVERGENCE. Every conclusion compares scenarios at update 600. If the
#    returns are still drifting there, 600 is an arbitrary stopping point.
#    WAGE_STRIKE was still falling at 600 (709 -> 353 and going), so this is
#    a real worry, not a formality. Extend the baseline and the two most
#    extreme modes to 1500 and see whether the gaps are stable.
# 2. REPLICATION. Everything rests on one seed. Re-run all five scenarios at
#    seed 2 with separate worker networks (the primary parameterization).
#
# One job at a time with most of the cores. Safe to kill and re-run.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
PROCS="${PROCS:-9}"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

extend () {                      # extend <run-dir> <updates>
  local dir="$1" n="$2" base; base=$(basename "$dir")
  [ -f "$dir/ckpt_latest.pt" ] || { say "no checkpoint: $base"; return 1; }
  local at; at=$("$PY" -c "import torch;print(torch.load('$dir/ckpt_latest.pt',map_location='cpu',weights_only=False).get('update',0))" 2>/dev/null)
  [ "${at:-0}" -ge "$n" ] && { say "skip $base (already at $at)"; return 0; }
  say "extend $base: $at -> $n updates"
  "$PY" scripts/train_marl.py --run-dir "$dir" --resume --updates "$n" \
      --procs "$PROCS" >> "$dir.log" 2>&1 \
    && say "extended $base to $n" || { say "FAILED extending $base"; return 1; }
  "$PY" scripts/eval_marl.py "$dir/ckpt_final.pt" --episodes 500 --procs "$PROCS" \
      --json "reports/sweep/eval_${base}.json" >> runs/eval.log 2>&1 \
    && say "re-evaluated $base at $n"
}

say "=== phase 2 start (pid $$) ==="

say "--- part 1: convergence, 600 -> 1500 updates ---"
for d in runs/NONE_s1 runs/WAGE_STRIKE_s1 runs/ROYALTY_POOL_s1; do
  extend "$d" 1500
  "$PY" scripts/compare_scenarios.py >> runs/autopilot2.log 2>&1
done
"$PY" scripts/watch_sweep.py --charts >> runs/autopilot2.log 2>&1
say "--- convergence part done ---"

say "--- part 2: replication at seed 2, separate worker networks ---"
rm -rf runs/NONE_s2 runs/DATA_STRIKE_s2 runs/COORDINATED_ENTRY_s2 \
       runs/ROYALTY_POOL_s2 runs/WAGE_STRIKE_s2
SEEDS=2 CONCURRENCY=1 PROCS="$PROCS" UPDATES=600 \
  bash scripts/run_sweep.sh >> runs/autopilot2.log 2>&1
for m in NONE DATA_STRIKE COORDINATED_ENTRY ROYALTY_POOL WAGE_STRIKE; do
  d="runs/${m}_s2"
  [ -f "$d/ckpt_final.pt" ] || continue
  "$PY" scripts/eval_marl.py "$d/ckpt_final.pt" --episodes 500 --procs "$PROCS" \
      --json "reports/sweep/eval_${m}_s2.json" >> runs/eval.log 2>&1 \
    && say "evaluated ${m}_s2"
done

"$PY" scripts/watch_sweep.py --charts >> runs/autopilot2.log 2>&1
"$PY" scripts/compare_scenarios.py >> runs/autopilot2.log 2>&1
"$PY" scripts/archive_runs.py --label phase2_$(date +%H%M) \
     --note "Convergence extension to 1500 updates, plus seed-2 replication." \
     >> runs/autopilot2.log 2>&1
say "=== phase 2 complete ==="
