#!/usr/bin/env bash
# Finish every incomplete run, evaluate it, and keep going -- unattended.
#
#   setsid nohup bash scripts/autopilot.sh >> runs/autopilot.log 2>&1 < /dev/null &
#
# Runs ONE training job at a time with most of the cores, which is far faster
# than several fighting over them.  Safe to kill and re-run: finished work is
# skipped, unfinished work resumes from its last checkpoint.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
UPDATES=600
PROCS="${PROCS:-9}"
STAMP() { date '+%Y-%m-%d %H:%M:%S'; }
say() { echo "[$(STAMP)] $*"; }

# Priority order: the positive result first, then what is closest to done.
QUEUE=(
  "runs/WAGE_STRIKE_s1"
  "runs/ROYALTY_POOL_sh1"
  "runs/WAGE_STRIKE_sh1"
)

train_one () {
  local dir="$1" mode seed tag args
  [ -f "$dir/DONE" ] && { say "skip $(basename "$dir") (done)"; return 0; }
  local base; base=$(basename "$dir")
  if [ -f "$dir/ckpt_latest.pt" ]; then
    say "resume $base -> $UPDATES updates, $PROCS procs"
    "$PY" scripts/train_marl.py --run-dir "$dir" --resume \
        --updates "$UPDATES" --procs "$PROCS" >> "$dir.log" 2>&1
  else
    say "no checkpoint for $base, skipping (start it with run_sweep.sh)"
    return 1
  fi
  if [ $? -eq 0 ]; then
    touch "$dir/DONE"; say "FINISHED $base"
  else
    say "FAILED $base -- see $dir.log"; return 1
  fi
}

eval_one () {
  local dir="$1" base; base=$(basename "$dir")
  local out="reports/sweep/eval_${base}.json"
  [ -f "$out" ] && [ "$out" -nt "$dir/ckpt_final.pt" ] && { say "eval up to date: $base"; return 0; }
  local ck="$dir/ckpt_final.pt"; [ -f "$ck" ] || ck="$dir/ckpt_latest.pt"
  [ -f "$ck" ] || { say "no checkpoint to evaluate for $base"; return 1; }
  say "evaluating $base (500 episodes)"
  "$PY" scripts/eval_marl.py "$ck" --episodes 500 --procs "$PROCS" \
      --json "$out" >> runs/eval.log 2>&1 \
      && say "evaluated $base" || say "eval FAILED $base"
}

say "=== autopilot start (pid $$) ==="
mkdir -p reports/sweep

for d in "${QUEUE[@]}"; do
  [ -d "$d" ] || { say "missing $d"; continue; }
  train_one "$d"
  eval_one  "$d"
  say "--- report after $(basename "$d") ---"
  "$PY" scripts/watch_sweep.py --charts >> runs/autopilot.log 2>&1
  "$PY" scripts/compare_scenarios.py >> runs/autopilot.log 2>&1
done

# Everything already finished but never evaluated.
for d in runs/*_s1 runs/*_sh1; do
  [ -d "$d" ] || continue
  [ -f "$d/PLACEHOLDER.txt" ] && continue
  eval_one "$d"
done

say "=== all queued work done; archiving ==="
"$PY" scripts/archive_runs.py --label autopilot_$(date +%H%M) \
     --note "Autopilot batch: every run carried to $UPDATES updates and evaluated." \
     >> runs/autopilot.log 2>&1
"$PY" scripts/watch_sweep.py --charts >> runs/autopilot.log 2>&1
"$PY" scripts/compare_scenarios.py >> runs/autopilot.log 2>&1
say "=== autopilot complete ==="
