#!/usr/bin/env bash
# Rebuild results/ for every sweep that has finished checkpoints.
#
#   setsid nohup bash scripts/build_results.sh >> runs/build_results.log 2>&1 &
#
# One folder per sweep, each self-contained: traces, charts, tables.  A sweep
# is only built from checkpoints that are all at the same update count --
# mixing update counts across scenarios is what makes a comparison lie.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MODES="NONE DATA_STRIKE COORDINATED_ENTRY ROYALTY_POOL WAGE_STRIKE"
say() { echo "[$(date '+%H:%M:%S')] $*"; }

build () {            # build <name> <ckpt-pattern> <run-glob> [modes...]
  local name="$1" ckpt="$2" runs="$3"; shift 3
  local modes="${*:-$MODES}" d
  say "=== $name ==="
  mkdir -p "results/$name/traces"
  for m in $modes; do
    d=$(printf "$ckpt" "$m")
    [ -f "$d" ] || { say "skip $m (no $d)"; continue; }
    [ -f "results/$name/traces/trace_${m}.json.gz" ] && { say "have $m"; continue; }
    $PY scripts/trace_episodes.py "$d" --tag "$m" --episodes 500 --procs 6 \
        --out "results/$name/traces" || say "FAILED tracing $m"
  done
  $PY scripts/make_results.py --traces "results/$name/traces" \
      --out "results/$name" --run-glob "$runs" || say "FAILED charts $name"
}

A=reports/archive/2026-12-15_seed1_separate_weights
build seed1_separate "$A/%s_s1/ckpt_final.pt" "runs/{tag}_s1"
build seed1_shared   "runs/%s_sh1/ckpt_final.pt" "runs/{tag}_sh1"

# The convergence extension covers only these three scenarios -- the other
# two were never extended, so naming them here would silently mix a
# 600-update run into a 1500-update comparison.  That is the one mistake
# this whole folder exists to avoid.
build seed1_converged1500 "runs/%s_s1/ckpt_final.pt" "runs/{tag}_s1" \
      NONE WAGE_STRIKE ROYALTY_POOL

# Seed 2 is autopilot2 part 2; these are skipped until its checkpoints exist.
build seed2_separate "runs/%s_s2/ckpt_final.pt" "runs/{tag}_s2"
say "=== BUILD-RESULTS DONE ==="
