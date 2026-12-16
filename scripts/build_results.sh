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

# The two deliverable sweeps. seed1_separate (the 600-update build of the
# same config as seed1_converged1500) was removed: its numbers were
# superseded, and keeping it invited quoting a refuted result.
build seed1_converged1500 "runs/%s_s1/ckpt_final.pt" "runs/{tag}_s1"
build seed1_shared        "runs/%s_sh1/ckpt_final.pt" "runs/{tag}_sh1"


say "=== BUILD-RESULTS DONE ==="
