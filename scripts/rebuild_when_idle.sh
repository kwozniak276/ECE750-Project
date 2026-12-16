#!/usr/bin/env bash
# Wait for a training pid to exit, then rebuild every results folder.
#
#   setsid nohup bash scripts/rebuild_when_idle.sh <pid> >> runs/rebuild.log 2>&1 &
#
# Tracing competes with training for cores, and the handoff records that
# running both at once dropped throughput to 3.5 ep/s.  So this waits.
set -u
cd "$(dirname "$0")/.."
PID="${1:?usage: rebuild_when_idle.sh <pid>}"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
say "waiting on pid $PID before rebuilding results"
while kill -0 "$PID" 2>/dev/null; do sleep 30; done
say "pid $PID has exited; rebuilding"
bash scripts/build_results.sh
say "=== REBUILD DONE ==="
