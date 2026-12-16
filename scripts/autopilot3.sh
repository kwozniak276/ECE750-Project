#!/usr/bin/env bash
# Finish the convergence set: extend the two scenarios autopilot2 left at 600.
#
#   setsid nohup bash scripts/autopilot3.sh >> runs/autopilot3.log 2>&1 &
#
# Runs alongside autopilot2 at a reduced process count: 22 cores, autopilot2
# holds 9, so 6 here leaves headroom rather than fighting it for cores.
# One job at a time.  Resumable: a run already at 1500 is skipped.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
PROCS="${PROCS:-6}"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

extend () {                                   # extend <run-dir> <updates>
  local dir="$1" n="$2" base; base=$(basename "$dir")
  [ -f "$dir/ckpt_latest.pt" ] || { say "no checkpoint: $base"; return 1; }
  local at; at=$("$PY" -c "import torch;print(torch.load('$dir/ckpt_latest.pt',map_location='cpu',weights_only=False).get('update',0))" 2>/dev/null)
  [ "${at:-0}" -ge "$n" ] && { say "skip $base (already at $at)"; return 0; }
  say "extend $base: $at -> $n updates"
  # --updates must be explicit on a resume or it silently truncates.
  "$PY" scripts/train_marl.py --run-dir "$dir" --resume --updates "$n" \
      --procs "$PROCS" >> "$dir.log" 2>&1 \
    && say "extended $base to $n" || { say "FAILED extending $base"; return 1; }
  "$PY" scripts/eval_marl.py "$dir/ckpt_final.pt" --episodes 500 \
      --procs "$PROCS" --json "reports/sweep/eval_${base}.json" \
      >> runs/eval.log 2>&1 && say "re-evaluated $base at $n"
}

say "=== autopilot3 start (pid $$) ==="
for d in runs/DATA_STRIKE_s1 runs/COORDINATED_ENTRY_s1; do
  extend "$d" 1500
done

# Re-trace both at 1500 into the converged folder, then rebuild its charts.
for m in DATA_STRIKE COORDINATED_ENTRY; do
  rm -f "results/seed1_converged1500/traces/trace_${m}.json.gz"
  "$PY" scripts/trace_episodes.py "runs/${m}_s1/ckpt_final.pt" --tag "$m" \
      --episodes 500 --procs "$PROCS" \
      --out results/seed1_converged1500/traces >> runs/autopilot3.log 2>&1 \
    && say "traced $m at 1500"
done
"$PY" scripts/make_results.py --traces results/seed1_converged1500/traces \
    --out results/seed1_converged1500 --run-glob 'runs/{tag}_s1' \
    >> runs/autopilot3.log 2>&1 && say "rebuilt seed1_converged1500"
"$PY" scripts/compare_scenarios.py >> runs/autopilot3.log 2>&1
say "=== autopilot3 complete ==="
