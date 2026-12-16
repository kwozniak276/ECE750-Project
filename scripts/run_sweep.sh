#!/usr/bin/env bash
# Collective-action MARL sweep.  Launch it and leave it.
#
#   bash scripts/run_sweep.sh
#
# Staged so results appear early: every scenario runs at seed 1 first, so an
# interruption after stage 1 still leaves one complete set of results.  Re-run
# the same command to resume -- finished runs are skipped, unfinished ones
# continue from their last checkpoint.  Nothing is interactive.
#
#   UPDATES=800 bash scripts/run_sweep.sh      # longer runs
#   SEEDS="1 2 3 4 5" bash scripts/run_sweep.sh
#   ROYALTY=1 bash scripts/run_sweep.sh        # the separate royalty study
#   SHARED=1  bash scripts/run_sweep.sh        # one shared worker network
set -u -o pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
UPDATES="${UPDATES:-600}"
EPISODES="${EPISODES:-64}"
SEEDS="${SEEDS:-1 2 3}"
CONCURRENCY="${CONCURRENCY:-3}"     # 11 physical cores / 3 procs per run
PROCS="${PROCS:-3}"
ROSTER="${ROSTER:-worker_t3,worker_t4,worker_t5,reference}"
MODES="${MODES:-NONE DATA_STRIKE COORDINATED_ENTRY ROYALTY_POOL WAGE_STRIKE}"
ROYALTY="${ROYALTY:-0}"
SHARED="${SHARED:-0}"               # 1 = one worker network for all workers
OUT="${OUT:-runs}"

# Audit findings, applied to every scenario unless the royalty study is asked
# for: a platform that can see who joined neutralises every mode, and with a
# royalty on the table the unique equilibrium of every mode is "nobody joins".
if [ "$ROYALTY" = "1" ]; then
  GAME='{"platform_sees_membership": false}'
  TAG="roy"
else
  GAME='{"platform_sees_membership": false, "royalty_options": [0.0]}'
  TAG="s"
fi

# Workers act far less often than the platform -- roughly ten times less --
# and a worker the platform freezes out stops getting samples altogether.
# Sharing one network across the four workers multiplies its data by four and
# keeps a frozen-out worker learning from the others.  An agent one-hot is
# appended to the observation, so the shared network can still behave
# differently for each worker.
SHARE_FLAG=()
if [ "$SHARED" = "1" ]; then
  SHARE_FLAG=(--share-worker-params)
  TAG="sh"
fi

mkdir -p "$OUT"
echo "sweep: modes=[$MODES] seeds=[$SEEDS] updates=$UPDATES x $EPISODES eps"
echo "       concurrency=$CONCURRENCY runs x $PROCS procs | game overrides: $GAME"
echo "       output -> $OUT/<mode>_$TAG<seed>/   log -> $OUT/<mode>_$TAG<seed>.log"
echo

launch () {                      # launch <mode> <seed>
  local mode="$1" seed="$2"
  local dir="$OUT/${mode}_${TAG}${seed}"
  local log="$dir.log"
  if [ -f "$dir/DONE" ]; then
    echo "  skip     ${mode} seed ${seed}  (already finished)"; return 0
  fi
  local extra=()
  if [ -f "$dir/ckpt_latest.pt" ]; then
    extra=(--resume); echo "  resume   ${mode} seed ${seed}"
  else
    echo "  start    ${mode} seed ${seed}"
  fi
  (
    if "$PY" scripts/train_marl.py \
        --run-dir "$dir" --learn all --collective-mode "$mode" \
        --roster "$ROSTER" --seed "$seed" \
        --updates "$UPDATES" --episodes-per-update "$EPISODES" \
        --procs "$PROCS" --torch-threads 2 \
        --game "$GAME" "${SHARE_FLAG[@]}" "${extra[@]}" >> "$log" 2>&1
    then
      touch "$dir/DONE"; echo "  FINISHED ${mode} seed ${seed}"
    else
      echo "  FAILED   ${mode} seed ${seed}  -- see $log"
    fi
  ) &
}

for seed in $SEEDS; do
  echo "=== stage: seed $seed ==="
  n=0
  for mode in $MODES; do
    launch "$mode" "$seed"
    n=$((n+1))
    if [ "$n" -ge "$CONCURRENCY" ]; then wait -n 2>/dev/null || wait; n=$((n-1)); fi
  done
  wait
  echo "=== seed $seed complete ==="
  echo
done

echo "sweep complete."
echo "runs that finished:"; ls -d "$OUT"/*/DONE 2>/dev/null | sed 's|/DONE||;s|^|  |'
echo "runs that did not:"; for d in "$OUT"/*/; do [ -f "$d/DONE" ] || echo "  $d"; done
