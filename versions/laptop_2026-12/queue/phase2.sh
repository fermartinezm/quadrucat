#!/usr/bin/env bash
# Phase-2 queue (written with Claude, 2026-12-06). Waits for runs/_queue/followup.sh to finish, then
# trains until the deadline (Mon 2026-12-07 10:45, so the laptop is free at 11:00).
#
# The jobs live in runs/_queue/plan.txt, one per line, re-read before every job: the plan can be
# changed while this runs (re-planned every ~6 h from the results), with no restart.
#   line format:  est_minutes kind name seed [ENV=VALUE ...] config [train.py args ...]   ('#' = comment)
#   kind:         quick   = evaluate default / pushes / noise2x + figures
#                 full    = quick + cat metrics, footfalls, export, sim2sim   (flat-ground walk runs)
#                 terrain = the Kaggle notebook's terrain evaluation (crossings + flat-ground metrics)
# A job is skipped if runs/<name>_s<seed>_*/eval/default.json exists, if it failed once already in
# this queue, or if it would end after the deadline (then a shorter job further down may still fit).
# With nothing left to run it waits (the plan may grow) and exits at the deadline.
#
#   Start:   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=quadrucat-phase2 \
#              --why="RL training phase 2" bash runs/_queue/phase2.sh > runs/_queue/phase2.out 2>&1 < /dev/null &
#   Log:     runs/_queue/queue.log (same as the first two queues)
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3 JAX_PLATFORMS=cuda MUJOCO_GL=egl PYTHONUNBUFFERED=1

DEADLINE=$(date -d '2026-12-07 10:45' +%s)
Q=runs/_queue
LOG=$Q/queue.log
PLAN=$Q/plan.txt
FAILED=$Q/phase2.failed          # "name seed" of jobs that failed, so they are not retried in a loop
NOPUSH=env.overrides.pert_config.enable=false
PUSH=env.overrides.pert_config.enable=true
# flat ground for terrain policies, as in notebooks/quadrucat_kaggle.ipynb: comparable with v3
FLAT="env.overrides.terrain.types=[rough,rough,rough,rough,rough,rough,rough,rough,rough,rough] env.overrides.terrain.type_weights=[1,1,1,1,1,1,1,1,1,1] env.overrides.terrain.rough_amplitude=[0,0] env.overrides.terrain.eval_row=5 env.overrides.terrain.eval_level=5 env.overrides.heading_command.enable=false"

log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_ok() {
  nvidia-smi > /dev/null 2>&1 &&
  python -c "import jax, sys; sys.exit(0 if jax.devices()[0].platform == 'gpu' else 1)" > /dev/null 2>&1
}
evaluate() {
  local r=$1 kind=$2
  if [ "$kind" = terrain ]; then
    python scripts/evaluate_terrain.py "$r" --video
    python scripts/evaluate.py "$r" --set $NOPUSH $FLAT
    python scripts/evaluate.py "$r" --tag pushes --set $PUSH $FLAT
    python scripts/evaluate_cat.py "$r" --video --set $NOPUSH $FLAT
    python scripts/evaluate_cat.py "$r" --tag pushes --set $PUSH $FLAT
    python scripts/analyze_footfalls.py "$r"
    python scripts/export_policy.py "$r"
  else
    python scripts/evaluate.py "$r" --video --set $NOPUSH
    python scripts/evaluate.py "$r" --tag pushes --set $PUSH
    python scripts/evaluate.py "$r" --tag noise2x --set $NOPUSH env.overrides.noise_config.level=2.0
    if [ "$kind" = full ]; then
      python scripts/evaluate_cat.py "$r" --video --set $NOPUSH
      python scripts/evaluate_cat.py "$r" --tag pushes --set $PUSH
      python scripts/analyze_footfalls.py "$r"
      python scripts/export_policy.py "$r"
      python scripts/sim2sim_mujoco.py "$r"
    fi
  fi
  python scripts/plot_results.py "$r" --out-dir "figures/$(basename "$r")"
}
is_done()   { ls runs/"$1"_s"$2"_*/eval/default.json > /dev/null 2>&1; }
is_failed() { grep -qx "$1 $2" "$FAILED" 2>/dev/null; }

# Prints the first plan line that is not done, not failed and fits before the deadline.
next_job() {
  local est kind name seed rest
  while read -r est kind name seed rest; do
    case "$est" in ''|\#*) continue ;; esac
    is_done "$name" "$seed" && continue
    is_failed "$name" "$seed" && continue
    [ $(( $(date +%s) + est * 60 )) -gt "$DEADLINE" ] && continue
    echo "$est $kind $name $seed $rest"; return 0
  done < "$PLAN"
  return 1
}

run_job() {
  local est=$1 kind=$2 name=$3 seed=$4; shift 4
  local envs=()   # optional KEY=VALUE environment variables between seed and config (training only)
  while [[ "$1" =~ ^[A-Z_]+= ]]; do envs+=("$1"); shift; done
  local config=$1; shift
  if ! gpu_ok; then
    log "STOP  GPU not usable (driver update?). Reboot, then start this script again."; exit 1; fi
  log "START $name seed $seed  ($config $*)  est ~${est} min"
  local t0=$SECONDS tlog=$Q/${name}_s${seed}.train.log
  if ! env "${envs[@]}" python scripts/train.py --config "$config" --seed "$seed" --name "$name" "$@" \
        --notes "phase-2 queue 2026-12-06, seed $seed" > "$tlog" 2>&1; then
    echo "$name $seed" >> "$FAILED"
    log "FAIL  $name seed $seed (training), last lines:"; tail -n 5 "$tlog" | tee -a "$LOG"; return; fi
  local r; r=$(ls -td runs/"${name}"_s"${seed}"_*/ | head -1); r=${r%/}
  log "TRAIN $name seed $seed done in $(( (SECONDS - t0) / 60 )) min -> $r"
  evaluate "$r" "$kind" > "$Q/${name}_s${seed}.eval.log" 2>&1 || log "WARN  some evaluation step failed, see $Q/${name}_s${seed}.eval.log"
  if [ ! -f "$r/eval/default.json" ]; then echo "$name $seed" >> "$FAILED"; log "FAIL  $name seed $seed (no eval/default.json)"; return; fi
  log "DONE  $name seed $seed in $(( (SECONDS - t0) / 60 )) min: $(python -c "
import json; m = json.load(open('$r/eval/default.json'))['mean']
p = json.load(open('$r/eval/pushes.json'))['mean']
print(f\"lin_rmse {m['lin_vel_rmse']:.3f} falls {m['fall_rate']:.0%} | pushes: lin_rmse {p['lin_vel_rmse']:.3f} falls {p['fall_rate']:.0%}\")" 2>/dev/null)"
}

main() {
  log "phase-2 queue waiting for the follow-up queue to finish"
  while pgrep -f '^bash runs/_queue/(overnight|followup).sh' > /dev/null; do sleep 60; done   # ^: not a shell that only mentions it
  log "===== phase-2 queue started (deadline Mon 10:45, plan $PLAN) ====="
  local job idle=0
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    if job=$(next_job); then
      idle=0
      # shellcheck disable=SC2086  # word splitting of the plan line is intended
      run_job $job
    else
      [ $idle -eq 0 ] && log "IDLE  nothing in the plan fits before the deadline; checking again every 5 min"
      idle=1; sleep 300
    fi
  done
  log "===== phase-2 queue finished (deadline) ====="
}
main; exit
