#!/usr/bin/env bash
# Final-night queue (written with Claude, 2026-12-12). Same mechanics as phase2.sh: trains the jobs of
# runs/_queue/final_plan.txt (re-read before every job, so it can be changed while this runs) until the GPU
# deadline Sun 2026-12-13 07:30, leaving 07:45-09:00 to collect results and write everything up.
#
#   line format:  est_minutes kind name seed config [train.py args ...]   ('#' = comment)
#   kind:         cat = the full cat-walk evaluation (as phase2 'full') + the stress tests below
# Stress tests on every run (all MuJoCo MJX, no pushes):
#   lat1..lat5   motors get the action of k control steps (20 ms each) ago, 20-100 ms
#   kp28, kp42   motor stiffness Kp 0.8x / 1.2x the trained 35 N m/rad (motor model mismatch)
# A job is skipped if runs/<name>_s<seed>_*/eval/default.json exists, if it failed once already, or if it
# would end after the deadline. Exits at the deadline. If the GPU stops working (driver), logs STOP and exits.
#
#   Start:   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=quadrucat-final \
#              --why="RL training, final night" bash runs/_queue/final.sh > runs/_queue/final.out 2>&1 < /dev/null &
#   Log:     runs/_queue/queue.log
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3 JAX_PLATFORMS=cuda MUJOCO_GL=egl PYTHONUNBUFFERED=1

DEADLINE=$(date -d '2026-12-13 07:30' +%s)
Q=runs/_queue
LOG=$Q/queue.log
PLAN=$Q/final_plan.txt
FAILED=$Q/final.failed
NOPUSH=env.overrides.pert_config.enable=false
PUSH=env.overrides.pert_config.enable=true

log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_ok() {
  nvidia-smi > /dev/null 2>&1 &&
  python -c "import jax, sys; sys.exit(0 if jax.devices()[0].platform == 'gpu' else 1)" > /dev/null 2>&1
}
evaluate() {
  local r=$1
  python scripts/evaluate.py "$r" --video --set $NOPUSH
  python scripts/evaluate.py "$r" --tag pushes --set $PUSH
  python scripts/evaluate.py "$r" --tag noise2x --set $NOPUSH env.overrides.noise_config.level=2.0
  python scripts/evaluate_cat.py "$r" --video --set $NOPUSH
  python scripts/evaluate_cat.py "$r" --tag pushes --set $PUSH
  for k in 1 2 3 4 5; do
    python scripts/evaluate_cat.py "$r" --tag lat$k --set $NOPUSH \
      env.overrides.action_latency_steps_min=$k env.overrides.action_latency_steps_max=$k
  done
  python scripts/evaluate_cat.py "$r" --tag kp28 --set $NOPUSH env.overrides.Kp=28.0
  python scripts/evaluate_cat.py "$r" --tag kp42 --set $NOPUSH env.overrides.Kp=42.0
  python scripts/analyze_footfalls.py "$r"
  python scripts/export_policy.py "$r"
  python scripts/sim2sim_mujoco.py "$r"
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
  local est=$1 kind=$2 name=$3 seed=$4 config=$5; shift 5
  if ! gpu_ok; then
    log "STOP  GPU not usable (driver update?). Reboot, then start this script again."; exit 1; fi
  log "START $name seed $seed  ($config $*)  est ~${est} min"
  local t0=$SECONDS tlog=$Q/${name}_s${seed}.train.log
  if ! python scripts/train.py --config "$config" --seed "$seed" --name "$name" "$@" \
        --notes "final-night queue 2026-12-12, seed $seed" > "$tlog" 2>&1; then
    echo "$name $seed" >> "$FAILED"
    log "FAIL  $name seed $seed (training), last lines:"; tail -n 5 "$tlog" | tee -a "$LOG"; return; fi
  local r; r=$(ls -td runs/"${name}"_s"${seed}"_*/ | head -1); r=${r%/}
  log "TRAIN $name seed $seed done in $(( (SECONDS - t0) / 60 )) min -> $r"
  evaluate "$r" > "$Q/${name}_s${seed}.eval.log" 2>&1 || log "WARN  some evaluation step failed, see $Q/${name}_s${seed}.eval.log"
  if [ ! -f "$r/eval/default.json" ]; then echo "$name $seed" >> "$FAILED"; log "FAIL  $name seed $seed (no eval/default.json)"; return; fi
  log "DONE  $name seed $seed in $(( (SECONDS - t0) / 60 )) min: $(python -c "
import json
def m(t, d='eval_cat'):
    try: return json.load(open(f'$r/{d}/{t}.json'))['mean']
    except Exception: return {}
c = m('default'); p = m('pushes', 'eval')
lat = ' '.join(f\"{k*20}ms {m(f'lat{k}').get('fall_rate', float('nan')):.0%}\" for k in (2, 4, 5))
print(f\"register {c.get('register_err_median', float('nan'))*100:.1f} cm hits {c.get('register_hit_rate', float('nan')):.0%} \"
      f\"lin {c.get('lin_vel_rmse', float('nan')):.3f} | push falls {p.get('fall_rate', float('nan')):.0%} | delay falls {lat}\")" 2>/dev/null)"
}

main() {
  log "===== final-night queue started (GPU deadline Sun 07:30, plan $PLAN) ====="
  local job
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    if job=$(next_job); then
      # shellcheck disable=SC2086  # word splitting of the plan line is intended
      run_job $job
    else
      log "IDLE  nothing left in the plan that fits before the deadline"; break
    fi
  done
  log "===== final-night queue finished ====="
}
main; exit
