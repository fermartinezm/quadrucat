#!/usr/bin/env bash
# Follow-up queue (written with Claude, 2026-12-06). Waits until runs/_queue/overnight.sh has
# finished, then fills the GPU until 13:45. What it runs is decided when it starts, from the
# first queue's results: the reward ablations that changed the policy most get extra seeds first
# (runs/_queue/rank_ablations.py), then the robustness variants get theirs.
#
#   Start:   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=quadrucat-followup \
#              --why="RL training follow-up" bash runs/_queue/followup.sh > runs/_queue/followup.out 2>&1 &
#   Log:     the same runs/_queue/queue.log as the first queue
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3 JAX_PLATFORMS=cuda MUJOCO_GL=egl PYTHONUNBUFFERED=1

DEADLINE=$(date -d '2026-12-06 13:45' +%s)
Q=runs/_queue
LOG=$Q/queue.log
NOPUSH=env.overrides.pert_config.enable=false
PUSH=env.overrides.pert_config.enable=true
TERMS="feet_slip pose orientation feet_air_time action_rate feet_clearance energy termination"

# ---- same helpers as overnight.sh ----
log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_ok() {
  nvidia-smi > /dev/null 2>&1 &&
  python -c "import jax, sys; sys.exit(0 if jax.devices()[0].platform == 'gpu' else 1)" > /dev/null 2>&1
}
evaluate() {
  local r=$1 kind=$2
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
  python scripts/plot_results.py "$r" --out-dir "figures/$(basename "$r")"
}
job() {
  local est=$1 kind=$2 name=$3 seed=$4 config=$5; shift 5
  if ls runs/"${name}"_s"${seed}"_*/eval/default.json > /dev/null 2>&1; then
    log "SKIP  $name seed $seed (already done)"; return; fi
  if [ $(( $(date +%s) + est * 60 )) -gt "$DEADLINE" ]; then
    log "SKIP  $name seed $seed (~${est} min would end after 13:45)"; return; fi
  if ! gpu_ok; then
    log "STOP  GPU not usable (driver update?). Reboot, then start this script again."; exit 1; fi
  log "START $name seed $seed  ($config $*)  est ~${est} min"
  local t0=$SECONDS tlog=$Q/${name}_s${seed}.train.log
  if ! python scripts/train.py --config "$config" --seed "$seed" --name "$name" "$@" \
        --notes "follow-up queue 2026-12-06, seed $seed" > "$tlog" 2>&1; then
    log "FAIL  $name seed $seed (training), last lines:"; tail -n 5 "$tlog" | tee -a "$LOG"; return; fi
  local r; r=$(ls -td runs/"${name}"_s"${seed}"_*/ | head -1); r=${r%/}
  log "TRAIN $name seed $seed done in $(( (SECONDS - t0) / 60 )) min -> $r"
  evaluate "$r" "$kind" > "$Q/${name}_s${seed}.eval.log" 2>&1 || log "WARN  some evaluation step failed, see $Q/${name}_s${seed}.eval.log"
  log "DONE  $name seed $seed in $(( (SECONDS - t0) / 60 )) min: $(python -c "
import json; m = json.load(open('$r/eval/default.json'))['mean']
p = json.load(open('$r/eval/pushes.json'))['mean']
print(f\"lin_rmse {m['lin_vel_rmse']:.3f} falls {m['fall_rate']:.0%} | pushes: lin_rmse {p['lin_vel_rmse']:.3f} falls {p['fall_rate']:.0%}\")" 2>/dev/null)"
}
ablate() { job 22 quick "ablate_$1" "$2" configs/base.yaml --set "env.overrides.reward_config.scales.$1=0.0"; }

main() {
  log "follow-up queue waiting for the first queue to finish"
  while pgrep -f 'bash runs/_queue/overnight.sh' > /dev/null; do sleep 60; done
  log "===== follow-up queue started (deadline 13:45) ====="
  local ranking ranked top rest
  ranking=$(python $Q/rank_ablations.py $TERMS)
  ranked=$(echo "$ranking" | head -1)
  log "ablations ranked by effect (most first): $(echo "$ranking" | tail -1)"
  top=$(echo $ranked | cut -d' ' -f1-4); rest=$(echo $ranked | cut -d' ' -f5-)
  for t in $top; do ablate "$t" 1; done
  job 25 full go1_ppo_pushes   1 configs/experiments/push_training.yaml
  job 25 full go1_ppo_no_noise 1 configs/experiments/no_obs_noise.yaml
  for t in $top; do ablate "$t" 2; done
  job 25 full go1_ppo_pushes   2 configs/experiments/push_training.yaml
  job 25 full go1_ppo_no_noise 2 configs/experiments/no_obs_noise.yaml
  for t in $rest; do ablate "$t" 1; done
  log "===== follow-up queue finished ====="
}
main; exit
