#!/usr/bin/env bash
# Overnight training queue, Sat 5 -> Sun 6 Dec 2026 (written with Claude).
#
# One training run at a time (the GPU is already at 100% with one run, and running two at once
# would also distort the wall-clock numbers used for PPO vs SAC). After each run it evaluates it the
# same way as notebooks/quadrucat_kaggle.ipynb, so local and Kaggle results are comparable.
#
#   Start:   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch \
#              --who=quadrucat --why="overnight RL training" bash runs/_queue/overnight.sh \
#              > runs/_queue/nohup.out 2>&1 &
#   Follow:  tail -f runs/_queue/queue.log
#   Stop:    pkill -f runs/_queue/overnight.sh; pkill -f scripts/train.py
#
# Safe to restart: runs that already have eval/default.json are skipped.
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3      # hide XLA autotuner noise in the logs
export JAX_PLATFORMS=cuda          # fail fast instead of silently training on the CPU
export MUJOCO_GL=egl               # render videos on the GPU without a window
export PYTHONUNBUFFERED=1          # train logs update live (tail -f works)

DEADLINE=$(date -d '2026-12-06 13:45' +%s)   # no run may still be going after this
Q=runs/_queue
LOG=$Q/queue.log
NOPUSH=env.overrides.pert_config.enable=false
PUSH=env.overrides.pert_config.enable=true

log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a "$LOG"; }

gpu_ok() {
  nvidia-smi > /dev/null 2>&1 &&
  python -c "import jax, sys; sys.exit(0 if jax.devices()[0].platform == 'gpu' else 1)" > /dev/null 2>&1
}

evaluate() {   # $1 run dir, $2 kind: full | quick | sac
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

# job <minutes estimate> <eval kind> <run name> <seed> <config> [extra train.py args...]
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
        --notes "overnight queue 2026-12-05, seed $seed" > "$tlog" 2>&1; then
    log "FAIL  $name seed $seed (training), last lines:"; tail -n 5 "$tlog" | tee -a "$LOG"; return; fi
  local r; r=$(ls -td runs/"${name}"_s"${seed}"_*/ | head -1); r=${r%/}
  log "TRAIN $name seed $seed done in $(( (SECONDS - t0) / 60 )) min -> $r"
  evaluate "$r" "$kind" > "$Q/${name}_s${seed}.eval.log" 2>&1 || log "WARN  some evaluation step failed, see $Q/${name}_s${seed}.eval.log"
  log "DONE  $name seed $seed in $(( (SECONDS - t0) / 60 )) min: $(python -c "
import json; m = json.load(open('$r/eval/default.json'))['mean']
p = json.load(open('$r/eval/pushes.json'))['mean']
print(f\"lin_rmse {m['lin_vel_rmse']:.3f} falls {m['fall_rate']:.0%} | pushes: lin_rmse {p['lin_vel_rmse']:.3f} falls {p['fall_rate']:.0%}\")" 2>/dev/null)"
}

FERN="ppo.num_timesteps=500_000_000 ppo.num_envs=4096 ppo.batch_size=256 ppo.num_minibatches=16 ppo.num_evals=20"

main() {   # whole queue in a function: bash reads it fully at start, so editing this file later is safe
log "===== queue started (deadline 13:45) ====="
# 1. Fernanda's request: cat walk (v1 config) with a longer budget, her PPO settings
job 65 full go1_catwalk_500m 0 configs/cat_walk.yaml --set $FERN
# 2. Core experiments, first seed of each
job 28 full go1_ppo_no_dr     0 configs/experiments/no_domain_rand.yaml
job 65 sac  go1_sac           0 configs/experiments/sac.yaml
job 28 full go1_ppo_base      1 configs/base.yaml
# 3. Second seeds
job 65 full go1_catwalk_500m  1 configs/cat_walk.yaml --set $FERN
job 28 full go1_ppo_no_dr     1 configs/experiments/no_domain_rand.yaml
job 28 full go1_ppo_base      2 configs/base.yaml
job 28 full go1_ppo_no_dr     2 configs/experiments/no_domain_rand.yaml
job 65 sac  go1_sac           1 configs/experiments/sac.yaml
# 4. Reward ablations (seed 0): one term removed per run, same names as scripts/run_ablations.sh
for term in feet_slip pose orientation feet_air_time action_rate feet_clearance energy termination; do
  job 28 quick ablate_$term 0 configs/base.yaml --set env.overrides.reward_config.scales.$term=0.0
done
# 5. Robustness training variants
job 28 full go1_ppo_pushes    0 configs/experiments/push_training.yaml
job 28 full go1_ppo_no_noise  0 configs/experiments/no_obs_noise.yaml
# 6. If time is left
job 65 full go1_catwalk_500m  2 configs/cat_walk.yaml --set $FERN
job 65 sac  go1_sac           2 configs/experiments/sac.yaml
log "===== queue finished ====="
}
main; exit
