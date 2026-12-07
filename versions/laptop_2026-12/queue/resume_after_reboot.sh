#!/usr/bin/env bash
# Resume after the reboot that loads the new NVIDIA driver (written with Claude, 2026-12-07).
# At ~06:30 unattended-upgrades replaced the driver libraries (580.178 -> 580.196) while the old kernel
# module kept running: the GPU was unusable until a reboot, and the phase-2 queue stopped itself.
#   1. evaluates v3_local seed 1, which had finished training (params.pkl saved) when the driver changed
#   2. restarts the phase-2 queue (sleep inhibitor, deadline 10:45 as before) and its thermal watchdog
#
#   Run:  setsid nohup bash runs/_queue/resume_after_reboot.sh > runs/_queue/resume.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3 JAX_PLATFORMS=cuda MUJOCO_GL=egl PYTHONUNBUFFERED=1
LOG=runs/_queue/queue.log
log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a "$LOG"; }

if ! python -c "import jax, sys; sys.exit(0 if jax.devices()[0].platform == 'gpu' else 1)" > /dev/null 2>&1; then
  log "RESUME failed: GPU still not usable (was the laptop rebooted?)"; exit 1; fi

R=runs/v3_local_s1_20261207-060806
NOPUSH=env.overrides.pert_config.enable=false
PUSH=env.overrides.pert_config.enable=true
log "RESUME after reboot: evaluating $R"
{
  systemd-inhibit --what=sleep:idle:handle-lid-switch --who=quadrucat-resume --why="RL evaluation" bash -c "
    python scripts/evaluate.py $R --video --set $NOPUSH
    python scripts/evaluate.py $R --tag pushes --set $PUSH
    python scripts/evaluate.py $R --tag noise2x --set $NOPUSH env.overrides.noise_config.level=2.0
    python scripts/evaluate_cat.py $R --video --set $NOPUSH
    python scripts/evaluate_cat.py $R --tag pushes --set $PUSH
    python scripts/analyze_footfalls.py $R
    python scripts/export_policy.py $R
    python scripts/sim2sim_mujoco.py $R
    python scripts/plot_results.py $R --out-dir figures/$(basename $R)"
} > runs/_queue/v3_local_s1.eval.log 2>&1
[ -f "$R/eval/default.json" ] && log "DONE  v3_local seed 1 (evaluated after reboot)" || log "WARN  v3_local seed 1 evaluation failed, see runs/_queue/v3_local_s1.eval.log"

log "RESUME restarting the phase-2 queue (deadline 10:45)"
setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=quadrucat-phase2 \
  --why="RL training phase 2" bash runs/_queue/phase2.sh > runs/_queue/phase2.out 2>&1 < /dev/null &
sleep 3
QUEUE_PATTERN='bash runs/_queue/phase2.sh' LOG=runs/_queue/thermal_phase2.log \
  setsid nohup bash runs/_queue/thermal_watchdog.sh > /dev/null 2>&1 < /dev/null &
