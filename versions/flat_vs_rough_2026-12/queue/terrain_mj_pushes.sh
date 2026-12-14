#!/usr/bin/env bash
# MuJoCo MJX terrain crossings with the training's random pushes (pert_config), impl=jax as terrain_mj.sh.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3 JAX_PLATFORMS=cuda MUJOCO_GL=egl PYTHONUNBUFFERED=1
for r in "$@"; do
  r=${r%/}
  echo "[$(date '+%a %H:%M:%S')] TERRAIN-MJ-PUSH start $(basename "$r")" | tee -a runs/_queue/queue.log
  python scripts/evaluate_terrain.py "$r" --tag flat_policy_pushes \
    --set env.overrides.impl=jax env.overrides.pert_config.enable=true > "runs/_queue/terrain_mj_pushes_$(basename "$r").log" 2>&1
  echo "[$(date '+%a %H:%M:%S')] TERRAIN-MJ-PUSH done $(basename "$r") rc=$?" | tee -a runs/_queue/queue.log
done
