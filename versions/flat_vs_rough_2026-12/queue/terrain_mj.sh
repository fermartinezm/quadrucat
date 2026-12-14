#!/usr/bin/env bash
# MuJoCo MJX terrain crossings (blind, every type x level 0/3/6/9, 16 episodes per tile) for flat-trained runs.
# impl=jax (plain MJX), as the v3 baseline in versions/v3: the Warp backend tips the robot over on the level-0
# tiles of the outer map rows ("ccd_iterations needs to be increased"), on flat ground, for every policy tried.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3 JAX_PLATFORMS=cuda MUJOCO_GL=egl PYTHONUNBUFFERED=1
for r in "$@"; do
  r=${r%/}
  [ -f "$r/eval_terrain/flat_policy.json" ] && continue
  echo "[$(date '+%a %H:%M:%S')] TERRAIN-MJ start $(basename "$r")" | tee -a runs/_queue/queue.log
  python scripts/evaluate_terrain.py "$r" --tag flat_policy --set env.overrides.impl=jax > "runs/_queue/terrain_mj_$(basename "$r").log" 2>&1
  echo "[$(date '+%a %H:%M:%S')] TERRAIN-MJ done $(basename "$r") rc=$?" | tee -a runs/_queue/queue.log
done
