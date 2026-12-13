#!/usr/bin/env bash
# Gazebo evaluation of one trained run, same protocol and tags as Fernanda's versions/*/report.md
# (written with Claude, 2026-12-12; DRAFT: first run it together, with a GUI launch before).
#   gazebo_pd        : Gazebo runs the PD at every physics step (pd:=gazebo), like the Go1 motor drivers
#   gazebo           : PD torques computed in the Python node at 500 Hz, sent over ros2_control ("PD over ROS")
#   gazebo_slow      : PD over ROS with the physics capped at 1/4 speed (sim_rate_hz:=250)
#   *_pushes         : the same with the training's random kicks
# REPS repetitions at full speed (default 3), 1 at 1/4 speed, the cat-walk eval commands (20 s each).
#
#   Run:  bash runs/_queue/gz_eval.sh runs/<run>          (from the repo root; CPU only, can run next to training)
# Uses the user's own ROS setup exactly as in ~/.bashrc, plus ~/quadrucat_ws for the quadrucat_deploy package.
set -u
cd "$(dirname "$0")/../.."
R=${1%/}; REPS=${REPS:-3}
[ -f "$R/policy.npz" ] || { echo "no $R/policy.npz (run scripts/export_policy.py first)"; exit 1; }
set +u
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/ackermann_ws/install/setup.bash
export GZ_VERSION=harmonic
source ~/gz_ros2_control_ws/install/setup.bash
source ~/quadrucat_ws/install/setup.bash
set -u
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}    # the node imports quadrucat.observation / policy_numpy
# NumPy's OpenBLAS otherwise spins a thread on every core for each tiny matmul: the policy node then took
# ~11 cores, Gazebo ran at 0.35x real time and the PD torques arrived at ~140 Hz instead of 500 Hz.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# pd:=gazebo and push:=true import Gazebo's apt Python messages (gz.msgs10), generated with an old protoc; the
# protobuf 5.x in ~/.local then refuses them ("Descriptors cannot be created directly") and the policy node dies.
# The pure-Python protobuf backend accepts them (only small messages are sent: ~2 ms of CPU per second).
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
# Each launch leaves its Gazebo server running after the launch exits; the next launch then runs next to it on
# the same topics and gets mixed-up states (the robot falls). Remove any leftover server before every launch.
cleanup() { pkill -f '^gz sim -r' 2>/dev/null; sleep 2; pkill -9 -f '^gz sim -r' 2>/dev/null; true; }
CMDS="[0.3,0,0, 0.5,0,0, 0.8,0,0, 0.5,0,0.4]"        # eval.commands of configs/cat_walk.yaml
OUT=$R/gazebo_logs; mkdir -p "$OUT"
LOG=runs/_queue/queue.log
log() { echo "[$(date '+%a %H:%M:%S')] GZ $*" | tee -a "$LOG"; }

one() {   # one launch = one repetition of all commands; the launch exits when the eval is over
  local tag=$1; shift
  log "$(basename "$R") $tag"
  cleanup
  timeout 900 ros2 launch quadrucat_deploy gazebo.launch.py policy_path:="$PWD/$R/policy.npz" headless:=true \
    eval_commands:="$CMDS" log_csv:="$PWD/$OUT/$tag.csv" "$@" > "$OUT/$tag.launch.log" 2>&1
  [ -s "$OUT/$tag.csv" ] || log "WARN $tag wrote no CSV, see $OUT/$tag.launch.log"
}

for i in $(seq 0 $((REPS - 1))); do
  one pd_r$i       pd:=gazebo
  one pd_push_r$i  pd:=gazebo push:=true push_seed:=$i
  one ros_r$i      pd:=ros
  one ros_push_r$i pd:=ros push:=true push_seed:=$i
done
one slow_r0      pd:=ros sim_rate_hz:=250
one slow_push_r0 pd:=ros sim_rate_hz:=250 push:=true push_seed:=0

PY=.venv/bin/python
$PY scripts/analyze_gazebo_log.py "$OUT"/pd_r*.csv       --run-dir "$R" --tag gazebo_pd
$PY scripts/analyze_gazebo_log.py "$OUT"/pd_push_r*.csv  --run-dir "$R" --tag gazebo_pd_pushes
$PY scripts/analyze_gazebo_log.py "$OUT"/ros_r*.csv      --run-dir "$R" --tag gazebo
$PY scripts/analyze_gazebo_log.py "$OUT"/ros_push_r*.csv --run-dir "$R" --tag gazebo_pushes
$PY scripts/analyze_gazebo_log.py "$OUT"/slow_r0.csv      --run-dir "$R" --tag gazebo_slow
$PY scripts/analyze_gazebo_log.py "$OUT"/slow_push_r0.csv --run-dir "$R" --tag gazebo_pushes_slow
cleanup
log "$(basename "$R") Gazebo evaluation done"
