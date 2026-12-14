#!/usr/bin/env bash
# Gazebo terrain crossings (ros2/terrain_eval.sh: 5 types x levels 0/3/6/9 x 2 reps, 0.4 m/s, pd:=gazebo) for
# several runs, one after another (REPS=4: adds repetitions 2 and 3 to finished runs), with the user's ROS setup and the native-Linux fixes of gz_eval.sh.
cd "$(dirname "$0")/../.."
set +u
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/ackermann_ws/install/setup.bash
export GZ_VERSION=harmonic
source ~/gz_ros2_control_ws/install/setup.bash
source ~/quadrucat_ws/install/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
for r in "$@"; do
  r=${r%/}
  echo "[$(date '+%a %H:%M:%S')] GZ-TERRAIN start $(basename "$r")" | tee -a runs/_queue/queue.log
  OUT=$PWD/$r/gazebo_terrain_logs bash ros2/terrain_eval.sh "$r" "0 3 6 9" "${REPS:-2}"   # keeps finished logs
  echo "[$(date '+%a %H:%M:%S')] GZ-TERRAIN done $(basename "$r") rc=$?" | tee -a runs/_queue/queue.log
done
