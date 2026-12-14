# ROS2 / Gazebo deployment (`quadrucat_deploy`)

Runs a policy exported with `scripts/export_policy.py` (`policy.npz`, NumPy only, no JAX)
on the Go1 in **Gazebo Harmonic** through `ros2_control`. Target: **Ubuntu 24.04 + ROS 2 Jazzy**.
Tested on two setups: WSL2 Ubuntu 26.04 with RoboStack Jazzy (results up to 2026-12-11), and native Ubuntu 22.04 with
ROS 2 **Humble** and Gazebo Harmonic 8.11 (laptop, 2026-12-13). Both setups are described below.

> Status: runs in Gazebo Harmonic. Results per policy version in `versions/<v>/report.md`
> (MuJoCo vs Gazebo). Main finding: with the physics capped at 1/4 speed (`sim_rate_hz:=250`) the
> cat walk v3 and the base policy transfer with no falls and MuJoCo-level tracking; at full speed
> the Python PD loop over ROS topics lags and some runs fall. So the gap is the control loop timing,
> not the physics.
>
> Update 2026-12-13, native Ubuntu 22.04: with the three environment settings in
> [Environment settings](#environment-settings-needed-on-native-linux), Gazebo runs at 1.0x real time at full speed.
> "PD over ROS" then no longer lags: it is as good as Gazebo PD, with 0 falls for every policy evaluated that night
> (`versions/final_night_2026-12/README.md`). Part of the WSL lag may have been the same CPU-thread problem. That was
> not tested on WSL.

## Pipeline

```
MJX training ──export──► policy.npz ──► sim2sim_mujoco.py (MuJoCo C, same code path as the node)
                                     └─► policy_node (ROS2) ──► Gazebo ──CSV──► analyze_gazebo_log.py
```

## Setup

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-ros2-controllers \
                 ros-jazzy-robot-state-publisher python3-colcon-common-extensions
source /opt/ros/jazzy/setup.bash
pip install -e /path/to/quadrucat --no-deps --break-system-packages   # quadrucat.observation / policy_numpy
mkdir -p ~/quadrucat_ws/src && ln -s /path/to/quadrucat/ros2/quadrucat_deploy ~/quadrucat_ws/src/
cd ~/quadrucat_ws && colcon build --symlink-install && source install/setup.bash
```

## Install without root (what was used: WSL2 Ubuntu 26.04, no sudo)

```bash
# micromamba + RoboStack Jazzy (Gazebo Harmonic) in ~/quadrucat_gz (~7 GB)
micromamba create -p ~/quadrucat_gz/env -c robostack-jazzy -c conda-forge \
  ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-ros2-controllers \
  ros-jazzy-robot-state-publisher ros-jazzy-xacro colcon-common-extensions mujoco-python ffmpeg pip pyyaml
# ros2-ros-gz-bridge 1.0.25 (build _31) links a libabseil that the channel does not ship; use 1.0.24:
micromamba install -p ~/quadrucat_gz/env -c robostack-jazzy -c conda-forge "ros2-ros-gz-bridge=1.0.24"
```

## Native Ubuntu 22.04 + ROS 2 Humble + Gazebo Harmonic (what was used on the laptop)

Humble's default Gazebo is Fortress, so Harmonic needs the OSRF packages and `gz_ros2_control` built from source:

```bash
# Gazebo Harmonic from packages.osrfoundation.org (gazebo-stable), plus ROS 2 Humble from apt:
sudo apt install gz-harmonic ros-humble-ros-gzharmonic ros-humble-ros2-control ros-humble-ros2-controllers \
                 ros-humble-robot-state-publisher ros-humble-xacro python3-colcon-common-extensions
# gz_ros2_control for Harmonic, branch humble of github.com/ros-controls/gz_ros2_control:
mkdir -p ~/gz_ros2_control_ws/src && cd ~/gz_ros2_control_ws/src
git clone -b humble https://github.com/ros-controls/gz_ros2_control
source /opt/ros/humble/setup.bash && export GZ_VERSION=harmonic
cd ~/gz_ros2_control_ws && colcon build --symlink-install
# the deploy package, as in Setup above:
mkdir -p ~/quadrucat_ws/src && ln -s /path/to/quadrucat/ros2/quadrucat_deploy ~/quadrucat_ws/src/
cd ~/quadrucat_ws && colcon build --symlink-install
```

In every shell, source in this order: `/opt/ros/humble/setup.bash`, `export GZ_VERSION=harmonic`,
`~/gz_ros2_control_ws/install/setup.bash`, `~/quadrucat_ws/install/setup.bash`. Then run
`export PYTHONPATH=/path/to/quadrucat:$PYTHONPATH` instead of the `pip install -e` (prepend: the ROS setup
files put ROS's own Python packages in `PYTHONPATH`, and overwriting it breaks `ros2`). The ROS Python here is the system 3.10,
while the training venv is 3.11.

## Environment settings (needed on native Linux)

Without these settings, Gazebo looked broken on the laptop: slow, and the robot walked on the first launch but fell
on the second. Set them before every `ros2 launch`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
pkill -f '^gz sim -r'; sleep 2; pkill -9 -f '^gz sim -r'      # a Gazebo server left over by the last launch
```

1. **Thread settings.** NumPy's OpenBLAS starts a thread on every core for each tiny matrix product of the policy.
   The node then took ~11 cores, Gazebo ran at 0.35x real time, and "PD over ROS" torques arrived at ~140 Hz instead
   of 500 Hz.
2. **Protobuf setting.** `pd:=gazebo` and `push:=true` import Gazebo's apt Python messages (`gz.msgs10`), which were
   generated by an old protoc. A protobuf 5.x from pip (here 5.29 in `~/.local`) refuses them ("Descriptors cannot be
   created directly"), and the policy node dies. The pure-Python backend accepts them: only small messages are
   sent, so it costs ~2 ms of CPU per second.
3. **Leftover server.** When a `ros2 launch` ends, its `gz sim` server sometimes survives ("failed to terminate 5
   seconds after receiving SIGINT"). The next launch then runs beside it on the same topics, the policy gets
   mixed-up states from two simulations, and the robot falls.

`versions/final_night_2026-12/queue/gz_eval.sh` does all of this and runs the full Gazebo protocol for one run: 14
headless launches, ~30 min of CPU. Copy it to `runs/_queue/` and edit the `source` lines at its top to your own
workspaces. Then `bash runs/_queue/gz_eval.sh runs/<run>` writes `runs/<run>/eval/gazebo*.json`. The protocol:
3 repetitions each of Gazebo PD and PD over ROS, with and without pushes, plus 1 repetition at 1/4 speed with and
without pushes.

## Run

```bash
# Robot only (no policy = no torques, so it will sink to the ground; checks spawning/topics)
ros2 launch quadrucat_deploy gazebo.launch.py

# Policy, interactive
ros2 launch quadrucat_deploy gazebo.launch.py policy_path:=/abs/path/runs/<run>/policy.npz
ros2 topic pub -r 10 /cmd_vel geometry_msgs/Twist "{linear: {x: 0.5}}"

# Policy, scripted evaluation with the same commands as configs/base.yaml (20 s each)
ros2 launch quadrucat_deploy gazebo.launch.py policy_path:=/abs/.../policy.npz headless:=true \
    log_csv:=/tmp/gz_eval.csv \
    eval_commands:="[0.5,0,0, 1.0,0,0, -0.5,0,0, 0,0.4,0, 0,0,1.0, 0.6,0,0.6]"
python scripts/analyze_gazebo_log.py /tmp/gz_eval.csv --run-dir runs/<run> --tag gazebo
python scripts/compare_sims.py collect runs/<run>   # versions/<v>/report.md: MuJoCo vs Gazebo

# Same with the physics capped at 1/4 speed (250 steps/s), so the ROS nodes keep up:
ros2 launch quadrucat_deploy gazebo.launch.py policy_path:=... headless:=true sim_rate_hz:=250 \
    log_csv:=/tmp/gz_slow.csv eval_commands:="[...]"
python scripts/analyze_gazebo_log.py /tmp/gz_slow.csv --run-dir runs/<run> --tag gazebo_slow
```

Several logs of the same eval can be pooled as repetitions:
`analyze_gazebo_log.py rt0.csv rt1.csv rt2.csv --tag gazebo`. The node first ramps the robot to the
default pose (2 s, logged as segment -1); logs where it was not upright when the policy started are
dropped. Gait metrics use foot contacts from the foot height (forward kinematics, < 2.8 cm), because
the bridged contact-sensor messages arrive in bursts.

## Terrain (rough ground, stairs, drops, beams; see `TERRAIN.md`)

`terrain_type:=<rough|stairs_up|stairs_down|boxes|beam> terrain_level:=<0-9>` replaces the flat floor by
that tile of the training map, as a mesh with the same triangles as MuJoCo's heightfield
(`quadrucat/gazebo_terrain.py`, written to `/tmp/quadrucat_terrain/`). The robot starts on a flat
run-up 0.6 m before the tile, facing it; the node holds heading 0 (as the training heading command) and,
for policies with a height scan, computes the scan from the odometry pose on the same map.

```bash
export PYTHONPATH=$PWD:$PYTHONPATH   # from the repo root: the node and the launch file import quadrucat
ros2 launch quadrucat_deploy gazebo.launch.py policy_path:=$PWD/runs/<run>/policy.npz headless:=true     pd:=gazebo terrain_type:=beam terrain_level:=3 eval_commands:="[0.4,0,0]" eval_segment_s:=14     log_csv:=/tmp/beam_l3_r0.csv
# every type x level 0/3/6/9, 2 repetitions, analysis and versions/ report (~25 min):
ros2/terrain_eval.sh runs/<run>
```

A crossing succeeds when the trunk reaches 0.5 m before the far edge of the tile without falling
(flip, trunk on the ground, or below the beam top), the same rule as `scripts/evaluate_terrain.py`.
Results: `runs/<run>/eval_terrain/gazebo_terrain.json` -> `versions/<v>/report.md`.

## Package contents

| File | What |
|---|---|
| `urdf/go1.urdf` | **Generated** by `scripts/mjcf_to_urdf.py` from the training MjModel: same masses, inertias, joint frames/axes/limits, joint friction, feet; plus ros2_control (effort), IMU sensor at the MuJoCo IMU site and odometry. Do not edit by hand. |
| `meshes/` | Visual meshes from MuJoCo Menagerie (BSD-3, license included). |
| `worlds/flat.sdf` | Flat ground, friction 0.6 (as in training), 1 ms physics step. |
| `config/controllers.yaml` | joint_state_broadcaster + effort forward_command_controller (`joint_commands`). |
| `config/bridge.yaml` | `/clock`, `/imu`, `/odom`, `/contact/<foot>` from Gazebo to ROS. |
| `config/policy.yaml` | Policy node parameters. |
| `launch/gazebo.launch.py` | Gazebo + robot + bridge + controllers, then the policy (if `policy_path` is set). |
| `launch/policy.launch.py` | Policy node only (when the simulation is started separately). |
| `quadrucat_deploy/policy_node.py` | Observation → NumPy policy → PD torques; CSV logging; eval mode. |

## What is verified (tests in `tests/`, run without ROS)

* **Robot model**: the URDF loaded back into MuJoCo reproduces every body pose of the training
  model at random joint configurations, and every link's mass and inertia tensor.
* **Observation**: `quadrucat.observation` rebuilt from raw state (trunk twist + IMU + joints)
  equals MuJoCo's IMU sensors and the env observation. This caught a subtle detail: the env's
  "last action" slot is the action from **two** control steps ago (`ActionHistory`).
* **PD control**: in plain MuJoCo, applying our PD torques (`sim2sim_mujoco.py --control effort`)
  gives the same trajectories as MuJoCo's position actuators used in training.

## Known differences MuJoCo → Gazebo (expected sources of the transfer gap)

* Contact model and solver (MuJoCo soft contacts, 1 solver iteration, 4 ms step vs Gazebo's
  physics engine at 1 ms).
* Joint **armature** (rotor inertia, 0.005 kg·m² in MuJoCo) has no URDF/Gazebo equivalent.
* Sensor timing: the node uses the latest message from each topic; MuJoCo's sensors are exact.
* `odom` comes from Gazebo's OdometryPublisher (ground truth, body-frame twist). Check the
  frame on first run: standing still, `vx, vy ≈ 0`; walking forward, `vx > 0`.

## First-run checklist

1. `ros2 launch quadrucat_deploy gazebo.launch.py` and check `ros2 topic hz /imu /odom /joint_states`.
2. `ros2 control list_controllers` shows both controllers active.
3. Start the policy with a zero command: the robot should stand. If it collapses, check joint
   order (`metadata.joint_names`) and the sign/frame of `/imu` orientation and `/odom` twist.
4. If the robot walks on the first launch but falls on the next one, or the simulation runs slowly, see
   [Environment settings](#environment-settings-needed-on-native-linux). `pgrep -af 'gz sim'` shows a leftover
   server.
