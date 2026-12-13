# Final night, 12-13 Dec 2026: how much delay can the cat walk learn, and how much memory does it need?

One night of training on the laptop (RTX 4060 8 GB, Ryzen 9 7940HS, native Ubuntu 22.04) with an unattended job
queue, plus the first Gazebo evaluations on native Linux (ROS 2 Humble, Gazebo Harmonic 8.11). Each training run is
300M steps (8192 environments, 25 min). Every result below is mean ± std over seeds and comes from the repo's own
evaluation scripts. Per-seed numbers: `versions/<variant>/{mujoco,gazebo}/s<seed>/`. Per-variant reports:
`versions/<variant>/report.md`, rebuilt by `scripts/compare_sims.py`.

## Question and hypothesis

The baseline is Fernanda's `v3_latency_hist3`. In training, every action reaches the motors after a random delay of
0-40 ms (0-2 control steps of 20 ms), and the policy sees its last 3 actions in the observation. This transfers to
Gazebo with no falls and ~95% register hits.

In RL terms, the delay makes the problem partially observable: the state no longer contains the actions that were
sent but have not reached the motors yet. The action history is a finite-memory stand-in for that missing state.
Two questions, each variant changes one or both of these:

1. **Delay range:** can the cat walk learn twice the delay (0-80 ms), and what does that cost?
2. **Memory length:** how many past actions must the policy see for a given delay range?

**Hypothesis:** with up to 4 steps of delay (80 ms), 3 remembered actions cannot cover the oldest action still on
its way to the motors. So at 80 ms, a memory of 5 actions should beat a memory of 3.

| version | actions seen | delay in training | config |
|---|---|---|---|
| `hist3_local` | 3 | 0-40 ms | `experiments/cat_walk_v3_latency_hist3.yaml`: the baseline itself, re-trained here as the control |
| `hist3_lat80` | 3 | **0-80 ms** | `experiments/cat_walk_hist3_lat80.yaml` |
| `hist5` | **5** | 0-40 ms | `experiments/cat_walk_hist5.yaml` |
| `hist5_lat80` | **5** | **0-80 ms** | `experiments/cat_walk_hist5_lat80.yaml` |
| `hist1_local` | **1** | 0-40 ms | `experiments/cat_walk_hist1.yaml` (= `v3_latency`); fill runs, fewer seeds |
| `hist1_lat80` | **1** | **0-80 ms** | `experiments/cat_walk_hist1_lat80.yaml`; fill runs, fewer seeds |

Besides the usual evaluations (clean, pushes, 2x observation noise, footfalls, sim2sim), every run got two stress
tests in MuJoCo MJX without pushes:

- **Delay sweep** (`evaluate_cat.py --tag lat1..lat5`): every action reaches the motors exactly k control steps late,
  20-100 ms. That is beyond the 0-40 ms training range, and 100 ms is beyond every training range.
- **Motor mismatch** (`--tag kp28`, `kp42`): motor stiffness Kp at 0.8x and 1.2x of the trained 35 N·m/rad. This is a
  model error that the delay training was not designed for.

## Results: MuJoCo MJX

![falls and register hits vs delay](presentation/delay_sweep.png)

### Clean test (MuJoCo MJX, no delay, no pushes)

| version | actions seen | delay in training | seeds | register error [cm] | register hits | 3 feet down | duty factor | lin. vel. error [m/s] | pushes: falls |
|---|---|---|---|---|---|---|---|---|---|
| `hist1_local` | 1 | 0-40 ms | 2 | 1.2 ± 0.1 | 95% ± 1% | 78% ± 4% | 0.68 ± 0.03 | 0.103 ± 0.014 | 0% ± 0% |
| `hist3_local` | 3 | 0-40 ms | 3 | 0.9 ± 0.1 | 93% ± 2% | 77% ± 2% | 0.67 ± 0.00 | 0.095 ± 0.010 | 0% ± 0% |
| `hist5` | 5 | 0-40 ms | 3 | 0.9 ± 0.2 | 93% ± 4% | 80% ± 2% | 0.68 ± 0.02 | 0.094 ± 0.001 | 0% ± 0% |
| `hist1_lat80` | 1 | 0-80 ms | 1 | 1.5 | 89% | 73% | 0.68 | 0.108 | 3% |
| `hist3_lat80` | 3 | 0-80 ms | 3 | 1.3 ± 0.1 | 92% ± 1% | 75% ± 1% | 0.66 ± 0.00 | 0.096 ± 0.002 | 0% ± 0% |
| `hist5_lat80` | 5 | 0-80 ms | 3 | 1.2 ± 0.1 | 91% ± 3% | 77% ± 2% | 0.67 ± 0.01 | 0.100 ± 0.005 | 0% ± 0% |

### Delay sweep, falls (MuJoCo MJX, every action reaches the motors k x 20 ms late)

| version | seeds | 0 ms | 20 ms | 40 ms | 60 ms | 80 ms | 100 ms |
|---|---|---|---|---|---|---|---|
| `hist1_local` | 2 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 1% ± 1% | 70% ± 10% |
| `hist3_local` | 3 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 6% ± 6% | 44% ± 8% |
| `hist5` | 3 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 33% ± 11% |
| `hist1_lat80` | 1 | 0% | 0% | 0% | 0% | 0% | 0% |
| `hist3_lat80` | 3 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% |
| `hist5_lat80` | 3 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% |

### Delay sweep, register hits (MuJoCo MJX, every action reaches the motors k x 20 ms late)

| version | seeds | 0 ms | 20 ms | 40 ms | 60 ms | 80 ms | 100 ms |
|---|---|---|---|---|---|---|---|
| `hist1_local` | 2 | 95% ± 1% | 95% ± 2% | 93% ± 3% | 85% ± 6% | 70% ± 9% | 35% ± 6% |
| `hist3_local` | 3 | 93% ± 2% | 94% ± 2% | 92% ± 2% | 84% ± 3% | 67% ± 2% | 36% ± 10% |
| `hist5` | 3 | 93% ± 4% | 93% ± 5% | 92% ± 5% | 84% ± 3% | 68% ± 4% | 42% ± 2% |
| `hist1_lat80` | 1 | 89% | 92% | 92% | 90% | 87% | 81% |
| `hist3_lat80` | 3 | 92% ± 1% | 94% ± 2% | 94% ± 3% | 92% ± 2% | 88% ± 1% | 80% ± 2% |
| `hist5_lat80` | 3 | 91% ± 3% | 93% ± 3% | 91% ± 3% | 91% ± 3% | 89% ± 3% | 83% ± 2% |

### Motor stiffness mismatch (MuJoCo MJX, no delay; trained with Kp 35)

| version | seeds | Kp 28: falls | Kp 28: register hits | Kp 28: lin. error | Kp 35: register hits | Kp 35: lin. error | Kp 42: falls | Kp 42: register hits | Kp 42: lin. error |
|---|---|---|---|---|---|---|---|---|---|
| `hist1_local` | 2 | 0% ± 0% | 93% ± 2% | 0.093 ± 0.006 | 95% ± 1% | 0.103 ± 0.014 | 0% ± 0% | 91% ± 1% | 0.119 ± 0.015 |
| `hist3_local` | 3 | 0% ± 0% | 96% ± 2% | 0.086 ± 0.007 | 93% ± 2% | 0.095 ± 0.010 | 0% ± 0% | 88% ± 2% | 0.116 ± 0.015 |
| `hist5` | 3 | 0% ± 0% | 96% ± 4% | 0.088 ± 0.004 | 93% ± 4% | 0.094 ± 0.001 | 0% ± 0% | 86% ± 6% | 0.105 ± 0.005 |
| `hist1_lat80` | 1 | 0% | 85% | 0.106 | 89% | 0.108 | 0% | 86% | 0.131 |
| `hist3_lat80` | 3 | 0% ± 0% | 95% ± 1% | 0.095 ± 0.004 | 92% ± 1% | 0.096 ± 0.002 | 0% ± 0% | 85% ± 1% | 0.112 ± 0.005 |
| `hist5_lat80` | 3 | 0% ± 0% | 96% ± 3% | 0.098 ± 0.004 | 91% ± 3% | 0.100 ± 0.005 | 0% ± 0% | 83% ± 1% | 0.123 ± 0.009 |

## Results: Gazebo (native Linux)

Same protocol and tags as Fernanda's reports (`runs/_queue/gz_eval.sh`, copied to `queue/`):

- **Gazebo PD** (`pd:=gazebo`): the policy node sends joint targets, and Gazebo runs the PD at every physics step.
- **PD over ROS** (`pd:=ros`): the Python node computes the PD torques at 500 Hz and sends them through ros2_control.
- **1/4 speed:** the physics is capped at `sim_rate_hz:=250`.

Each seed has 3 repetitions at full speed and 1 at 1/4 speed, using the 4 cat-walk eval commands of 20 s each. The
evaluations ran on the CPU next to the GPU training, at a real-time factor of 0.90-1.00 at full speed.

![Gazebo register hits](presentation/gazebo.png)

### Gazebo, register hits

| version | seeds | Gazebo PD | PD over ROS | PD over ROS, 1/4 speed | Gazebo PD, pushes | PD over ROS, pushes | PD over ROS, 1/4 speed, pushes |
|---|---|---|---|---|---|---|---|
| `hist1_local` | 1 | 96% | 98% | 99% | 90% | 93% | 90% |
| `hist3_local` | 3 | 94% ± 5% | 97% ± 3% | 99% ± 2% | 88% ± 4% | 89% ± 5% | 89% ± 1% |
| `hist5` | 3 | 98% ± 2% | 95% ± 8% | 100% ± 0% | 92% ± 3% | 89% ± 5% | 90% ± 0% |
| `hist3_lat80` | 3 | 90% ± 9% | 92% ± 6% | 95% ± 9% | 86% ± 7% | 87% ± 2% | 88% ± 4% |
| `hist5_lat80` | 3 | 87% ± 16% | 92% ± 8% | 92% ± 11% | 82% ± 11% | 89% ± 4% | 84% ± 3% |

### Gazebo, register error [cm]

| version | seeds | Gazebo PD | PD over ROS | PD over ROS, 1/4 speed | Gazebo PD, pushes | PD over ROS, pushes | PD over ROS, 1/4 speed, pushes |
|---|---|---|---|---|---|---|---|
| `hist1_local` | 1 | 2.1 | 1.7 | 1.6 | 2.4 | 1.7 | 1.7 |
| `hist3_local` | 3 | 2.6 ± 0.4 | 2.0 ± 0.6 | 2.0 ± 0.4 | 2.9 ± 0.4 | 2.4 ± 0.4 | 2.3 ± 0.2 |
| `hist5` | 3 | 2.5 ± 0.2 | 2.0 ± 0.7 | 1.9 ± 0.2 | 2.6 ± 0.4 | 2.2 ± 0.4 | 2.2 ± 0.2 |
| `hist3_lat80` | 3 | 2.4 ± 0.3 | 2.1 ± 0.5 | 2.1 ± 0.5 | 2.8 ± 0.3 | 2.3 ± 0.3 | 2.3 ± 0.3 |
| `hist5_lat80` | 3 | 2.8 ± 0.6 | 1.9 ± 0.1 | 2.1 ± 0.4 | 2.9 ± 0.5 | 2.2 ± 0.2 | 2.5 ± 0.3 |

### Gazebo, lin. vel. error [m/s]

| version | seeds | Gazebo PD | PD over ROS | PD over ROS, 1/4 speed | Gazebo PD, pushes | PD over ROS, pushes | PD over ROS, 1/4 speed, pushes |
|---|---|---|---|---|---|---|---|
| `hist1_local` | 1 | 0.093 | 0.098 | 0.098 | 0.153 | 0.157 | 0.190 |
| `hist3_local` | 3 | 0.091 ± 0.019 | 0.102 ± 0.016 | 0.095 ± 0.017 | 0.157 ± 0.011 | 0.170 ± 0.013 | 0.195 ± 0.010 |
| `hist5` | 3 | 0.079 ± 0.009 | 0.094 ± 0.012 | 0.084 ± 0.007 | 0.148 ± 0.007 | 0.159 ± 0.006 | 0.186 ± 0.007 |
| `hist3_lat80` | 3 | 0.073 ± 0.010 | 0.081 ± 0.002 | 0.077 ± 0.006 | 0.151 ± 0.005 | 0.160 ± 0.004 | 0.193 ± 0.003 |
| `hist5_lat80` | 3 | 0.079 ± 0.005 | 0.095 ± 0.005 | 0.086 ± 0.007 | 0.155 ± 0.007 | 0.162 ± 0.003 | 0.193 ± 0.006 |

### Gazebo, falls

| version | seeds | Gazebo PD | PD over ROS | PD over ROS, 1/4 speed | Gazebo PD, pushes | PD over ROS, pushes | PD over ROS, 1/4 speed, pushes |
|---|---|---|---|---|---|---|---|
| `hist1_local` | 1 | 0% | 0% | 0% | 0% | 0% | 0% |
| `hist3_local` | 3 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% |
| `hist5` | 3 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% |
| `hist3_lat80` | 3 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% |
| `hist5_lat80` | 3 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% |

For comparison, Fernanda's results under WSL (`versions/v3_latency*/report.md`), register hits:

| | Gazebo PD | PD over ROS | 1/4 speed |
|---|---|---|---|
| `v3_latency` (1 action, 0-40 ms) | 82 ± 9% | 91 ± 2% | 83 ± 11% |
| `v3_latency_hist3` (3 actions, 0-40 ms) | 93 ± 9% | 97 ± 4% | 95 ± 7% |

## Native Linux findings (Gazebo on this laptop)

At first, the Gazebo runs on this laptop looked broken. The robot walked on the first launch and fell on the second,
and the simulation was slow. There were three causes, all in the environment, not the policy:

1. **OpenBLAS thread oversubscription → 0.35x real time.** The NumPy in `~/.local`, installed for ROS 2 Humble, uses
   OpenBLAS 0.3.23. It starts a thread on every core for each tiny matrix product. The policy node then used ~11 CPU
   cores, Gazebo ran at 0.35x real time, and the "PD over ROS" torques arrived at 133-150 Hz instead of 500 Hz.
   - **Fix:** `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` for the launch. Gazebo then runs at 1.0x real
     time.
2. **A Gazebo server left over after each launch → falls on the second launch.** When a `ros2 launch` ends, the
   `gz sim -s` server sometimes survives: launch logs that it "failed to terminate 5 seconds after receiving SIGINT".
   The next launch then starts a second server on the same gz-transport topics. The policy gets mixed-up states from
   two simulations, and the robot falls.
   - **Fix:** `pkill -f '^gz sim -r'` before every launch.
3. **Protobuf version clash → policy node crash in `pd:=gazebo` and with pushes.** These modes import Gazebo's apt
   Python messages (`gz.msgs10`), which were generated by an old protoc. The protobuf 5.29 in `~/.local` refuses them
   ("Descriptors cannot be created directly").
   - **Fix:** `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`. Only small messages are sent, so this costs ~2 ms of CPU
     per second.

All three fixes are environment variables or commands in `queue/gz_eval.sh`. Nothing in the ROS setup was changed or
rebuilt. With them, a v3 policy transfers cleanly: `v3_local` s0 gave 0 falls, 1.5 cm register error and 100% hits,
the same as Fernanda's v3 Gazebo result (1.9 cm, 98%).

**Consequence for the earlier Gazebo results.** On this laptop, "PD over ROS" is as good as Gazebo PD (tables above).
Under WSL, Fernanda measured 0.6-0.8x real time and a lag in "PD over ROS". Part of that lag may be the same OpenBLAS
oversubscription. This was not tested on WSL. The fix there would be the same environment variables.

A permanent fix would set these variables for the policy node in `ros2/quadrucat_deploy/launch/gazebo.launch.py` and
stop the server on exit. That is not done: it changes the deploy package, so it needs the team's approval.

## Conclusions

1. **The delay range in training is what matters.**
   - **No falls with 0-80 ms training:** every variant trained with 0-80 ms has 0% falls at every tested delay,
     including 100 ms, which no variant saw in training. That holds with a memory of 1, 3 or 5 actions.
   - **0-40 ms training breaks down past the trained range:** with 1 or 3 actions they start to fall at 80 ms (1-6%),
     and all of them fall in 33-70% of the episodes at 100 ms.
   - **Register hits:** at 100 ms the 0-80 ms policies keep 80-83%, the 0-40 ms ones 35-42%.
   - **Cost:** about +0.3 cm of register error (0.9 → 1.2-1.3 cm) in the clean test. Register hits, gait, tracking
     and push robustness stay the same (92 vs 93% hits, 0.096 vs 0.095 m/s).
2. **Memory length barely matters.**
   - **Within the trained range** (clean test, 20-60 ms), 1, 3 and 5 remembered actions are within seed noise.
   - **Only beyond the trained range** does a longer memory degrade more gracefully, for the 0-40 ms policies:
     at 100 ms, falls are 70% (1 action) → 44% (3) → 33% (5).
   - **With 0-80 ms training** the memory length makes no difference.
3. **The hypothesis is rejected.** At 80 ms, `hist3_lat80` and `hist5_lat80` perform the same: 0% falls, 88 vs 89%
   hits. Even 1 action (`hist1_lat80`, 1 seed) reaches 87%. So the policy does not need to see the oldest action
   still on its way to the motors. A likely reason: the joint positions and velocities in the observation already
   show the effect of the actions that arrived, so recent history plus the measured state is enough to adapt.
   This explanation was not tested.
4. **±20% motor stiffness costs little, and delay training does not change that.**
   - **No variant falls** with Kp 28 or 42.
   - **A softer motor (Kp 28)** even gives slightly more register hits for the 3- and 5-action variants
     (+3-5 points); the 1-action ones lose 2-4.
   - **A stiffer motor (Kp 42)** costs 3-8 points of register hits and 0.01-0.02 m/s of tracking.
   - **The same for all variants:** this robustness comes from the existing training (domain randomization, noise),
     not from the delay.
5. **Gazebo:**
   - **Every policy transfers:** 0 falls in all 6 conditions for all 12 main runs, pushes and 1/4-speed physics
     included. Register hits are 82-100%.
   - **Variant differences in Gazebo are within seed noise** (std up to 16 points). For example, `hist5_lat80` s0
     gets 68% with Gazebo PD, s1 99%.
   - **0-80 ms training buys nothing in Gazebo,** where the delay is small. On average those policies land the
     register a few points less often (87-95% vs 94-100% without pushes).
   - **PD over ROS ≈ Gazebo PD** on native Linux; see the findings above.
   - **One remembered action also transfers on this machine.** `hist1_local` s0 (= the `v3_latency` config) got 96%
     register hits with Gazebo PD (2.1 cm) and 98% with PD over ROS, no falls. Fernanda measured 82 ± 9% for the
     same config under WSL, which was the reason to move to 3 actions. With a single seed, this does not show that
     3 actions are unnecessary in Gazebo. But it fits the MuJoCo result and the native Linux findings: part of
     the WSL gap may have been the machine.
6. **Recommendation:**
   - **Keep `v3_latency_hist3`** (0-40 ms, 3 actions) as the baseline for simulation and Gazebo.
   - **For the real robot, use 0-80 ms training if the delay could exceed 40 ms** (Wi-Fi, a loaded onboard computer).
     It is cheap insurance: no falls up to 100 ms for 0.3 cm of register error.
   - **A longer action memory is not needed.**

## Limits

- **Seeds:** 3 seeds per main variant. The `hist1_*` fill runs have only 1-2 seeds, so their numbers are indicative.
- **Gazebo evaluation:** 3 repetitions per seed, 4 commands of 20 s each. Gazebo results vary more between seeds than
  between variants, so small Gazebo differences are not significant. Only seed 0 of `hist1_local` was evaluated in
  Gazebo, and `hist1_lat80` was not evaluated there.
- **Delay sweep:** uses a fixed delay, while training uses a random one. It runs in MuJoCo only; real ROS delays are
  only seen in the "PD over ROS" Gazebo runs.
- **Motor mismatch:** only a symmetric scaling of Kp (0.8x and 1.2x) was tested. Damping, friction, torque limits and
  the motor model itself were not changed.
- **Register metric:** MuJoCo counts a foot as on the ground from its contact sensor, Gazebo from forward kinematics
  (foot centre < 2.8 cm high). So the gait numbers compare closely, but not exactly, between the two simulators.
- **CPU load:** training shared the CPU with Gazebo, which made a job 35 min instead of 32. This does not change the
  results: same seeds and steps, and the evaluation is deterministic per seed.
- **No hardware test.**

## How to reproduce

Everything below runs from the repo root. Trained runs go to `runs/`, which git ignores (as for every version in
this repo). So the trained policies are not in git; the committed results are the per-seed JSONs in
`versions/<variant>/`. Same seed and config should give results within the seed noise of the tables. Bit-identical
numbers are not guaranteed on another GPU or driver.

**1. Setup** as in the main [README](../../README.md#setup): Python 3.11 venv in `.venv`, `pip install -r
requirements.txt`, `pip install -e . --no-deps`. Used here: one RTX 4060 8 GB. One run (300M steps, 8192 environments)
takes ~25 min to train and ~8 min for the evaluations below.

**2. Train one variant and seed.** The configs are the exact settings the runs used: each run's resolved
`runs/<run>/config.yaml` equals them, except for the notes. `--name` sets the version name that `compare_sims.py`
groups by:

```bash
source .venv/bin/activate
export MUJOCO_GL=egl JAX_PLATFORMS=cuda
python scripts/train.py --config configs/experiments/cat_walk_v3_latency_hist3.yaml --seed 0 --name hist3_local
python scripts/train.py --config configs/experiments/cat_walk_hist3_lat80.yaml      --seed 0 --name hist3_lat80
python scripts/train.py --config configs/experiments/cat_walk_hist5.yaml            --seed 0 --name hist5
python scripts/train.py --config configs/experiments/cat_walk_hist5_lat80.yaml      --seed 0 --name hist5_lat80
python scripts/train.py --config configs/experiments/cat_walk_hist1.yaml            --seed 0 --name hist1_local
python scripts/train.py --config configs/experiments/cat_walk_hist1_lat80.yaml      --seed 0 --name hist1_lat80
```

Seeds used: 0, 1, 2 for the four main variants, 0 and 1 for `hist1_local`, 0 for `hist1_lat80`. The plan
(`queue/final_plan.txt`) wrote the same variants as `--set` overrides of the baseline config; they are equivalent.

**3. Evaluate the run** (`R=runs/<name>_s<seed>_<date>`). These are the commands of `evaluate()` in
`queue/final.sh`:

```bash
NOPUSH=env.overrides.pert_config.enable=false; PUSH=env.overrides.pert_config.enable=true
python scripts/evaluate.py $R --video --set $NOPUSH
python scripts/evaluate.py $R --tag pushes --set $PUSH
python scripts/evaluate.py $R --tag noise2x --set $NOPUSH env.overrides.noise_config.level=2.0
python scripts/evaluate_cat.py $R --video --set $NOPUSH
python scripts/evaluate_cat.py $R --tag pushes --set $PUSH
for k in 1 2 3 4 5; do       # delay sweep: every action k x 20 ms late
  python scripts/evaluate_cat.py $R --tag lat$k --set $NOPUSH \
    env.overrides.action_latency_steps_min=$k env.overrides.action_latency_steps_max=$k
done
python scripts/evaluate_cat.py $R --tag kp28 --set $NOPUSH env.overrides.Kp=28.0     # motor stiffness 0.8x
python scripts/evaluate_cat.py $R --tag kp42 --set $NOPUSH env.overrides.Kp=42.0     # motor stiffness 1.2x
python scripts/analyze_footfalls.py $R
python scripts/export_policy.py $R          # -> $R/policy.npz, needed for Gazebo
python scripts/sim2sim_mujoco.py $R
```

To run the whole night unattended instead, copy the queue to `runs/_queue/`, where its paths point. Set the
`DEADLINE` line in `final.sh` to your own time, then start it as its header says:

```bash
mkdir -p runs/_queue && cp versions/final_night_2026-12/queue/{final.sh,final_plan.txt,gz_eval.sh,gz_chain.sh,thermal_watchdog.sh} runs/_queue/
```

**4. Gazebo** (CPU only, ~30 min per run, can run next to training). Used here: Ubuntu 22.04, ROS 2 **Humble**, Gazebo
**Harmonic** 8.11 with `gz_ros2_control` built from source for Harmonic (`GZ_VERSION=harmonic`). The install
commands are in [`ros2/README.md`](../../ros2/README.md), section "Native Ubuntu 22.04 + ROS 2 Humble + Gazebo
Harmonic"; the Jazzy setup there should work the same. Build `ros2/quadrucat_deploy` in a colcon workspace
(here `~/quadrucat_ws`, with a symlink to the package). Then **edit the `source` lines at the top of
`gz_eval.sh` to your own ROS workspaces**: the ones there are this laptop's. Keep its three environment fixes (see
"Native Linux findings"). Then run:

```bash
bash runs/_queue/gz_eval.sh $R                     # 14 headless launches -> $R/eval/gazebo*.json
bash runs/_queue/gz_chain.sh runs/<run1> runs/<run2>  # several runs one after another, skips finished ones
```

`REPS=3` (the default) is the number of repetitions at full speed.

**5. Tables and figures:**

```bash
python scripts/compare_sims.py collect runs/hist*_s*_2026*   # -> versions/<variant>/{mujoco,gazebo}/s<seed>/, report.md
python scripts/final_night_tables.py                         # the markdown tables of this README
python scripts/plot_final_night.py                           # presentation/*.png and presentation/data/*.csv
```

## How it was run (this night)

`queue/final.sh` trained the jobs of `queue/final_plan.txt` until a GPU deadline of 07:30. It re-reads the plan
before every job, and each job is train → evaluate → stress tests → export → sim2sim → plots.
`queue/thermal_watchdog.sh` was ready to pause training if the GPU or CPU got too hot; it never needed to (GPU
≤ 81 °C). `queue/gz_eval.sh` is one Gazebo evaluation, and `queue/gz_chain.sh` ran several of them one after another
on the CPU. `queue/queue_log.txt` is the log of every job.
