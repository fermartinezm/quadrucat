# Laptop runs, 5-7 Dec 2026: seeds, robustness variants and reward ablations

About 40 hours of training on one laptop (ASUS Vivobook Pro, RTX 4060 8 GB, Ryzen 9 7940HS) with an unattended job
queue. Every result is MuJoCo MJX, mean ± std over seeds, with the repo's own evaluation scripts. The per-seed
numbers are in `versions/<version>/mujoco/s<seed>/`, and `versions/<version>/report.md` + `versions/summary.md` are
rebuilt by `scripts/compare_sims.py`. The Kaggle results already in the repo are untouched: `base` and `v2`
only gained seeds.

What was run:

- **Seeds** for the versions that had one: `base` (1 → 3 seeds), `v2` (1 → 4), and `v1` re-trained for 500M
  steps (`v1_500m`, 3 seeds) to test whether v1 only needed longer training.
- **Robustness and algorithm variants of the base walker** (3 seeds each): no domain randomization, no observation
  noise, trained with pushes, and SAC instead of PPO.
- **Reward ablations** (one reward scale set to 0, all else equal, 3 seeds each): 8 terms of the base walker and
  5 terms of the v3 cat walk, plus `v3_local`: v3 itself re-trained on this GPU as the control for the v3 ablations.

## Base walker (configs/base.yaml): velocity tracking

Lower error is better. "pushes" = the Playground kicks (up to 3 m/s every 1-3 s); "2x obs. noise" = the
training observation noise doubled at test time.

| version | seeds | lin. vel. error [m/s] | yaw error [rad/s] | pushes: lin. error | pushes: falls | 2x obs. noise: lin. error |
|---|---|---|---|---|---|---|
| base | 3 | 0.076 ± 0.001 | 0.080 ± 0.003 | 0.139 ± 0.003 | 0 ± 0% | 0.100 ± 0.003 |
| base_pushes | 3 | 0.083 ± 0.003 | 0.085 ± 0.003 | 0.136 ± 0.002 | 0 ± 0% | 0.108 ± 0.001 |
| base_no_dr | 3 | 0.075 ± 0.004 | 0.071 ± 0.002 | 0.146 ± 0.003 | 2 ± 1% | 0.098 ± 0.003 |
| base_no_noise | 3 | 0.062 ± 0.005 | 0.037 ± 0.001 | 0.127 ± 0.001 | 2 ± 2% | 0.164 ± 0.013 |
| base_sac | 3 | 0.252 ± 0.011 | 0.243 ± 0.034 | 0.273 ± 0.012 | 1 ± 1% | 0.249 ± 0.026 |
| base_no_feet_clearance | 3 | 0.055 ± 0.003 | 0.083 ± 0.001 | 0.120 ± 0.001 | 0 ± 1% | 0.082 ± 0.002 |
| base_no_energy | 3 | 0.063 ± 0.004 | 0.082 ± 0.001 | 0.127 ± 0.003 | 1 ± 0% | 0.086 ± 0.004 |
| base_no_clearance_energy | 3 | 0.052 ± 0.003 | 0.083 ± 0.002 | 0.114 ± 0.002 | 0 ± 0% | 0.075 ± 0.003 |
| base_no_pose | 3 | 0.097 ± 0.015 | 0.146 ± 0.057 | 0.146 ± 0.006 | 1 ± 1% | 0.110 ± 0.006 |
| base_no_feet_air_time | 3 | 0.083 ± 0.007 | 0.079 ± 0.002 | 0.144 ± 0.007 | 0 ± 0% | 0.105 ± 0.003 |
| base_no_action_rate | 3 | 0.076 ± 0.001 | 0.080 ± 0.000 | 0.138 ± 0.002 | 0 ± 1% | 0.100 ± 0.004 |
| base_no_feet_slip | 3 | 0.078 ± 0.003 | 0.078 ± 0.001 | 0.139 ± 0.004 | 0 ± 0% | 0.099 ± 0.002 |
| base_no_termination | 3 | 0.076 ± 0.004 | 0.082 ± 0.001 | 0.137 ± 0.001 | 0 ± 0% | 0.104 ± 0.003 |
| base_no_orientation | 3 | 0.078 ± 0.005 | 0.082 ± 0.002 | 0.139 ± 0.002 | 0 ± 1% | 0.102 ± 0.002 |

- **PPO vs SAC:** with the repo's SAC config, SAC tracks about 3.3x worse (0.252 vs 0.076). A likely reason:
  with thousands of parallel simulators samples are cheap, which is where on-policy PPO shines; SAC's
  sample efficiency (replay buffer) buys little here. SAC was not tuned, so this compares the configs as they are.
- **Observation noise** is a robustness/accuracy trade-off: without it the policy tracks better in clean
  conditions (0.062) but degrades much more when the noise doubles (0.164 vs 0.100).
- **Domain randomization** costs nothing in nominal tracking; without it a few pushed episodes fall (2%).
- **Training with pushes** barely changes the pushed error (0.136 vs 0.139) and costs some nominal tracking.
- **Reward ablations:** `feet_clearance` and `energy` both *hurt* plain velocity tracking (removing them lowers the
  error; together 0.052, not additive). They shape the gait, not the task. Removing `pose` hurts the most (0.097, and
  noisier across seeds); `feet_air_time` a little. `action_rate`, `feet_slip`, `termination`, `orientation` make no
  measurable difference on these metrics (they may still matter for smoothness or on hardware).

## Cat walk: which reward terms make the direct register

v3 = Fernanda's 3 Kaggle seeds; `v3_local` = the same config re-trained on the laptop. "register hits" = hind foot
lands < 5 cm from where the front foot was; duty factor 0.5 = trot, higher = more feet on the ground; touchdowns =
number of foot contacts counted by `analyze_footfalls.py` in the same test (many more = feet dragging/chattering).

| version | seeds | register error [cm] | register hits | 3 feet down | duty factor | lin. vel. error [m/s] | pushes: falls | feet overlapping at touchdown | touchdowns |
|---|---|---|---|---|---|---|---|---|---|
| v3 | 3 | 0.9 ± 0.1 | 94 ± 3% | 80 ± 2% | 0.67 ± 0.03 | 0.102 ± 0.006 | 0 ± 0% | 0 ± 0% | 1442 ± 108 |
| v3_local | 3 | 0.9 ± 0.2 | 92 ± 6% | 81 ± 2% | 0.69 ± 0.02 | 0.094 ± 0.002 | 0 ± 0% | 0 ± 0% | 1485 ± 169 |
| v2 (= v3 without `feet_overlap`) | 4 | 0.8 ± 0.1 | 96 ± 2% | 82 ± 8% | 0.69 ± 0.03 | 0.089 ± 0.011 | 0 ± 0% | 29 ± 37% | 1458 ± 100 |
| v3_no_register | 3 | 18.4 ± 1.6 | 0 ± 0% | 92 ± 6% | 0.72 ± 0.04 | 0.102 ± 0.016 | 0 ± 0% | 0 ± 0% | 974 ± 51 |
| v3_no_three_foot | 4 | 4.5 ± 6.5 | 66 ± 11% | 35 ± 8% | 0.52 ± 0.03 | 0.132 ± 0.016 | 0 ± 0% | 0 ± 0% | 3454 ± 2213 |
| v3_no_track_width | 3 | 0.9 ± 0.1 | 95 ± 5% | 79 ± 2% | 0.68 ± 0.02 | 0.098 ± 0.006 | 0 ± 0% | 0 ± 0% | 1406 ± 170 |
| v3_no_clearance | 4 | 16.1 ± 6.8 | 50 ± 1%* | 45 ± 13% | 0.54 ± 0.04 | 0.105 ± 0.013 | 0 ± 0% | 0 ± 0% | 5309 ± 269 |
| v3_no_energy | 3 | 0.8 ± 0.0 | 97 ± 1% | 76 ± 1% | 0.64 ± 0.01 | 0.115 ± 0.006 | 0 ± 0% | 0 ± 0% | 1578 ± 203 |
| v1 | 1 | 19.6 | 0% | 96% | 0.74 | 0.083 | 36% | 0% | 1079 |
| v1_500m | 3 | 18.6 ± 0.6 | 0 ± 0% | 89 ± 2% | 0.72 ± 0.01 | 0.092 ± 0.006 | 22 ± 11% | 0 ± 0% | 1018 ± 63 |

\* not real register: with ~5x more touchdowns (feet dragging), some contacts land near the front foot by chance.

- **The control reproduces Fernanda's v3** on a different GPU, so the ablation differences come from the removed
  term, not from the hardware.
- **`direct_register` is necessary:** without it the register error goes back to v1's ~18 cm (0% hits).
- **`three_foot_support` is what makes it a walk:** without it the gait becomes a trot (duty factor 0.52, 35% of
  the time on 3 feet), the register gets unreliable across seeds (4.5 ± 6.5 cm) and tracking worsens.
- **`feet_clearance` is essential for the cat walk**, although removing it *helped* the base walker: without it
  the feet drag (5x more touchdowns), the register breaks (16 cm) and the gait drifts towards a trot.
- **`energy`** likewise helps the cat walk (without it tracking worsens, 0.115) while it hurt the base walker:
  a term's effect depends on the rest of the reward.
- **`foot_track_width` is redundant** in v3 (no change in any metric).
- **`feet_overlap` (v2 → v3) is insurance against bad seeds:** without it, 2 of 4 seeds keep the feet apart and 2
  land on the front foot 40-80% of the time; with it, 0% on every seed.
- **v1 does not improve with longer training** (500M steps: still ~19 cm, 0% hits, 22% falls under pushes). The
  problem was the reward, not the training budget.

## What did not work

- **Terrain training does not fit on 8 GB.** `configs/cat_terrain.yaml` crashed 3 times with
  `Failed to allocate 83361792 bytes on device 'cuda:0'` from mujoco_warp's collision code (a new 83 MB buffer every
  step): at 183M steps with 8192 envs, at 225M with 4096 envs, and again at 225M with 4096 envs and JAX limited to 60%
  of the GPU. So Warp's own memory use grows, independent of JAX. The terrain runs and their 4 ablations
  (`no_cat`, `no_curriculum`, `no_dr`, `no_leg_collision`) are not done; options: Kaggle (16 GB) or a Warp
  memory-pool setting in `scripts/train.py`.
- On Monday 06:30 Ubuntu's unattended-upgrades installed a new NVIDIA driver under the running one ("Driver/library
  version mismatch"); the queue stopped itself and resumed after a reboot. Turn off automatic upgrades on a machine
  that trains overnight.

## Code changes

- `scripts/export_policy.py`: the JAX vs exported-policy consistency check runs at full float32 matmul precision.
  On RTX 30/40 GPUs JAX uses TF32 by default, which made the check report a false MISMATCH.
- `scripts/compare_sims.py`: version entries for the runs above.

## How it was run

`queue/` holds the scripts: `overnight.sh` → `followup.sh` → `phase2.sh` ran one after another (each job = train,
then `evaluate.py` default/pushes/noise2x, and for cat-walk runs also `evaluate_cat.py`, `analyze_footfalls.py`,
`export_policy.py`, `sim2sim_mujoco.py`), with `thermal_watchdog.sh` ready to pause the queue (SIGSTOP/SIGCONT) if the
GPU or CPU got too hot (it never needed to: GPU ≤ 79 °C). `phase2.sh` reads `plan.txt` before every job, so the plan
was changed during the night from the results. `queue_log.txt` is the log of every job. A v3-type run takes
24 min of training + 4 min of evaluation on the RTX 4060 (300M steps, 8192 envs).
