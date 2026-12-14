# Versions

One folder per policy version: `mujoco/` and `gazebo/` hold the evaluation results per seed, `report.md` compares the simulators. The code is shared (quadrucat/, ros2/, scripts/); a version is a config in configs/.

| version | what | seeds | falls MJX + pushes | register error MJX [cm] | falls Gazebo | terrain crossings MJX | terrain crossings Gazebo |
|---|---|---|---|---|---|---|---|
| [base](base/report.md) | Go1 velocity tracking (configs/base.yaml) | 3 | 0 ± 0% | 20.8 ± 1.3 | 0% | – | – |
| [v1](v1/report.md) | cat walk v1 (configs/cat_walk.yaml) | 1 | 36% | 19.6 | – | – | – |
| [v2](v2/report.md) | cat walk v2 (configs/cat_walk_v2.yaml) | 4 | 0 ± 0% | 0.8 ± 0.1 | – | – | – |
| [v3](v3/report.md) | cat walk v3, the cat walk baseline until 2026-12-09 (configs/cat_walk_v3.yaml) | 3 | 0 ± 0% | 0.9 ± 0.1 | 0 ± 0% | 45% | 42% |
| [terrain](terrain/report.md) | cat walk on rough ground, stairs, drops and beams (configs/cat_terrain.yaml) | 1 | 0% | 0.9 | – | 62% | 60% |
| [terrain_blind](terrain_blind/report.md) | terrain ablation: no height scan (experiments/terrain_blind.yaml) | 1 | 0% | 0.9 | – | 61% | 60% |
| [v1_500m](v1_500m/report.md) | cat walk v1 trained 500M steps (configs/cat_walk.yaml, ppo.num_timesteps=5e8) | 3 | 22 ± 11% | 18.6 ± 0.6 | – | – | – |
| [v3_local](v3_local/report.md) | cat walk v3 re-trained on the laptop GPU, control for the v3 ablations (configs/cat_walk_v3.yaml) | 3 | 0 ± 0% | 0.9 ± 0.2 | – | – | – |
| [v3_no_register](v3_no_register/report.md) | v3 ablation: direct_register = 0 | 3 | 0 ± 0% | 18.4 ± 1.6 | – | – | – |
| [v3_no_register_kaggle](v3_no_register_kaggle/report.md) | v3 ablation direct_register = 0, Kaggle T4, seed 0 (reproducibility check of laptop s0; configs/experiments/cat_walk_v3_no_register.yaml) | 1 | 0% | 18.5 | – | – | – |
| [v3_latency](v3_latency/report.md) | the previous cat walk baseline (2026-12-09 to 2026-12-11): v3 + random action latency of 0-40 ms in training (experiments/cat_walk_v3_latency.yaml) | 3 | 0 ± 0% | 1.1 ± 0.1 | 0 ± 0% | – | – |
| [v3_latency_hist3](v3_latency_hist3/report.md) | cat walk baseline since 2026-12-11: v3_latency + the policy sees its last 3 actions (experiments/cat_walk_v3_latency_hist3.yaml) | 3 | 0 ± 0% | 0.9 ± 0.0 | 0 ± 0% | – | – |
| [v3_no_three_foot](v3_no_three_foot/report.md) | v3 ablation: three_foot_support = 0 | 4 | 0 ± 0% | 4.5 ± 6.5 | – | – | – |
| [v3_no_track_width](v3_no_track_width/report.md) | v3 ablation: foot_track_width = 0 | 3 | 0 ± 0% | 0.9 ± 0.1 | – | – | – |
| [v3_no_clearance](v3_no_clearance/report.md) | v3 ablation: feet_clearance = 0 | 4 | 0 ± 0% | 16.1 ± 6.8 | – | – | – |
| [v3_no_energy](v3_no_energy/report.md) | v3 ablation: energy = 0 | 3 | 0 ± 0% | 0.8 ± 0.0 | – | – | – |
| [base_no_dr](base_no_dr/report.md) | base without domain randomization (experiments/no_domain_rand.yaml) | 3 | 2 ± 1% | 21.3 ± 1.1 | – | – | – |
| [base_no_noise](base_no_noise/report.md) | base without observation noise (experiments/no_obs_noise.yaml) | 3 | 2 ± 2% | 20.0 ± 1.5 | – | – | – |
| [base_pushes](base_pushes/report.md) | base trained with pushes (experiments/push_training.yaml) | 3 | 0 ± 0% | 20.6 ± 2.0 | – | – | – |
| [base_sac](base_sac/report.md) | base trained with SAC instead of PPO (experiments/sac.yaml) | 3 | 1 ± 1% | – | – | – | – |
| [base_no_action_rate](base_no_action_rate/report.md) | base ablation: action_rate = 0 | 3 | 0 ± 1% | – | – | – | – |
| [base_no_energy](base_no_energy/report.md) | base ablation: energy = 0 | 3 | 1 ± 0% | – | – | – | – |
| [base_no_feet_air_time](base_no_feet_air_time/report.md) | base ablation: feet_air_time = 0 | 3 | 0 ± 0% | – | – | – | – |
| [base_no_feet_clearance](base_no_feet_clearance/report.md) | base ablation: feet_clearance = 0 | 3 | 0 ± 1% | – | – | – | – |
| [base_no_feet_slip](base_no_feet_slip/report.md) | base ablation: feet_slip = 0 | 3 | 0 ± 0% | – | – | – | – |
| [base_no_orientation](base_no_orientation/report.md) | base ablation: orientation = 0 | 3 | 0 ± 1% | – | – | – | – |
| [base_no_pose](base_no_pose/report.md) | base ablation: pose = 0 | 3 | 1 ± 1% | – | – | – | – |
| [base_no_termination](base_no_termination/report.md) | base ablation: termination = 0 | 3 | 0 ± 0% | – | – | – | – |
| [base_no_clearance_energy](base_no_clearance_energy/report.md) | base ablation: feet_clearance = energy = 0 | 3 | 0 ± 0% | – | – | – | – |
| [hist3_local](hist3_local/report.md) | v3_latency_hist3 (0-40 ms delay in training, sees its last 3 actions) re-trained on the laptop: control for the final-night variants (experiments/cat_walk_v3_latency_hist3.yaml) | 3 | 0 ± 0% | 0.9 ± 0.1 | 0 ± 0% | 50 ± 3% | 54 ± 6% |
| [hist3_lat80](hist3_lat80/report.md) | v3_latency_hist3 trained with 0-80 ms of action delay instead of 0-40 ms (experiments/cat_walk_hist3_lat80.yaml) | 3 | 0 ± 0% | 1.3 ± 0.1 | 0 ± 0% | – | – |
| [hist5](hist5/report.md) | v3_latency_hist3 with the last 5 actions in the observation instead of 3 (experiments/cat_walk_hist5.yaml) | 3 | 0 ± 0% | 0.9 ± 0.2 | 0 ± 0% | – | – |
| [hist5_lat80](hist5_lat80/report.md) | v3_latency_hist3 with 0-80 ms of delay and the last 5 actions (experiments/cat_walk_hist5_lat80.yaml) | 3 | 0 ± 0% | 1.2 ± 0.1 | 0 ± 0% | – | – |
| [hist1_local](hist1_local/report.md) | v3_latency_hist3 with only the last action in the observation (= v3_latency), laptop (experiments/cat_walk_hist1.yaml) | 2 | 0 ± 0% | 1.2 ± 0.1 | 0% | – | – |
| [hist1_lat80](hist1_lat80/report.md) | v3_latency_hist3 with 0-80 ms of delay and only the last action (experiments/cat_walk_hist1_lat80.yaml) | 1 | 3% | 1.5 | – | – | – |
