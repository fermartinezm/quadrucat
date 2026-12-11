# Cat walk with action history (v3_latency_hist3): material for the presentation

Figures and CSVs: `python scripts/plot_latency.py --experiment v3_latency_hist3`. Details: EXPERIMENTS.md §5,
`versions/v3_latency_hist3/report.md`. LaTeX section for the report: `report_snippets/v3_latency_hist3.tex`.

## Slide text

- **Problem.** v3_latency does not fall with delay, but in Gazebo without lag it lands only about 8 of 10 hind
  steps on the front print (v3: 98%). It cannot observe how late the motors are.
- **Change (only one).** The policy sees its last 3 actions instead of one. Same reward, delay and training steps.
- **Gazebo without lag.** Register hits 81% -> 93%. With the PD over ROS 91% -> 97%, with pushes 86% -> 91%.
- **Robustness kept.** No falls in 42 Gazebo runs, and none in MuJoCo with 0 to 60 ms of delay.
- **Cost.** Velocity tracking in Gazebo is a little worse: 0.092 vs 0.082 m/s without lag. In MuJoCo the two
  versions are practically equal, so the gain only shows after the transfer.
- **Limits.** 3 seeds per version and the ranges overlap: 83-98% vs 73-89% of hits in Gazebo without lag.
- **Decision.** v3_latency_hist3 is the new cat walk baseline: more precise in every Gazebo condition, equally
  robust, for a small velocity cost.

## Key table (mean of 3 seeds; Gazebo: both versions on the same day)

| | v3_latency | v3_latency_hist3 |
|---|---|---|
| MuJoCo, no delay: register hits / lin. vel. error | 94% / 0.106 | 94% / 0.101 |
| MuJoCo, 40 ms: falls / register hits | 0% / 94% | 0% / 93% |
| MuJoCo, 60 ms (not trained): falls / register hits | 0% / 86% | 0% / 88% |
| Gazebo, no lag: register hits / lin. vel. error | 81% / 0.082 | 93% / 0.092 |
| Gazebo, 1/4 speed: register hits / lin. vel. error | 81% / 0.092 | 95% / 0.100 |
| Gazebo, PD over ROS: register hits / lin. vel. error | 91% / 0.103 | 97% / 0.109 |
| Gazebo, PD over ROS + pushes: register hits / lin. vel. error | 86% / 0.163 | 91% / 0.170 |
| Gazebo, all conditions: runs with a fall | 0 of 42 | 0 of 42 |

## Files

`1_mujoco_falls_vs_delay.png`, `2_mujoco_register_vs_delay.png` (`data/mujoco_delay.csv`),
`3_gazebo_ros_lag.png` (`data/gazebo_pd_over_ros.csv`), `4_without_lag.png` (`data/no_lag.csv`, the main figure),
`5_learning_curves.png` (`data/learning_curves.csv`).
