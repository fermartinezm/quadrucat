# Cat walk with action delay: material for the presentation

Figures and CSVs are regenerated with `python scripts/plot_latency.py`. Details: EXPERIMENTS.md §5,
`versions/v3_latency/report.md`. LaTeX section for the report: `report_snippets/v3_latency.tex`.

## Slide text

- **Problem.** v3 walks like a cat in MuJoCo (94% of the hind steps land on the front print, 0% falls), but in
  Gazebo it falls when the motor torques arrive late over ROS. The training environment had no delay.
- **Change (only one).** In training, every environment draws a delay of 0, 20 or 40 ms between the policy and
  the motors. Same reward, network and training steps as v3.
- **MuJoCo.** With 40 ms of delay v3 falls in 93% of the episodes and v3_latency in 0%. It also holds at 60 ms,
  which it never saw in training (100% vs 0%).
- **Gazebo, real ROS lag.** Runs with a fall: v3 6 of 9, v3_latency 0 of 9. With random pushes: 7 of 9 vs 1 of 9.
- **Cost.** Without lag v3 is more precise in Gazebo: 98% vs 82% of the hind steps on the front print. Velocity
  tracking in MuJoCo is slightly worse (+0.004 m/s; +0.014 m/s with pushes).
- **Decision.** v3_latency replaced v3 as the cat walk baseline. Next step: recover the precision without losing the
  robustness (done in `versions/v3_latency_hist3`, the baseline since 2026-12-11).

## Key table (mean of 3 seeds)

| | v3 | v3_latency |
|---|---|---|
| MuJoCo, no delay: falls / register hits | 0% / 94% | 0% / 94% |
| MuJoCo, 20 ms: falls / register hits | 3% / 73% | 0% / 94% |
| MuJoCo, 40 ms: falls / register hits | 93% / 26% | 0% / 94% |
| MuJoCo, 60 ms: falls / register hits | 100% / 3% | 0% / 86% |
| Gazebo, PD over ROS: runs with a fall / register hits | 6 of 9 / 8% | 0 of 9 / 91% |
| Gazebo, PD over ROS + pushes: runs with a fall / register hits | 7 of 9 / 8% | 1 of 9 / 86% |
| Gazebo, PD inside Gazebo (no lag): falls / register hits | 0% / 98% | 0% / 82% |

## Files

| file | what it shows | data |
|---|---|---|
| `1_mujoco_falls_vs_delay.png` | falls with 0, 20, 40 and 60 ms of delay | `data/mujoco_delay.csv` |
| `2_mujoco_register_vs_delay.png` | register hits with the same delays | `data/mujoco_delay.csv` |
| `3_gazebo_ros_lag.png` | Gazebo with the PD over ROS, with and without pushes | `data/gazebo_pd_over_ros.csv` |
| `4_without_lag.png` | the cost: both policies where there is no lag | `data/no_lag.csv` |
| `5_learning_curves.png` | return and episode length during training | `data/learning_curves.csv` |
| `v3_vs_v3_latency_40ms.mp4` | both policies (seed 0) in MuJoCo C with 40 ms of delay and sensor noise, 0.5 m/s, 10 s. One example: v3 falls at 2.7 s and its image stays frozen | – |

## If someone asks

- *Is 58% falls the same as 6 of 9 runs?* No. A run has four commands of 20 s and the robot is not reset, so the
  commands after a fall also count as falls: 58% of the commands, 6 of the 9 runs.
- *Is the v3 comparison fair?* In Gazebo with the PD over ROS, v3 was run again on the same day, alternating with
  v3_latency, because the lag depends on the load of the computer. The Gazebo numbers of v3 without lag are from
  2026-11-27.
- *Why is the return of v3_latency lower in figure 5?* It is evaluated in its own training environment, with the
  delay on, so the task is harder. It does not mean a worse gait: see figure 4.
- *How sure are we?* 3 seeds per policy and 9 Gazebo runs per condition. The difference in falls is large; the
  seeds of v3 vary a lot (0%, 75% and 100% of the commands without pushes).
