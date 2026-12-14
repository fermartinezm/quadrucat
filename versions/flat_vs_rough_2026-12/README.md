# Flat vs rough ground, in MuJoCo and in Gazebo (14 Dec 2026)

**Question:** does the cat walk still work on uneven ground, and does the answer change between the simulator it was
trained in (MuJoCo MJX) and the one it was transferred to (Gazebo, through ROS 2)?

**Policies:**

- **Baseline `v3_latency_hist3`:** trained on flat ground, with 0-40 ms of action delay, seeing its last 3 actions.
  It has no height scan, so it walks blind. These are the 3 seeds re-trained on the laptop (`hist3_local`, the
  control of the final-night experiment).
- **Terrain-trained `cat_terrain`:** Fernanda's terrain policy (1 seed, Kaggle, 2026-11-28; `versions/terrain`),
  trained on all terrain types with a curriculum and a height scan. Its results are already in the repo and shown
  here for context. It has no Gazebo flat-ground result.

**Test:** the same crossing test in both simulators (`scripts/evaluate_terrain.py` in MuJoCo,
`ros2/terrain_eval.sh` in Gazebo).
- The robot starts at the edge of a 4 m tile, is commanded 0.4 m/s forward, and must reach the far side without
  falling.
- Tiles: 5 terrain types × levels 0, 3, 6, 9.
- Episodes per tile: 16 in MuJoCo; 4 per seed in Gazebo, with the PD running inside Gazebo.
- MuJoCo was also run with the training's random pushes (kicks up to 3 m/s every 1-3 s), the dotted lines.
- **Flat vs rough:** a *rough* tile at level 0 is flat ground. Levels 3, 6 and 9 add random bumps of ±3, ±7 and
  ±10 cm.

The usual flat-ground walking test (cat-walk commands, register metrics) is in the last table.

![flat vs rough](presentation/flat_vs_rough.png)

![all terrain types](presentation/all_terrains.png)

[plot] versions/flat_vs_rough_2026-12/presentation/flat_vs_rough.png
[plot] versions/flat_vs_rough_2026-12/presentation/all_terrains.png
### Rough ground: tiles crossed (forward-speed error [m/s])

| policy | simulator | seeds | flat (level 0) | ±3 cm (level 3) | ±7 cm (level 6) | ±10 cm (level 9) |
|---|---|---|---|---|---|---|
| baseline v3_latency_hist3 (trained on flat ground, blind) | MuJoCo MJX | 3 | 100% ± 0% (0.092 ± 0.004) | 100% ± 0% (0.096 ± 0.004) | 100% ± 0% (0.109 ± 0.002) | 96% ± 4% (0.129 ± 0.003) |
| baseline v3_latency_hist3 (trained on flat ground, blind) | MuJoCo MJX, random pushes | 3 | 100% ± 0% (0.148 ± 0.003) | 100% ± 0% (0.168 ± 0.007) | 100% ± 0% (0.160 ± 0.004) | 94% ± 6% (0.170 ± 0.010) |
| baseline v3_latency_hist3 (trained on flat ground, blind) | Gazebo | 3 | 100% ± 0% (0.080 ± 0.016) | 100% ± 0% (0.081 ± 0.016) | 100% ± 0% (0.083 ± 0.014) | 92% ± 14% (0.091 ± 0.008) |
| terrain-trained cat_terrain (height scan) | MuJoCo MJX | 1 | 100% (0.088) | 100% (0.089) | 100% (0.097) | 100% (0.094) |
| terrain-trained cat_terrain (height scan) | Gazebo | 1 | 100% (0.065) | 100% (0.067) | 100% (0.077) | 100% (0.077) |

### All terrain types: tiles crossed, mean over levels 0/3/6/9

| policy | simulator | seeds | Rough ground (bumps) | Stairs up | Stairs down | Drops and blocks | Narrow beam | all tiles |
|---|---|---|---|---|---|---|---|---|
| baseline v3_latency_hist3 (trained on flat ground, blind) | MuJoCo MJX | 3 | 99% ± 1% | 27% ± 2% | 28% ± 6% | 42% ± 8% | 53% ± 2% | 50% ± 3% |
| baseline v3_latency_hist3 (trained on flat ground, blind) | MuJoCo MJX, random pushes | 3 | 98% ± 2% | 26% ± 2% | 26% ± 2% | 45% ± 4% | 33% ± 7% | 46% ± 2% |
| baseline v3_latency_hist3 (trained on flat ground, blind) | Gazebo | 3 | 98% ± 4% | 25% ± 0% | 35% ± 10% | 46% ± 4% | 67% ± 14% | 54% ± 6% |
| terrain-trained cat_terrain (height scan) | MuJoCo MJX | 1 | 100% | 50% | 55% | 58% | 50% | 62% |
| terrain-trained cat_terrain (height scan) | Gazebo | 1 | 100% | 50% | 50% | 50% | 50% | 60% |

### Flat ground, the usual walking test (cat-walk commands, no pushes)

| policy | simulator | seeds | falls | forward-speed error [m/s] | register hits | register error [cm] |
|---|---|---|---|---|---|---|
| baseline v3_latency_hist3 (trained on flat ground, blind) | MuJoCo MJX | 3 | 0% ± 0% | 0.095 ± 0.010 | 93% ± 2% | 0.9 ± 0.1 |
| baseline v3_latency_hist3 (trained on flat ground, blind) | Gazebo (PD in Gazebo) | 3 | 0% ± 0% | 0.091 ± 0.019 | 94% ± 5% | 2.6 ± 0.4 |
| terrain-trained cat_terrain (height scan) | MuJoCo MJX | 1 | 0% | 0.085 | 100% | 0.9 |

## What it shows

1. **Flat vs rough ground: the cat walk keeps walking in both simulators.**
   - **Crossings:** the baseline was never trained on uneven ground, yet it crosses every rough tile from flat up to
     ±7 cm bumps in MuJoCo and in Gazebo, with 0 falls. At ±10 cm it still crosses 96% in MuJoCo and 92% in Gazebo
     (one fall in 12 Gazebo crossings). The terrain-trained policy crosses 100% everywhere.
   - **With random pushes** (MuJoCo) the baseline still crosses 100% up to ±7 cm and 94% at ±10 cm.
   - **The cost is speed tracking, not falls.** From flat to ±10 cm, the baseline's speed error rises by 40% in
     MuJoCo (0.092 → 0.129 m/s) and by 14% in Gazebo (0.080 → 0.091 m/s). Pushes add more than the bumps do
     (0.148 m/s already on flat ground).
   - **The height scan keeps tracking flat on bumps:** the terrain policy's MuJoCo error is 0.088 → 0.094 m/s.
2. **MuJoCo and Gazebo agree.**
   - **Whole map:** the baseline crosses 50 ± 3% of all tiles in MuJoCo and 54 ± 6% in Gazebo. The terrain policy
     crosses 62% and 60%.
   - **Per terrain type,** the hardest level crossed at least 80% of the time is the same in both simulators in
     9 of 10 policy/terrain pairs.
   - **The exception:** baseline on blocks. Level 3 is 67% in MuJoCo and 83% in Gazebo, on either side of the
     80% line.
   - So the terrain result transfers sim-to-sim, like the flat cat walk.
3. **Bumps are easy; stairs and drops are where terrain training pays off.**
   - **Baseline on stairs:** fails from the 6.7 cm steps of level 3 (0-42% crossed, mostly by falling).
   - **Baseline on blocks:** already loses some crossings at level 3 (67% MuJoCo, 83% Gazebo) and fails from
     level 6.
   - **Terrain-trained policy:** crosses stairs and blocks at level 3 at 100%, in both simulators. Nothing crosses
     level 9.
4. **The beam is the exception.** On the level-6 beam (~0.3 m wide), the blind baseline gets across 25% of the time
   in MuJoCo and 67% in Gazebo. The terrain policy with the height scan stops in front of it (0%, as already noted
   in `TERRAIN.md`). The beam is also where pushes hurt most: with kicks the baseline crosses 33% of the beam tiles
   instead of 53%, while the other terrain types barely change.
5. **Flat ground, the usual walking test:** the baseline has 0 falls and 93-94% register hits in both simulators.
   Register error is 0.9 cm in MuJoCo and 2.6 cm in Gazebo.

## Two things fixed or found on the way

1. **`Go1Terrain` now accepts policies with an action history** (`quadrucat/terrain_env.py`).
   - **Why:** the terrain env refused `action_history_len > 1`, so the current baseline could not be tested on the
     terrain map.
   - **Change:** the history and delay code is inherited from the cat walk env, so the change only removes that
     guard and clears the history and delay buffers when a training episode auto-resets.
   - **Training is unchanged:** existing terrain configs use 1 action.
   - **Tests:** `tests/test_terrain_env.py`, `tests/test_terrain.py` and `tests/test_observation_matches_env.py`
     pass (14 tests).
2. **Use `--set env.overrides.impl=jax` for the MuJoCo terrain test of flat-trained policies.**
   - **Symptom with the default MuJoCo Warp backend:** the robot tips over on the level-0 tiles of the two outer
     map rows (rough and beam). That ground is perfectly flat, and the same ground in the middle rows is fine. Every
     policy tried did this, including the old v3 with no delay or history. The log fills with
     `opt.ccd_iterations ... needs to be increased`.
   - **Tried without success:** a larger contact buffer (`naccdmax=65536`), and switching the delay off.
   - **Fix:** `impl=jax` (plain MJX) gives 100% on those tiles. It is also how the v3 baseline in `versions/v3` was
     evaluated, so the numbers stay comparable.
   - **Size of the effect:** before the fix, the baseline showed 0-69% success on flat level-0 rough tiles, a pure
     simulator artefact.
   - **Open question:** the terrain policy itself was evaluated with Warp on Kaggle and did not show this, perhaps
     because its config sets bigger contact buffers. Not investigated further.

## Limits

- **Terrain-trained policy:** 1 seed, evaluated on Kaggle on 2026-11-28; the baseline has 3 seeds evaluated on
  this laptop.
- **Gazebo repetitions:** 4 per tile and seed (12 crossings per tile over the 3 seeds).
- **Speed error:** it is measured while walking, from the trunk velocity. Gazebo and MuJoCo compute it from
  different signals (odometry vs the simulator state), so compare trends within a simulator, not absolute values
  across them.
- **Collision model:** the baseline is blind, and MuJoCo's Go1 collides only with its feet. Gazebo has full-body
  collisions, so it is the stricter check on stairs (see `TERRAIN.md`, "Known limits").
- **Pushes only in MuJoCo:** the Gazebo crossing test runs without pushes (`terrain_eval.sh` has no push option).

## How to reproduce

From the repo root, for a trained run `R=runs/<run>`:

```bash
# MuJoCo MJX, all tiles, 16 episodes each (~1 min per run on an RTX 4060):
python scripts/evaluate_terrain.py $R --tag flat_policy --set env.overrides.impl=jax
# The same with the training's random pushes:
python scripts/evaluate_terrain.py $R --tag flat_policy_pushes --set env.overrides.impl=jax env.overrides.pert_config.enable=true
# Gazebo, all tiles, 4 repetitions (~32 min per run, CPU). Use your own ROS setup, then:
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
bash ros2/terrain_eval.sh $R "0 3 6 9" 4
# Collect, then figures and tables:
python scripts/compare_sims.py collect $R
python scripts/plot_flat_vs_rough.py --tables
```

`queue/` holds the two wrapper scripts used on 2026-12-14, which ran the three seeds one after another:
- `terrain_mj.sh`: MuJoCo, GPU.
- `terrain_mj_pushes.sh`: MuJoCo with pushes, GPU.
- `gz_terrain.sh`: Gazebo, CPU, with the ROS environment of this laptop (`REPS=4` adds repetitions to finished runs).

Copy them to `runs/_queue/` to use them.
