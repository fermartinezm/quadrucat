"""Markdown tables of versions/final_night_2026-12/README.md, from versions/<variant>/{mujoco,gazebo}/s<seed>/.

  python scripts/final_night_tables.py > tables.md    # after `compare_sims.py collect` of the runs
"""
import json, pathlib, statistics as st
ROOT = pathlib.Path(__file__).resolve().parents[1] / "versions"
V = [("hist1_local", 1, 40), ("hist3_local", 3, 40), ("hist5", 5, 40),
     ("hist1_lat80", 1, 80), ("hist3_lat80", 3, 80), ("hist5_lat80", 5, 80)]

def vals(v, sim, stem, key, scale=1.0):
    out = []
    for sd in sorted((ROOT / v / sim).glob("s*")):
        p = sd / f"{stem}.json"
        if p.exists():
            m = json.loads(p.read_text())["mean"]
            if key in m and m[key] == m[key]:
                out.append(m[key] * scale)
    return out

def f(xs, pct=False, d=1):
    if not xs: return "–"
    if pct:
        return f"{st.mean(xs):.0%}" + (f" ± {st.stdev(xs):.0%}" if len(xs) > 1 else "")
    return f"{st.mean(xs):.{d}f}" + (f" ± {st.stdev(xs):.{d}f}" if len(xs) > 1 else "")

def name(v, h, d):
    return f"`{v}` | {h} | 0-{d} ms | {len(list((ROOT / v / 'mujoco').glob('s*')))}"

print("### Clean test (MuJoCo MJX, no delay, no pushes)\n")
print("| version | actions seen | delay in training | seeds | register error [cm] | register hits | 3 feet down | duty factor | lin. vel. error [m/s] | pushes: falls |")
print("|---|---|---|---|---|---|---|---|---|---|")
for v, h, d in V:
    print(f"| {name(v, h, d)} | {f(vals(v,'mujoco','eval_cat_default','register_err_median',100))} | "
          f"{f(vals(v,'mujoco','eval_cat_default','register_hit_rate'),1)} | {f(vals(v,'mujoco','eval_cat_default','three_foot_frac'),1)} | "
          f"{f(vals(v,'mujoco','eval_cat_default','duty_factor'),d=2)} | {f(vals(v,'mujoco','eval_cat_default','lin_vel_rmse'),d=3)} | "
          f"{f(vals(v,'mujoco','eval_pushes','fall_rate'),1)} |")

for key, title in (("fall_rate", "falls"), ("register_hit_rate", "register hits")):
    print(f"\n### Delay sweep, {title} (MuJoCo MJX, every action reaches the motors k x 20 ms late)\n")
    print("| version | seeds | 0 ms | 20 ms | 40 ms | 60 ms | 80 ms | 100 ms |")
    print("|---|---|---|---|---|---|---|---|")
    for v, h, d in V:
        stems = ["eval_cat_default"] + [f"eval_cat_lat{k}" for k in range(1, 6)]
        print(f"| `{v}` | {len(list((ROOT / v / 'mujoco').glob('s*')))} | " + " | ".join(f(vals(v, 'mujoco', s, key), 1) for s in stems) + " |")

print("\n### Motor stiffness mismatch (MuJoCo MJX, no delay; trained with Kp 35)\n")
print("| version | seeds | Kp 28: falls | Kp 28: register hits | Kp 28: lin. error | Kp 35: register hits | Kp 35: lin. error | Kp 42: falls | Kp 42: register hits | Kp 42: lin. error |")
print("|---|---|---|---|---|---|---|---|---|---|")
for v, h, d in V:
    c = lambda s, k, **kw: f(vals(v, 'mujoco', s, k), **kw)
    print(f"| `{v}` | {len(list((ROOT / v / 'mujoco').glob('s*')))} | {c('eval_cat_kp28','fall_rate',pct=1)} | {c('eval_cat_kp28','register_hit_rate',pct=1)} | "
          f"{c('eval_cat_kp28','lin_vel_rmse',d=3)} | {c('eval_cat_default','register_hit_rate',pct=1)} | {c('eval_cat_default','lin_vel_rmse',d=3)} | "
          f"{c('eval_cat_kp42','fall_rate',pct=1)} | {c('eval_cat_kp42','register_hit_rate',pct=1)} | {c('eval_cat_kp42','lin_vel_rmse',d=3)} |")

G = [("Gazebo PD", "gazebo_pd"), ("PD over ROS", "gazebo"), ("PD over ROS, 1/4 speed", "gazebo_slow"),
     ("Gazebo PD, pushes", "gazebo_pd_pushes"), ("PD over ROS, pushes", "gazebo_pushes"),
     ("PD over ROS, 1/4 speed, pushes", "gazebo_pushes_slow")]
for key, title, kw in (("register_hit_rate", "register hits", dict(pct=1)), ("register_err_median", "register error [cm]", dict(d=1)),
                       ("lin_vel_rmse", "lin. vel. error [m/s]", dict(d=3)), ("fall_rate", "falls", dict(pct=1))):
    print(f"\n### Gazebo, {title}\n")
    print("| version | seeds | " + " | ".join(g for g, _ in G) + " |")
    print("|---" * (len(G) + 2) + "|")
    for v, h, d in V:
        n = len(list((ROOT / v / 'gazebo').glob('s*')))
        if not n: continue
        sc = 100 if key == "register_err_median" else 1
        print(f"| `{v}` | {n} | " + " | ".join(f(vals(v, 'gazebo', s, key, sc), **kw) for _, s in G) + " |")
