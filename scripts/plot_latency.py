"""Figures and data for presenting an action delay experiment: the baseline against the new version.

  python scripts/plot_latency.py                    # v3 vs v3_latency, from the JSONs in versions/
  python scripts/plot_latency.py --experiment v3_latency_hist3   # v3_latency vs v3_latency_hist3
  python scripts/plot_latency.py --runs runs/go1_catwalk_v3_s* runs/go1_catwalk_v3_latency_s*
                                                    # also refresh learning_curves.csv from metrics.jsonl

Writes versions/<experiment>/presentation/: one PNG per figure and data/*.csv with the numbers behind it
(one row per seed). The learning curves are read back from data/learning_curves.csv, because runs/ is
not in git.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
# new version -> labels of (baseline, new version), same-day Gazebo reruns of the baseline, notes of the figures
EXPERIMENTS = {
    "v3_latency": dict(
        names={"v3": "v3 (trained without delay)", "v3_latency": "v3_latency (trained with 0-40 ms)"},
        rerun=("gazebo", "gazebo_pushes"), date="2026-12-10",
        lag_note="v3 in Gazebo was measured on 2026-11-27, v3_latency on 2026-12-10."),
    "v3_latency_hist3": dict(
        names={"v3_latency": "v3_latency (sees 1 action)", "v3_latency_hist3": "v3_latency_hist3 (sees 3 actions)"},
        rerun=("gazebo", "gazebo_pushes", "gazebo_pd", "gazebo_slow"), date="2026-12-11",
        lag_note="Gazebo: both policies on 2026-12-11, one after the other."),
}
COLORS = {"v3": "#257de0", "v3_latency": "#f47230", "v3_latency_hist3": "#00b894"}   # colour-blind safe
MARKERS = {"v3": "o", "v3_latency": "s", "v3_latency_hist3": "D"}
NAMES, OUT = {}, ROOT   # set in main()
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
METRICS = ["fall_rate", "register_hit_rate", "register_err_median", "lin_vel_rmse", "three_foot_frac", "duty_factor"]
DELAYS = {0: "eval_cat_default", 20: "eval_cat_lat1", 40: "eval_cat_lat2", 60: "eval_cat_lat3"}

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.facecolor": "white"})


def load(version: str, sim: str, seed: int, stem: str) -> dict:
    path = ROOT / "versions" / version / sim / f"s{seed}" / f"{stem}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(name: str, rows: list[dict]) -> None:
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with open(OUT / "data" / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def row(version: str, seed: int, condition: str, mean: dict) -> dict:
    return {"version": version, "seed": seed, "condition": condition,
            **{k: round(mean[k], 4) if k in mean else "" for k in METRICS}}


def pick(rows, version, condition, key):
    return [r[key] for r in rows if (r["version"], r["condition"]) == (version, condition) and r[key] != ""]


def save(fig, name: str, note: str) -> None:
    fig.text(0.01, 0.005, note, fontsize=10.5, color=MUTED, ha="left", va="bottom")
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print(f"[plot] {OUT.relative_to(ROOT) / name}")


def legend(fig, ax) -> None:
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", ncol=2, bbox_to_anchor=(0.005, 0.995), handletextpad=0.5)


def delay_lines(rows, key, title, name) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for v in NAMES:
        means = [st.mean(pick(rows, v, f"{d} ms", key)) for d in DELAYS]
        ax.plot(list(DELAYS), means, color=COLORS[v], marker=MARKERS[v], ms=9, lw=2.2, label=NAMES[v],
                markeredgecolor="white", clip_on=False, zorder=3)
        for d in DELAYS:
            vals = pick(rows, v, f"{d} ms", key)
            ax.scatter([d + (-0.9 if v == next(iter(NAMES)) else 0.9)] * len(vals), vals, s=16, color=COLORS[v], alpha=0.5,
                       clip_on=False, zorder=2)
        for d, m in zip(DELAYS, means):
            other = st.mean(pick(rows, next(o for o in NAMES if o != v), f"{d} ms", key))
            if d == 0 or (v != next(iter(NAMES)) and abs(m - other) < 0.05):
                continue          # no difference to show: the two lines lie on each other
            beside = v == next(iter(NAMES)) and abs(m - other) < 0.05
            right = m < other and d < 60
            same = f"{m:.0%}" == f"{other:.0%}" or not beside
            ax.annotate(f"{m:.0%}" if same else f"{100 * m:.0f} / {other:.0%}", (d, m), xytext=(-24 if beside else 28 if right else 0, 14 if not right else 4),
                        textcoords="offset points", ha="center", fontsize=13)
    ax.set(xticks=list(DELAYS), xlabel="delay between the policy and the motors [ms]", ylim=(0, 1.08), yticks=[0, .2, .4, .6, .8, 1], title=title)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.axvspan(50, 62, color="#f4f4f4", zorder=0)
    ax.text(56, 0.5, "not seen\nin training", ha="center", color=MUTED, fontsize=11)
    ax.set_xlim(-3, 62)
    legend(fig, ax)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    save(fig, name, "MuJoCo MJX, no pushes. Line: mean of 3 seeds; small dots: each seed.")


def grouped_bars(ax, rows, conditions, key, title, fmt, percent) -> None:
    w = 0.36
    for j, v in enumerate(NAMES):
        for i, (cond, _) in enumerate(conditions):
            vals = pick(rows, v, cond, key)
            x, m = i + (j - 0.5) * (w + 0.03), st.mean(vals)
            ax.bar(x, m, w, color=COLORS[v], label=NAMES[v] if i == 0 else None)
            ax.scatter([x + 0.15] * len(vals), vals, s=20, color="white", edgecolor=INK, lw=0.9, zorder=3, clip_on=False)
            ax.annotate(fmt.format(m), (x - 0.05, m), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=11.5)
    ax.set_xticks(range(len(conditions)), [lab for _, lab in conditions], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_title(title)
    if percent:
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, .2, .4, .6, .8, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))


def learning_curves(runs: list[str]) -> None:
    path = OUT / "data" / "learning_curves.csv"
    keys = {"episode_reward": "eval/episode_reward", "episode_length": "eval/avg_episode_length"}
    if runs:
        rows = []
        for r in map(pathlib.Path, runs):
            version = r.name.split("_s")[0].removeprefix("go1_catwalk_")
            seed = int(r.name.split("_s")[-1].split("_")[0])
            for line in (r / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
                m = json.loads(line)
                if "eval/episode_reward" in m:
                    rows.append({"version": version, "seed": seed, "step": m["step"],
                                 **{k: round(m[src], 4) for k, src in keys.items()}})
        write_csv(path.name, rows)
    if not path.exists():
        print("[plot] no learning_curves.csv: pass --runs once")
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, key, title in zip(axes, keys, ("Return per episode", "Episode length [control steps]")):
        for v in NAMES:
            by_step = {}
            for r in rows:
                if r["version"] == v:
                    by_step.setdefault(int(r["step"]) / 1e6, []).append(float(r[key]))
            x = sorted(by_step)
            ax.plot(x, [st.mean(by_step[s]) for s in x], color=COLORS[v], marker=MARKERS[v], ms=6, lw=2.2, label=NAMES[v])
            ax.fill_between(x, [min(by_step[s]) for s in x], [max(by_step[s]) for s in x], color=COLORS[v], alpha=0.15, lw=0)
        ax.set(title=title, xlabel="environment steps [millions]")
        ax.set_ylim(bottom=0)
    legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0.065, 1, 0.93))
    save(fig, "5_learning_curves.png", "Line: mean of 3 seeds; band: min to max. Same reward for both.\n"
         "Each policy is evaluated in its own training env: with the delay on if it was trained with it.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="run folders with metrics.jsonl")
    ap.add_argument("--experiment", choices=list(EXPERIMENTS), default="v3_latency")
    args = ap.parse_args()
    global NAMES, OUT
    exp = EXPERIMENTS[args.experiment]
    NAMES, OUT = exp["names"], ROOT / "versions" / args.experiment / "presentation"
    baseline = next(iter(NAMES))

    def gz(version, stem):   # the baseline file measured on the same day, when there is one
        return stem + "_rerun" if version == baseline and stem in exp["rerun"] else stem

    OUT.mkdir(parents=True, exist_ok=True)

    delay = [row(v, s, f"{d} ms", load(v, "mujoco", s, stem)["mean"]) for v in NAMES for s in SEEDS
             for d, stem in DELAYS.items()]
    write_csv("mujoco_delay.csv", delay)
    delay_lines(delay, "fall_rate", "Episodes that end in a fall", "1_mujoco_falls_vs_delay.png")
    delay_lines(delay, "register_hit_rate", "Hind steps that land on the front print (< 5 cm)",
                "2_mujoco_register_vs_delay.png")

    # Gazebo, PD over ROS: baseline = the rerun of the same day (the ROS lag depends on the load of the PC)
    ros = []
    for v in NAMES:
        for s in SEEDS:
            for cond, stem in (("no pushes", "gazebo"), ("pushes", "gazebo_pushes")):
                d = load(v, "gazebo", s, gz(v, stem))
                n = d["episodes_per_command"]
                # the robot is not reset between commands: fallen in the last one = the run had a fall
                ros.append({**row(v, s, cond, d["mean"]), "runs": n,
                            "runs_with_fall": round(d["per_command"][-1]["fall_rate"] * n),
                            "real_time_factor": round(d["real_time_factor"], 2)})
    write_csv("gazebo_pd_over_ros.csv", ros)
    conds = [("no pushes", "no pushes"), ("pushes", "random pushes")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    grouped_bars(axes[0], ros, conds, "fall_rate", "20 s commands with a fall", "{:.0%}", True)
    grouped_bars(axes[1], ros, conds, "register_hit_rate", "Hind steps on the front print (< 5 cm)", "{:.0%}", True)
    legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0.06, 1, 0.91), w_pad=3)
    total = {(v, c): (sum(r["runs_with_fall"] for r in ros if (r["version"], r["condition"]) == (v, c)),
                      sum(r["runs"] for r in ros if (r["version"], r["condition"]) == (v, c)))
             for v in NAMES for c, _ in conds}
    print("[plot] runs with a fall:", total)
    save(fig, "3_gazebo_ros_lag.png", "Gazebo at about 0.5x real time, PD torques over ROS (real lag, none added), both policies on "
         f"{exp['date']}.\nBar: mean of 3 seeds x 3 runs; dots: each seed. Commands after a fall in the same run count as falls.")

    clean = []
    sources = [("MuJoCo", "mujoco", "eval_cat_default"), ("MuJoCo, pushes", "mujoco", "eval_cat_pushes"),
               ("Gazebo, PD inside", "gazebo", "gazebo_pd"), ("Gazebo, 1/4 speed", "gazebo", "gazebo_slow")]
    for v in NAMES:
        for s in SEEDS:
            clean += [row(v, s, c, load(v, sim, s, gz(v, stem))["mean"]) for c, sim, stem in sources]
    write_csv("no_lag.csv", clean)
    labels = [(c, c.replace(", ", "\n")) for c, *_ in sources]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    grouped_bars(axes[0], clean, labels, "register_hit_rate", "Hind steps on the front print (< 5 cm)", "{:.0%}", True)
    grouped_bars(axes[1], clean, labels, "lin_vel_rmse", "Linear velocity error [m/s]", "{:.3f}", False)
    legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0.06, 1, 0.91), w_pad=3)
    save(fig, "4_without_lag.png", "Conditions without lag; no falls for either policy. Bar: mean of 3 seeds; dots: each seed.\n"
         + exp["lag_note"])
    falls = {(r["version"], r["condition"]): r["fall_rate"] for r in clean if r["fall_rate"]}
    print("[plot] falls without lag:", falls or "none")

    learning_curves(args.runs)


if __name__ == "__main__":
    main()
