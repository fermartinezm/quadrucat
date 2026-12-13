"""Figures for the final-night experiment (12-13 Dec 2026): action delay range x action memory length.

  python scripts/plot_final_night.py        # after `compare_sims.py collect` of the runs

Reads versions/<variant>/{mujoco,gazebo}/s<seed>/*.json and writes versions/final_night_2026-12/presentation/:
  delay_sweep.png      falls and register hits vs a fixed action delay of 0-100 ms (MuJoCo MJX, no pushes)
  gazebo.png           register hits per Gazebo condition
  data/*.csv           the numbers behind the figures (one row per variant and seed)
Colour = how many past actions the policy sees (1, 3, 5); line style = delay range in training.
"""
from __future__ import annotations

import csv
import json
import pathlib
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "versions" / "final_night_2026-12" / "presentation"
# version -> (memory length, max delay in training [ms])
VARIANTS = {"hist1_local": (1, 40), "hist3_local": (3, 40), "hist5": (5, 40),
            "hist1_lat80": (1, 80), "hist3_lat80": (3, 80), "hist5_lat80": (5, 80)}
COLORS = {1: "#f47230", 3: "#257de0", 5: "#00a37a"}        # colour-blind safe
MARKERS = {1: "s", 3: "o", 5: "D"}
DELAYS = {0: "eval_cat_default", 20: "eval_cat_lat1", 40: "eval_cat_lat2", 60: "eval_cat_lat3",
          80: "eval_cat_lat4", 100: "eval_cat_lat5"}
GAZEBO = [("Gazebo PD", "gazebo_pd"), ("PD over ROS", "gazebo"), ("PD over ROS,\n1/4 speed", "gazebo_slow"),
          ("Gazebo PD,\npushes", "gazebo_pd_pushes"), ("PD over ROS,\npushes", "gazebo_pushes")]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False, "savefig.facecolor": "white"})


def seeds(v: str, sim: str) -> list[pathlib.Path]:
    return sorted((ROOT / "versions" / v / sim).glob("s*"))


def mean_of(path: pathlib.Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8"))["mean"] if path.exists() else None


def label(v: str) -> str:
    h, d = VARIANTS[v]
    n = len(seeds(v, "mujoco"))
    return f"{h} action{'s' if h > 1 else ''}, trained 0-{d} ms (n={n})"


def write_csv(name: str, rows: list[dict]) -> None:
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with open(OUT / "data" / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def delay_sweep() -> None:
    rows = []
    for v in VARIANTS:
        for sd in seeds(v, "mujoco"):
            for d, stem in DELAYS.items():
                m = mean_of(sd / f"{stem}.json")
                if m:
                    rows.append({"version": v, "seed": sd.name[1:], "delay_ms": d, "fall_rate": round(m["fall_rate"], 4),
                                 "register_hit_rate": round(m["register_hit_rate"], 4),
                                 "register_err_cm": round(100 * m["register_err_median"], 2),
                                 "lin_vel_rmse": round(m["lin_vel_rmse"], 4)})
    write_csv("delay_sweep.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, key, title in zip(axes, ("fall_rate", "register_hit_rate"),
                              ("Episodes that end in a fall", "Hind steps on the front print (< 5 cm)")):
        for v, (h, dmax) in VARIANTS.items():
            xs = sorted({r["delay_ms"] for r in rows if r["version"] == v})
            if not xs:
                continue
            ms = [st.mean(r[key] for r in rows if r["version"] == v and r["delay_ms"] == d) for d in xs]
            ax.plot(xs, ms, color=COLORS[h], marker=MARKERS[h], ms=7, lw=2.2, ls="-" if dmax == 80 else "--",
                    label=label(v), markeredgecolor="white", clip_on=False, zorder=3)
            for d in xs:
                vals = [r[key] for r in rows if r["version"] == v and r["delay_ms"] == d]
                ax.scatter([d + (h - 3) * 0.8] * len(vals), vals, s=10, color=COLORS[h], alpha=0.45, zorder=2,
                           clip_on=False)
        ax.axvspan(40, 80, color="#f6f6f6", zorder=0)
        ax.axvspan(80, 104, color="#ececec", zorder=0)
        ax.text(60, 1.03, "only in 0-80 ms\ntraining", ha="center", va="bottom", color=MUTED, fontsize=10)
        ax.text(92, 1.03, "in no\ntraining", ha="center", va="bottom", color=MUTED, fontsize=10)
        ax.set(xticks=list(DELAYS), xlim=(-3, 104), ylim=(0, 1.0),
               xlabel="fixed delay between the policy and the motors [ms]")
        ax.set_title(title, pad=40)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].text(2, 0.12, "trained with 0-80 ms (solid lines): no falls at any delay", color=INK, fontsize=11)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.03), fontsize=11)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=3)
    fig.text(0.01, 0.005, "MuJoCo MJX, no pushes, cat-walk eval commands. Line: mean over seeds; dots: each seed. "
             "Dashed: trained with 0-40 ms, solid: 0-80 ms.", fontsize=10, color=MUTED)
    fig.savefig(OUT / "delay_sweep.png", dpi=180)
    plt.close(fig)
    print(f"[plot] {(OUT / 'delay_sweep.png').relative_to(ROOT)}")


def gazebo() -> None:
    rows = []
    for v in VARIANTS:
        for sd in seeds(v, "gazebo"):
            for cond, stem in GAZEBO:
                m = mean_of(sd / f"{stem}.json")
                if m:
                    rows.append({"version": v, "seed": sd.name[1:], "condition": cond.replace("\n", " "),
                                 "fall_rate": round(m["fall_rate"], 4), "register_hit_rate": round(m["register_hit_rate"], 4),
                                 "register_err_cm": round(100 * m["register_err_median"], 2),
                                 "lin_vel_rmse": round(m["lin_vel_rmse"], 4)})
    if not rows:
        return
    write_csv("gazebo.csv", rows)
    vs = [v for v in VARIANTS if any(r["version"] == v for r in rows)]
    fig, ax = plt.subplots(figsize=(14, 5.6))
    w = 0.8 / len(vs)
    for j, v in enumerate(vs):
        h, dmax = VARIANTS[v]
        for i, (cond, _) in enumerate(GAZEBO):
            vals = [r["register_hit_rate"] for r in rows if r["version"] == v and r["condition"] == cond.replace("\n", " ")]
            if not vals:
                continue
            x = i + (j - (len(vs) - 1) / 2) * w
            n = len(vals)
            ax.bar(x, st.mean(vals), w * 0.92, color=COLORS[h], alpha=1.0 if dmax == 80 else 0.45,
                   hatch=None if dmax == 80 else "//", edgecolor="white",
                   label=f"{h} action{'s' if h > 1 else ''}, trained 0-{dmax} ms (n={n})" if i == 0 else None)
            ax.scatter([x] * n, vals, s=14, color=INK, zorder=3)
    ax.set_xticks(range(len(GAZEBO)), [c for c, _ in GAZEBO], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set(ylim=(0.5, 1.02), title="Gazebo: hind steps on the front print (< 5 cm); no falls in any run")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.03), fontsize=11)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.text(0.01, 0.005, "Native Linux laptop, real time 1.0x. Bar: mean over seeds (3 repetitions each, 1 at 1/4 speed); "
             "dots: each seed. Y axis starts at 50%.", fontsize=10, color=MUTED)
    fig.savefig(OUT / "gazebo.png", dpi=180)
    plt.close(fig)
    print(f"[plot] {(OUT / 'gazebo.png').relative_to(ROOT)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    delay_sweep()
    gazebo()
