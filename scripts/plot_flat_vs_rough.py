"""Flat vs rough ground, MuJoCo vs Gazebo (2026-12-14): figures, CSVs and markdown tables.

  python scripts/plot_flat_vs_rough.py            # after `compare_sims.py collect` of the runs
  python scripts/plot_flat_vs_rough.py --tables   # also print the markdown tables of the README

Reads versions/<v>/{mujoco,gazebo}/s<seed>/ and writes versions/flat_vs_rough_2026-12/presentation/:
  flat_vs_rough.png    rough ground: crossing success and speed error vs bump height, MuJoCo vs Gazebo
  all_terrains.png     crossing success per terrain type and level, MuJoCo vs Gazebo
  data/*.csv           the numbers behind the figures (one row per policy, simulator, seed, tile)
Same crossing test in both simulators (scripts/evaluate_terrain.py, ros2/terrain_eval.sh): start at the edge of a
4 m tile, walk at 0.4 m/s, success = reach the far side without falling. A rough tile at level 0 is flat ground.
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "versions"
OUT = VERSIONS / "flat_vs_rough_2026-12" / "presentation"
# version -> (label, colour, marker, MuJoCo terrain file stem)
POLICIES = {
    "hist3_local": ("baseline v3_latency_hist3 (trained on flat ground, blind)", "#257de0", "o",
                    "eval_terrain_flat_policy"),
    "terrain": ("terrain-trained cat_terrain (height scan)", "#00a37a", "D", "eval_terrain_default"),
}
SIMS = {"mujoco": ("MuJoCo MJX", "-"), "mujoco_pushes": ("MuJoCo MJX, random pushes", ":"), "gazebo": ("Gazebo", "--")}
# sim -> (versions/ subfolder, terrain file stem suffix after the policy's MuJoCo stem; None = Gazebo file)
SIM_SOURCE = {"mujoco": ("mujoco", ""), "mujoco_pushes": ("mujoco", "_pushes"), "gazebo": ("gazebo", None)}
TYPES = ["rough", "stairs_up", "stairs_down", "boxes", "beam"]
TYPE_TITLES = {"rough": "Rough ground (bumps)", "stairs_up": "Stairs up", "stairs_down": "Stairs down",
               "boxes": "Drops and blocks", "beam": "Narrow beam"}
LEVELS = [0, 3, 6, 9]
BUMP_CM = {lv: 10.0 * lv / 9 for lv in LEVELS}   # rough_amplitude [0, 0.10] m over levels 0-9 (configs/cat_terrain.yaml)
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False, "savefig.facecolor": "white"})


def seeds(v: str, sim: str) -> list[pathlib.Path]:
    return sorted((VERSIONS / v / sim).glob("s*"))


def load(path: pathlib.Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def terrain_rows() -> list[dict]:
    rows = []
    for v, (_, _, _, mj_stem) in POLICIES.items():
        for sim, (folder, suffix) in SIM_SOURCE.items():
            stem = "gazebo_terrain" if suffix is None else mj_stem + suffix
            for sd in seeds(v, folder):
                d = load(sd / f"{stem}.json")
                if not d:
                    continue
                for r in d["per_tile"]:
                    rows.append({"version": v, "sim": sim, "seed": sd.name[1:], "type": r["type"], "level": r["level"],
                                 "episodes": r.get("episodes", d.get("episodes")),
                                 "success_rate": round(r["success_rate"], 4), "fall_rate": round(r["fall_rate"], 4),
                                 "progress": round(r["progress"], 4), "lin_vel_rmse": round(r["lin_vel_rmse"], 4)})
    return rows


def flat_rows() -> list[dict]:
    """The usual flat-ground walking test (cat-walk commands, no pushes): MuJoCo eval_cat, Gazebo with Gazebo PD."""
    rows = []
    for v in POLICIES:
        for sim, stem in (("mujoco", "eval_cat_default"), ("gazebo", "gazebo_pd")):
            for sd in seeds(v, sim):
                d = load(sd / f"{stem}.json")
                if d:
                    m = d["mean"]
                    rows.append({"version": v, "sim": sim, "seed": sd.name[1:], "fall_rate": round(m["fall_rate"], 4),
                                 "lin_vel_rmse": round(m["lin_vel_rmse"], 4),
                                 "register_hit_rate": round(m.get("register_hit_rate", float("nan")), 4),
                                 "register_err_cm": round(100 * m.get("register_err_median", float("nan")), 2)})
    return rows


def pick(rows, **kw) -> list[dict]:
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def mean_over_seeds(rows, key, **kw) -> tuple[float, list[float]] | None:
    vals = [r[key] for r in pick(rows, **kw)]
    return (st.mean(vals), vals) if vals else None


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with open(OUT / "data" / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def n_seeds(rows, v, sim) -> int:
    return len({r["seed"] for r in pick(rows, version=v, sim=sim)})


def plot_series(ax, rows, key, t, jitter=True):
    for v, (_, color, marker, _) in POLICIES.items():
        for j, (sim, (_, ls)) in enumerate(SIMS.items()):
            pts = [(lv, mean_over_seeds(rows, key, version=v, sim=sim, type=t, level=lv)) for lv in LEVELS]
            pts = [(lv, m) for lv, m in pts if m]
            if not pts:
                continue
            dx = (j - (len(SIMS) - 1) / 2) * 0.1 if jitter else 0.0
            ax.plot([lv + dx for lv, _ in pts], [m[0] for _, m in pts], color=color, ls=ls, lw=2.2, marker=marker,
                    ms=8, markeredgecolor="white", markeredgewidth=1.5, clip_on=False, zorder=3)
            for lv, (_, vals) in pts:
                if len(vals) > 1:
                    ax.scatter([lv + dx] * len(vals), vals, s=12, color=color, alpha=0.45, zorder=2, clip_on=False)


def legend_handles(rows) -> list:
    hs = []
    for v, (label, color, marker, _) in POLICIES.items():
        for sim, (sim_label, ls) in SIMS.items():
            n = n_seeds(rows, v, sim)
            if n:
                hs.append(Line2D([], [], color=color, ls=ls, lw=2.2, marker=marker, ms=8, markeredgecolor="white",
                                 label=f"{label}, {sim_label} (n={n})"))
    return hs


def plot_flat_vs_rough(rows) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.9))
    for ax, key, title in ((axes[0], "success_rate", "Tiles crossed (far side reached, no fall)"),
                           (axes[1], "lin_vel_rmse", "Forward-speed error while walking [m/s]")):
        plot_series(ax, rows, key, "rough")
        ax.set_xticks(LEVELS, [f"flat\n(level 0)" if lv == 0 else f"±{BUMP_CM[lv]:.0f} cm\n(level {lv})"
                               for lv in LEVELS])
        ax.set_xlim(-0.5, 9.5)
        ax.set_xlabel("ground: bump height of the rough tile")
        ax.set_title(title, pad=12)
    axes[0].set_ylim(0, 1.0)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].text(4.5, 0.55, "all lines at 92-100%, pushes included:\nrough ground up to ±10 cm almost never\nmakes either policy fall, in either simulator",
                 ha="center", va="center", color=INK, fontsize=11)
    axes[1].set_ylim(bottom=0)
    fig.legend(handles=legend_handles(rows), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.035), fontsize=11)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=3)
    fig.text(0.01, 0.005, "Cross a 4 m tile at 0.4 m/s. Solid: MuJoCo MJX, dotted: MuJoCo with random pushes, dashed: Gazebo. "
             "Line: mean over seeds; dots: each seed.", fontsize=10, color=MUTED)
    fig.savefig(OUT / "flat_vs_rough.png", dpi=180)
    plt.close(fig)
    print(f"[plot] {(OUT / 'flat_vs_rough.png').relative_to(ROOT)}")


def plot_all_terrains(rows) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(18, 5.4), sharey=True)
    for ax, t in zip(axes, TYPES):
        plot_series(ax, rows, "success_rate", t)
        ax.set_xticks(LEVELS)
        ax.set_xlim(-0.5, 9.5)
        ax.set_xlabel("difficulty level")
        ax.set_title(TYPE_TITLES[t], pad=10, fontsize=13)
    axes[0].set_ylim(0, 1.0)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_ylabel("tiles crossed (far side, no fall)")
    fig.legend(handles=legend_handles(rows), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.035), fontsize=11)
    fig.tight_layout(rect=(0, 0.21, 1, 1), w_pad=1.5)
    fig.text(0.01, 0.005, "Level 0 = easiest (rough level 0 is flat), level 9 = hardest: bumps ±10 cm, steps 14 cm, "
             "beam 15 cm wide. Solid: MuJoCo MJX, dotted: MuJoCo with random pushes, dashed: Gazebo.", fontsize=10, color=MUTED)
    fig.savefig(OUT / "all_terrains.png", dpi=180)
    plt.close(fig)
    print(f"[plot] {(OUT / 'all_terrains.png').relative_to(ROOT)}")


def fmt(m, pct=True, d=3) -> str:
    if not m:
        return "–"
    mean, vals = m
    if pct:
        return f"{mean:.0%}" + (f" ± {st.stdev(vals):.0%}" if len(vals) > 1 else "")
    return f"{mean:.{d}f}" + (f" ± {st.stdev(vals):.{d}f}" if len(vals) > 1 else "")


def tables(rows, flat) -> None:
    print("### Rough ground: tiles crossed (forward-speed error [m/s])\n")
    print("| policy | simulator | seeds | flat (level 0) | ±3 cm (level 3) | ±7 cm (level 6) | ±10 cm (level 9) |")
    print("|---|---|---|---|---|---|---|")
    for v, (label, *_rest) in POLICIES.items():
        for sim, (sim_label, _) in SIMS.items():
            n = n_seeds(rows, v, sim)
            if not n:
                continue
            cells = [f"{fmt(mean_over_seeds(rows, 'success_rate', version=v, sim=sim, type='rough', level=lv))} "
                     f"({fmt(mean_over_seeds(rows, 'lin_vel_rmse', version=v, sim=sim, type='rough', level=lv), False)})"
                     for lv in LEVELS]
            print(f"| {label} | {sim_label} | {n} | " + " | ".join(cells) + " |")
    print("\n### All terrain types: tiles crossed, mean over levels 0/3/6/9\n")
    print("| policy | simulator | seeds | " + " | ".join(TYPE_TITLES[t] for t in TYPES) + " | all tiles |")
    print("|---" * (len(TYPES) + 4) + "|")
    for v, (label, *_rest) in POLICIES.items():
        for sim, (sim_label, _) in SIMS.items():
            n = n_seeds(rows, v, sim)
            if not n:
                continue
            per_seed = {}
            for r in pick(rows, version=v, sim=sim):
                per_seed.setdefault((r["type"], r["seed"]), []).append(r["success_rate"])
            cells = []
            for t in TYPES + ["all"]:
                vals = [st.mean(x) for (tt, _), x in per_seed.items() if t in (tt, "all")] if t != "all" else \
                    [st.mean([r["success_rate"] for r in pick(rows, version=v, sim=sim, seed=s)])
                     for s in sorted({r["seed"] for r in pick(rows, version=v, sim=sim)})]
                cells.append(fmt((st.mean(vals), vals) if vals else None))
            print(f"| {label} | {sim_label} | {n} | " + " | ".join(cells) + " |")
    print("\n### Flat ground, the usual walking test (cat-walk commands, no pushes)\n")
    print("| policy | simulator | seeds | falls | forward-speed error [m/s] | register hits | register error [cm] |")
    print("|---|---|---|---|---|---|---|")
    for v, (label, *_rest) in POLICIES.items():
        for sim, (sim_label, _) in SIMS.items():
            rs = pick(flat, version=v, sim=sim)
            if not rs:
                continue
            m = lambda k: (st.mean([r[k] for r in rs]), [r[k] for r in rs])  # noqa: E731
            print(f"| {label} | {sim_label}{' (PD in Gazebo)' if sim == 'gazebo' else ''} | {len(rs)} | "
                  f"{fmt(m('fall_rate'))} | {fmt(m('lin_vel_rmse'), False)} | {fmt(m('register_hit_rate'))} | "
                  f"{fmt(m('register_err_cm'), False, 1)} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", action="store_true", help="print the markdown tables")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, flat = terrain_rows(), flat_rows()
    write_csv("terrain_crossings.csv", rows)
    write_csv("flat_walking.csv", flat)
    plot_flat_vs_rough(rows)
    plot_all_terrains(rows)
    if args.tables:
        tables(rows, flat)
