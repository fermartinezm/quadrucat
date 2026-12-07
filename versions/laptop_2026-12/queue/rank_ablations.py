"""Rank reward ablations by how much removing the term changed the policy (written with Claude).

Compares each runs/ablate_<term>_s0_* with the mean of all runs/go1_ppo_base_s*_* runs on
eval/default.json and eval/pushes.json:
  score = sum over {default, pushes} of |relative change in lin_vel_rmse| + 5 * |change in fall rate|
Falls weigh more because a policy that falls more is the clearest sign a term mattered.
This only sees tracking and falls; an ablation that changes the gait without hurting tracking
(e.g. foot slip) can rank low, so watch the videos too.

Prints the ranked term names on line 1 and "term:score" pairs on line 2.
  python runs/_queue/rank_ablations.py feet_slip pose orientation ...
"""
import glob
import json
import os
import statistics
import sys

RUNS = os.environ.get("RUNS_DIR", "runs")
TAGS = ("default", "pushes")


def load(run, tag):
    try:
        with open(f"{run}/eval/{tag}.json") as f:
            return json.load(f)["mean"]
    except (OSError, KeyError, ValueError):
        return None


def mean_ref(runs, tag, key):
    vals = [m[key] for r in runs if (m := load(r, tag))]
    return statistics.mean(vals) if vals else None


terms = sys.argv[1:]
base = sorted(glob.glob(f"{RUNS}/go1_ppo_base_s*_*"))
ref = {(t, k): mean_ref(base, t, k) for t in TAGS for k in ("lin_vel_rmse", "fall_rate")}
scores = {}
for term in terms:
    runs = sorted(glob.glob(f"{RUNS}/ablate_{term}_s0_*"))
    if not runs:
        continue
    score, seen = 0.0, False
    for t in TAGS:
        m = load(runs[-1], t)
        if m is None or ref[(t, "lin_vel_rmse")] is None:
            continue
        seen = True
        score += abs(m["lin_vel_rmse"] - ref[(t, "lin_vel_rmse")]) / ref[(t, "lin_vel_rmse")]
        score += 5 * abs(m["fall_rate"] - ref[(t, "fall_rate")])
    if seen:
        scores[term] = score

ranked = sorted(scores, key=scores.get, reverse=True)
ranked += [t for t in terms if t not in scores]   # no results yet: keep the given order at the end
print(" ".join(ranked))
print(" ".join(f"{t}:{scores[t]:.2f}" for t in ranked if t in scores) or "no ablation results found")
