"""Post-hoc analysis from saved probabilities (no retraining):
1. Split conformal calibrated on the validation split (as in train_eval.py).
2. Class-conditional (Mondrian) conformal, calibrated per class on validation.
3. "Site recalibration": conformal calibrated on half of the test split and
   evaluated on the other half, over 200 random splits. This shows what happens
   when calibration data come from the same distribution as deployment data.
Also draws reliability diagrams and per-class coverage plots.

Usage: python src/analysis.py --dataset pneumoniamnist
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import (conformal_threshold_lac, sets_lac, set_stats, conformal_threshold_aps, sets_aps)

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="pneumoniamnist")
p.add_argument("--alpha", type=float, default=0.1)
p.add_argument("--n_splits", type=int, default=200)
a = p.parse_args()

R = "results"
m = json.load(open(f"{R}/{a.dataset}_metrics.json"))
z = np.load(f"{R}/{a.dataset}_test_probs.npz")
probs, y, cal_p, cal_y = z["probs"], z["y"], z["cal_probs"], z["cal_y"]
K = probs.shape[1]
labels = [m["labels"][str(i)] for i in range(K)]
out = {"alpha": a.alpha}

# 1. standard split conformal on validation (LAC), and randomized APS over 50 seeds
q = conformal_threshold_lac(cal_p, cal_y, a.alpha)
out["lac_val_calibrated"] = {"qhat": float(q), **set_stats(sets_lac(probs, q), y, K)}
aps = []
for s in range(50):
    qa = conformal_threshold_aps(cal_p, cal_y, a.alpha, np.random.RandomState(s))
    aps.append(set_stats(sets_aps(probs, qa, np.random.RandomState(1000 + s)), y, K))
out["aps_val_calibrated_50_seeds"] = {
    "coverage_mean": float(np.mean([x["coverage"] for x in aps])), "coverage_sd": float(np.std([x["coverage"] for x in aps])),
    "coverage_min": float(np.min([x["coverage"] for x in aps])), "coverage_max": float(np.max([x["coverage"] for x in aps])),
    "mean_set_size_mean": float(np.mean([x["mean_set_size"] for x in aps])),
    "per_class_coverage_mean": {c: float(np.mean([x["per_class"][c]["coverage"] for x in aps])) for c in aps[0]["per_class"]}}

# Bootstrap CIs for ECE (test images resampled)
from metrics import ece
rngb = np.random.RandomState(0)
eces = [ece(probs[i], y[i]) for i in (rngb.randint(0, len(y), len(y)) for _ in range(1000))]
out["ece_temperature_scaled_ci95"] = [float(np.percentile(eces, 2.5)), float(np.percentile(eces, 97.5))]

# 2. Mondrian (class-conditional) LAC: one threshold per class
sets = np.zeros_like(probs, dtype=bool)
q_class = {}
for c in range(K):
    mc = cal_y == c
    q_class[c] = float(conformal_threshold_lac(cal_p[mc], cal_y[mc], a.alpha))  # inf if too few points
    sets[:, c] = probs[:, c] >= 1 - q_class[c]
out["mondrian_val_calibrated"] = {"qhat_per_class": q_class, **set_stats(sets, y, K)}

# 3. calibrate on half of the test split, evaluate on the other half
rng = np.random.RandomState(0)
cov, size, cov_cls = [], [], {c: [] for c in range(K)}
for _ in range(a.n_splits):
    perm = rng.permutation(len(y))
    h = len(y) // 2
    ci, ei = perm[:h], perm[h:]
    qq = conformal_threshold_lac(probs[ci], y[ci], a.alpha)
    st = set_stats(sets_lac(probs[ei], qq), y[ei], K)
    cov.append(st["coverage"])
    size.append(st["mean_set_size"])
    for c, v in st["per_class"].items():
        cov_cls[int(c)].append(v["coverage"])
out["lac_test_half_calibrated"] = {
    "n_splits": a.n_splits,
    "coverage_mean": float(np.mean(cov)), "coverage_sd": float(np.std(cov)),
    "coverage_p5": float(np.percentile(cov, 5)), "mean_set_size_mean": float(np.mean(size)),
    "per_class_coverage_mean": {str(c): float(np.mean(v)) for c, v in cov_cls.items() if v}}
with open(f"{R}/{a.dataset}_analysis.json", "w") as f:
    json.dump(out, f, indent=2)
# Keep the LAC entry of *_metrics.json (used by the demo) in sync with this corrected computation.
m["conformal"]["LAC"] = out["lac_val_calibrated"]
m["conformal"]["APS"] = {"note": "see *_analysis.json, aps_val_calibrated_50_seeds"}
with open(f"{R}/{a.dataset}_metrics.json", "w") as f:
    json.dump(m, f, indent=2)

# reliability diagrams
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, key, title in zip(axes, ["uncalibrated", "temperature_scaled"],
                          ["Before temperature scaling", f"After (T = {m['temperature']:.2f})"]):
    bins = m[key]["reliability"]
    conf = [b["confidence"] for b in bins]
    acc = [b["accuracy"] for b in bins]
    w = [b["hi"] - b["lo"] for b in bins]
    ax.bar([b["lo"] for b in bins], acc, width=w, align="edge", edgecolor="black", color="#9ecae1", label="accuracy")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.scatter(conf, acc, s=12, color="#08519c", zorder=3)
    ax.set_title(f"{title}\nECE = {m[key]['ece_15bins']:.3f}", fontsize=10)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle(f"{a.dataset}: reliability on the test split", fontsize=11)
fig.tight_layout()
fig.savefig(f"{R}/{a.dataset}_reliability.png", dpi=150)

# per-class coverage plot
fig, ax = plt.subplots(figsize=(max(6, 1.1 * K + 2), 4))
x = np.arange(K)
wd = 0.27
series = [("LAC, val-calibrated", out["lac_val_calibrated"]["per_class"]),
          ("Mondrian, val-calibrated", out["mondrian_val_calibrated"]["per_class"])]
for i, (name, pc) in enumerate(series):
    ax.bar(x + (i - 1) * wd, [pc.get(str(c), {}).get("coverage", np.nan) for c in range(K)], wd,
           label=name, edgecolor="black")
ax.bar(x + wd, [out["lac_test_half_calibrated"]["per_class_coverage_mean"].get(str(c), np.nan) for c in range(K)],
       wd, label="LAC, calibrated on test half (mean of 200)", edgecolor="black")
ax.axhline(1 - a.alpha, color="red", ls="--", lw=1, label=f"target {1 - a.alpha:.0%}")
short = [l if len(l) < 18 else l[:16] + "." for l in labels]
ax.set_xticks(x)
ax.set_xticklabels(short, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("coverage on test")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=7, loc="lower right")
ax.set_title(f"{a.dataset}: per-class coverage of 90% prediction sets", fontsize=10)
fig.tight_layout()
fig.savefig(f"{R}/{a.dataset}_coverage_per_class.png", dpi=150)

print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("coverage", "mean_set_size", "empty_rate",
                                                                "coverage_mean", "coverage_sd", "coverage_p5",
                                                                "mean_set_size_mean")}
                  for k, v in out.items() if isinstance(v, dict)}, indent=1))
