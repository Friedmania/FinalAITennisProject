"""Poster figures (SVG, drawn at true printed size so point sizes are real)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bayes_filter import _sig
from markov import match_win

R = "../results"
FIG = "../poster/figs"
os.makedirs(FIG, exist_ok=True)
d = json.load(open(f"{R}/poster_data.json"))
summ = json.load(open(f"{R}/summary.json"))
alpha = d["alpha"]

TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
BLUE, GRAY = "#257de0", "#a3a3a3"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
plt.rcParams.update({
    "font.family": "Inter", "font.size": 20, "svg.fonttype": "none",
    "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2, "axes.labelsize": 19,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 8, "ytick.major.pad": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 18,
})


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.svg", transparent=True)
    fig.savefig(f"{FIG}/{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


def dot_whisker(ax, labels, vals, lo, hi, colors):
    y = np.arange(len(labels))[::-1]
    for yi, v, l, h, c in zip(y, vals, lo, hi, colors):
        ax.plot([l, h], [yi, yi], color=c, lw=4, solid_capstyle="round", zorder=2)
        ax.scatter([v], [yi], s=260, color=c, edgecolor="white", linewidth=2.5, zorder=3)
        ax.text(h + 0.0006, yi, f"{v:.3f}", va="center", ha="left", fontsize=18, color=TEXT)
    ax.set_yticks(y, labels, fontsize=20, color=TEXT)
    ax.axvline(0, color=TEXT2, lw=1.6, zorder=1)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(labels) - 0.4)


# 1. improvement over each baseline (paired bootstrap CIs)
sig = summ["log_loss_diff_vs_bayesian (negative = Bayesian better)"]
base = ["ATP ranking", "Elo", "Surface Elo", "Glicko-2"]
fig, ax = plt.subplots(figsize=(9.25, 3.0), constrained_layout=True)
dot_whisker(ax, base, [-sig[b]["mean_diff"] for b in base], [-sig[b]["ci_high"] for b in base],
            [-sig[b]["ci_low"] for b in base], [BLUE] * 4)
ax.set_xlim(-0.002, 0.031)
ax.set_xlabel("Log-loss reduction vs. baseline (higher = Bayesian better)")
save(fig, "improvement")

# 2. ablation: how much worse without each part
ab = d["ablation"]
fig, ax = plt.subplots(figsize=(9.25, 3.0), constrained_layout=True)
cols = [BLUE if a["lo"] > 0 else GRAY for a in ab]
dot_whisker(ax, [a["component"] for a in ab], [a["diff"] for a in ab], [a["lo"] for a in ab], [a["hi"] for a in ab], cols)
ax.set_xlim(-0.004, 0.034)
ax.set_xlabel("Log-loss increase without this part")
save(fig, "ablation")

# 3. skill over time: chance to beat a fixed reference (typical 2025 top-10 player)
sm = pd.DataFrame(d["skill_map"])
ref = sm.iloc[5:15][["serve", "return"]].mean()
fig, ax = plt.subplots(figsize=(9.25, 4.1), constrained_layout=True)
label_y = {}
for c, (nm, t) in zip(CAT, d["trajectories"].items()):
    x = pd.to_datetime(t["date"])
    s, r, sd = np.array(t["s"]), np.array(t["r"]), np.array(t["sd"])
    p = match_win(_sig(alpha + s - ref["return"]), _sig(alpha + ref["serve"] - r), 3)
    lo = match_win(_sig(alpha + s - 0.5 * 1.645 * sd - ref["return"]), _sig(alpha + ref["serve"] - r + 0.5 * 1.645 * sd), 3)
    hi = match_win(_sig(alpha + s + 0.5 * 1.645 * sd - ref["return"]), _sig(alpha + ref["serve"] - r - 0.5 * 1.645 * sd), 3)
    ax.fill_between(x, lo, hi, color=c, alpha=0.10, lw=0)
    ax.plot(x, p, color=c, lw=3.2)
    label_y[nm] = (x[-1], p[-1], c)
# direct labels at line ends, nudged apart
items = sorted(label_y.items(), key=lambda kv: kv[1][1])
placed = []
for nm, (x, y, c) in items:
    yy = y
    for q in placed:
        if abs(yy - q) < 0.055:
            yy = q + 0.055
    placed.append(yy)
    ax.text(x + pd.Timedelta(days=120), yy, nm.split()[-1], color=TEXT, fontsize=18, va="center",
            fontweight="semibold")
    ax.plot([x], [y], "o", ms=9, color=c, mec="white", mew=2)
ax.set_xlim(pd.Timestamp("2003-01-01"), pd.Timestamp("2029-06-01"))
ax.set_ylim(0.15, 0.95)
ax.set_xticks(pd.to_datetime(["2004-01-01","2008-01-01","2012-01-01","2016-01-01","2020-01-01","2024-01-01"]), ["2004","2008","2012","2016","2020","2024"])
ax.set_yticks([0.2, 0.4, 0.6, 0.8], ["20%", "40%", "60%", "80%"])
ax.axhline(0.5, color=TEXT2, lw=1.4, ls=(0, (4, 4)))
ax.set_ylabel("Chance to beat a typical\n2025 top-10 player (best of 3)")
ax.grid(axis="x", visible=False)
save(fig, "trajectories")

# 4. calibration
fig, ax = plt.subplots(figsize=(4.55, 4.0), constrained_layout=True)
ax.plot([0, 1], [0, 1], color=TEXT2, lw=1.4, ls=(0, (4, 4)))
for nm, c, lab in [("Elo", GRAY, "Elo"), ("Bayesian (full posterior)", BLUE, "Bayesian")]:
    rows = d["calibration"][nm]
    ax.plot([r["pred"] for r in rows], [r["obs"] for r in rows], "-o", color=c, lw=3, ms=10, mec="white", mew=2, label=lab)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"]); ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
ax.set_xlabel("Predicted win chance"); ax.set_ylabel("Actual win rate")
ax.legend(loc="upper left", handlelength=1.2)
save(fig, "calibration")

# 5. accuracy by segment
seg = d["segments"]
fig, ax = plt.subplots(figsize=(4.55, 4.0), constrained_layout=True)
labs = [s["segment"].replace("Best of ", "Bo") for s in seg]
yb = np.arange(len(seg))[::-1]
h = 0.36
ax.barh(yb + h / 2, [s["Surface Elo"] * 100 for s in seg], height=h - 0.04, color=GRAY, label="Surface Elo")
ax.barh(yb - h / 2, [s["Bayesian (full posterior)"] * 100 for s in seg], height=h - 0.04, color=BLUE, label="Bayesian")
for y_, s in zip(yb, seg):
    ax.text(s["Bayesian (full posterior)"] * 100 + 0.4, y_ - h / 2, f"{s['Bayesian (full posterior)'] * 100:.1f}", va="center", fontsize=16, color=TEXT)
ax.set_yticks(yb, labs, color=TEXT)
ax.set_xlim(55, 77)
ax.set_xlabel("Accuracy (%)")
ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
fig.legend(loc="outside upper center", ncol=2, fontsize=16, handlelength=1, columnspacing=1.2)
save(fig, "segments")

# 6. skill map: serve vs return, active players
fig, ax = plt.subplots(figsize=(9.25, 4.05), constrained_layout=True)
xs, ys = sm["serve"].to_numpy(), sm["return"].to_numpy()
for tot in np.arange(-0.4, 1.0, 0.2):
    xx = np.linspace(-0.3, 0.6, 2)
    ax.plot(xx, tot - xx, color=GRID, lw=1.2, zorder=0)
ax.scatter(xs, ys, s=110, color=GRAY, edgecolor="white", linewidth=1.5, zorder=2)
top = sm.head(10)
ax.scatter(top["serve"], top["return"], s=170, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
offsets = {"Jannik Sinner": (-14, 10, "right"), "Carlos Alcaraz": (12, 6, "left"), "Novak Djokovic": (12, -4, "left"),
           "Alex de Minaur": (-14, 0, "right"), "Jack Draper": (14, 10, "left"), "Alexander Zverev": (12, 4, "left"),
           "Taylor Fritz": (12, 2, "left"), "Lorenzo Musetti": (-14, 14, "right"), "Felix Auger-Aliassime": (30, -78, "left"),
           "Matteo Berrettini": (12, -4, "left")}
short = {"Alex de Minaur": "de Minaur", "Felix Auger-Aliassime": "Auger-Aliassime"}
for _, r in top.iterrows():
    dx, dy, ha = offsets.get(r["name"], (10, 0, "left"))
    arrow = dict(arrowstyle="-", color=TEXT2, lw=1.2, shrinkA=2, shrinkB=7) if abs(dy) > 40 else None
    ax.annotate(short.get(r["name"], r["name"].split()[-1]), (r["serve"], r["return"]), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=17, color=TEXT, arrowprops=arrow)
ax.set_xlim(sm["serve"].min() - 0.05, 0.52); ax.set_ylim(sm["return"].min() - 0.05, 0.42)
ax.set_xlabel("Serve skill (log-odds vs. tour average)  →  better server")
ax.set_ylabel("Return skill  →")
ax.axhline(0, color=AXIS, lw=1.2); ax.axvline(0, color=AXIS, lw=1.2)
save(fig, "skillmap")
print("ref player:", ref.to_dict())
