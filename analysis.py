"""Compute the numbers behind the poster figures -> results/poster_data.json."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bayes_filter import BayesSkillModel, Params, _sig
from data import SURFACES, load
from markov import match_win
from metrics import EPS, accuracy, log_loss

R = "../results"
df = load("/home/claude/tml_data")
pred = pd.read_csv(f"{R}/predictions.csv")
summ = json.load(open(f"{R}/summary.json"))
test = (pred["split"] == "test").to_numpy()
rng = np.random.default_rng(0)
B = 2000
idx = rng.integers(0, test.sum(), (B, test.sum()))
out = {}

# 1. model comparison: log loss + accuracy with bootstrap CIs on test
models = ["ATP ranking", "Elo", "Surface Elo", "Glicko-2", "Bayesian (full posterior)"]
comp = []
for m in models:
    p = pred[m].to_numpy()[test]
    ll = -np.log(np.clip(p, EPS, 1))
    lls = ll[idx].mean(1)
    acc = (p > 0.5).astype(float)
    accs = acc[idx].mean(1)
    comp.append({"model": m, "log_loss": ll.mean(), "ll_lo": np.percentile(lls, 2.5), "ll_hi": np.percentile(lls, 97.5),
                 "accuracy": acc.mean(), "acc_lo": np.percentile(accs, 2.5), "acc_hi": np.percentile(accs, 97.5)})
out["comparison"] = comp

# 2. ablations: increase in log loss when a component is removed (paired bootstrap)
full = -np.log(np.clip(pred["Bayesian (full posterior)"].to_numpy()[test], EPS, 1))
abl = []
for m, label in [("Ablation: static skills (no drift)", "Skills change over time"),
                 ("Ablation: no surface offsets", "Surface-specific skill"),
                 ("Ablation: match results only (no serve points)", "Learn from serve points"),
                 ("Bayesian (plug-in mean)", "Average over uncertainty")]:
    other = -np.log(np.clip(pred[m].to_numpy()[test], EPS, 1))
    d = (other - full)[idx].mean(1)
    abl.append({"component": label, "diff": float((other - full).mean()), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
out["ablation"] = abl

# 3. calibration (random orientation so bins cover 0-1)
flip = np.random.default_rng(1).random(test.sum()) < 0.5
y = (~flip).astype(float)
cal = {}
for m in ["Bayesian (full posterior)", "Elo"]:
    p = pred[m].to_numpy()[test]
    q = np.where(flip, 1 - p, p)
    bins = np.clip((q * 10).astype(int), 0, 9)
    rows = []
    for b in range(10):
        k = bins == b
        if k.sum() >= 30:
            rows.append({"pred": float(q[k].mean()), "obs": float(y[k].mean()), "n": int(k.sum())})
    cal[m] = rows
out["calibration"] = cal

# 4. by surface and by format (test)
d_test = df[df["split"] == "test"].reset_index(drop=True)
assert len(d_test) == test.sum()
seg = []
for col, vals in [("surface", SURFACES), ("best_of", [3, 5])]:
    for v in vals:
        k = (d_test[col] == v).to_numpy()
        row = {"segment": f"{v}" if col == "surface" else f"Best of {v}", "n": int(k.sum())}
        for m in ["Bayesian (full posterior)", "Surface Elo"]:
            row[m] = accuracy(pred[m].to_numpy()[test][k])
        seg.append(row)
out["segments"] = seg

# 5. refit model with tuned params: uncertainty analysis + skill trajectories + skill map
prm = Params(**summ["params"])
model = BayesSkillModel(prm).fit_predict(df)
alpha = prm.alpha
tmask = (df["split"] == "test").to_numpy()
lo, hi = model.interval(tmask, n_samples=300)
width = hi - lo
p = pred["Bayesian (full posterior)"].to_numpy()[test]
qs = np.quantile(width, [0, 0.25, 0.5, 0.75, 1])
unc = []
for i in range(4):
    k = (width >= qs[i]) & (width <= qs[i + 1])
    unc.append({"bin": ["Most certain", "", "", "Least certain"][i], "width": float(width[k].mean()),
                "accuracy": accuracy(p[k]), "log_loss": log_loss(p[k]), "n": int(k.sum())})
out["uncertainty"] = unc


def vs_avg(s, r, best_of=3):
    """P(beat a tour-average player, skill 0) in a best-of-3 match."""
    return match_win(_sig(alpha + s), _sig(alpha - r), best_of)


names = pd.concat([df[["winner_id", "winner_name"]].set_axis(["id", "name"], axis=1),
                   df[["loser_id", "loser_name"]].set_axis(["id", "name"], axis=1)]).drop_duplicates("id").set_index("id")["name"]
long = pd.concat([
    pd.DataFrame({"id": df["winner_id"], "date": df["date"], "s": model.post[:, 0], "r": model.post[:, 1], "v": model.post_var[:, 0]}),
    pd.DataFrame({"id": df["loser_id"], "date": df["date"], "s": model.post[:, 2], "r": model.post[:, 3], "v": model.post_var[:, 1]}),
]).sort_values("date", kind="mergesort")
traj = {}
for nm in ["Roger Federer", "Rafael Nadal", "Novak Djokovic", "Jannik Sinner", "Carlos Alcaraz"]:
    pid = names[names == nm].index[0]
    g = long[long["id"] == pid].set_index("date").resample("QE").last().dropna()
    g = g[g.index >= "2003-01-01"]
    sd = np.sqrt(g["v"].to_numpy())
    mid = vs_avg(g["s"].to_numpy(), g["r"].to_numpy())
    lo_ = vs_avg(g["s"].to_numpy() - 0.8225 * sd, g["r"].to_numpy() - 0.8225 * sd)
    hi_ = vs_avg(g["s"].to_numpy() + 0.8225 * sd, g["r"].to_numpy() + 0.8225 * sd)
    traj[nm] = {"date": [d.strftime("%Y-%m-%d") for d in g.index], "p": mid.tolist(), "lo": lo_.tolist(), "hi": hi_.tolist(),
                "s": g["s"].tolist(), "r": g["r"].tolist(), "sd": sd.tolist()}
out["trajectories"] = traj

# skill map of currently active players (>= 30 tour matches in 2025)
recent = df[df["year"] == 2025]
cnt = pd.concat([recent["winner_id"], recent["loser_id"]]).value_counts()
active = cnt[cnt >= 30].index
sk = model.player_skills().set_index("player_id").loc[active]
sk["name"] = names.loc[sk.index]
sk["total"] = sk["serve"] + sk["return"]
out["skill_map"] = sk[["name", "serve", "return", "total"]].sort_values("total", ascending=False).to_dict("records")

out["alpha"] = alpha
out["counts"] = {"matches_total": int(len(df)), "test_matches": int(test.sum()),
                 "share_with_stats": float(df["has_stats"].mean()),
                 "first_year": int(df["year"].min()), "players": int(len(model.ids))}
json.dump(out, open(f"{R}/poster_data.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ["comparison", "ablation", "segments", "uncertainty", "counts"]}, indent=1, default=float))
print([r["name"] for r in out["skill_map"][:12]])
