"""Run the full comparison.

    python run.py --data path/to/csv_folder     # real data
    python run.py --sim                          # simulated data (pipeline test)

Steps: load data -> baselines -> tune the Bayesian filter's hyperparameters
on the tune seasons (2022-23) -> score everything on the test seasons
(2024-25) -> ablations -> write results/ (CSV + JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from baselines import elo, glicko2, ranking_baseline
from bayes_filter import BayesSkillModel, Params
from metrics import bootstrap_diff, log_loss, summary

TUNED = ["prior_mean", "prior_sd", "surf_sd", "drift_sd", "surf_drift_sd", "overdispersion"]


def tune_params(df, base: Params, mask, max_iter=60):
    """Minimise plug-in log loss on the tune seasons over the filter's hyperparameters."""
    log_keys = [k for k in TUNED if k != "prior_mean"]

    def unpack(x):
        kw = {"prior_mean": x[0]}
        kw.update({k: float(np.exp(v)) for k, v in zip(log_keys, x[1:])})
        kw["overdispersion"] = max(kw["overdispersion"], 1.0)
        return replace(base, **kw)

    def loss(x):
        try:
            p = BayesSkillModel(unpack(x)).fit_predict(df).predict_proba(mask)
            v = log_loss(p)
            return v if np.isfinite(v) else 10.0
        except (ZeroDivisionError, np.linalg.LinAlgError, FloatingPointError):
            return 10.0

    x0 = np.array([base.prior_mean] + [np.log(getattr(base, k)) for k in log_keys])
    res = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": max_iter, "xatol": 1e-3, "fatol": 1e-5})
    return unpack(res.x), float(res.fun)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--tune-iters", type=int, default=60)
    ap.add_argument("--samples", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.sim:
        df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "..", "data_sim.pkl"))
    else:
        from data import load
        df = load(args.data)
    train = (df["split"] == "train").to_numpy()
    tune = (df["split"] == "tune").to_numpy()
    test = (df["split"] == "test").to_numpy()
    print(f"{len(df)} matches; train {train.sum()}, tune {tune.sum()}, test {test.sum()}; "
          f"with serve stats {df['has_stats'].mean():.1%}")

    # alpha = tour-average log-odds of winning a serve point, from training years only
    tr = df[train & df["has_stats"].to_numpy()]
    rate = (tr["w_sv_won"].sum() + tr["l_sv_won"].sum()) / (tr["w_sv_pts"].sum() + tr["l_sv_pts"].sum())
    base = Params(alpha=float(np.log(rate / (1 - rate))))

    preds = {}
    t = time.time()
    preds["ATP ranking"] = ranking_baseline(df, train)
    preds["Elo"] = elo(df)
    preds["Surface Elo"] = elo(df, surface_weight=0.5)
    preds["Glicko-2"] = glicko2(df)
    print(f"baselines done in {time.time() - t:.0f}s")

    t = time.time()
    best, tune_loss = tune_params(df, base, tune, args.tune_iters)
    print(f"tuned in {time.time() - t:.0f}s; tune log loss {tune_loss:.4f}; params {asdict(best)}")
    model = BayesSkillModel(best).fit_predict(df)
    preds["Bayesian (plug-in mean)"] = model.predict_proba()
    preds["Bayesian (full posterior)"] = model.predict_proba(n_samples=args.samples)

    # Ablations: switch one component off, then re-tune the remaining
    # hyperparameters so each variant gets a fair chance.
    ablations = {
        "Ablation: no surface offsets": replace(best, use_surface=False),
        "Ablation: static skills (no drift)": replace(best, dynamic=False),
        "Ablation: match results only (no serve points)": replace(best, use_points=False, prior_sd=0.5, drift_sd=0.01),
    }
    ablation_params = {}
    for name, prm in ablations.items():
        prm, _ = tune_params(df, prm, tune, max(args.tune_iters // 2, 10))
        ablation_params[name] = asdict(prm)
        preds[name] = BayesSkillModel(prm).fit_predict(df).predict_proba(n_samples=args.samples)

    rows = []
    for name, p in preds.items():
        for split, m in (("tune", tune), ("test", test)):
            rows.append({"model": name, "split": split, **summary(p[m])})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    json_default = lambda o: float(o)

    ref = preds["Bayesian (full posterior)"][test]
    sig = {}
    for name, p in preds.items():
        if name != "Bayesian (full posterior)":
            sig[name] = dict(zip(["mean_diff", "ci_low", "ci_high"], bootstrap_diff(ref, p[test])))
    json.dump({"params": asdict(best), "ablation_params": ablation_params, "alpha_rate": rate,
               "log_loss_diff_vs_bayesian (negative = Bayesian better)": sig},
              open(os.path.join(args.out, "summary.json"), "w"), indent=2, default=json_default)

    pd.DataFrame({k: v for k, v in preds.items()}).assign(split=df["split"].to_numpy()).to_csv(
        os.path.join(args.out, "predictions.csv"), index=False)

    pd.set_option("display.width", 160)
    print(res[res.split == "test"].drop(columns="split").round(4).to_string(index=False))
    print("\nLog-loss difference, Bayesian minus model (95% bootstrap CI; negative = Bayesian better):")
    for k, v in sig.items():
        print(f"  {k:48s} {v['mean_diff']:+.4f}  [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
