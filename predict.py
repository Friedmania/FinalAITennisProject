"""Predict upcoming matches with the Bayesian skill model.

Examples
--------
One match:
    python predict.py --data ../data --match "Sinner" "Alcaraz" --surface Hard --best-of 5

A list of upcoming matches (CSV with columns player1, player2, surface, best_of, and optionally date):
    python predict.py --data ../data --fixtures upcoming.csv --out predictions_upcoming.csv

Add results the database doesn't have yet (CSV, see new_results_example.csv):
    python predict.py --data ../data --results new_results.csv --match "Sinner" "Alcaraz" --surface Clay

The model replays every match in the database (plus any --results) in date order,
then forecasts each fixture from the players' current skill estimates. Uncertainty
grows with the weeks since each player last played, exactly as in training.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import fields

import numpy as np
import pandas as pd

from bayes_filter import D, BayesSkillModel, Params, _sig
from data import ROUND_ORDER, SURFACES, load
from markov import match_win

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- inputs
def load_params(path):
    if path and os.path.exists(path):
        raw = json.load(open(path))["params"]
        names = {f.name for f in fields(Params)}
        return Params(**{k: v for k, v in raw.items() if k in names})
    print(f"(no tuned parameters at {path}; using defaults. Run run.py first for best results.)")
    return Params()


class Names:
    """Map typed player names to player IDs (exact, then unique partial match)."""

    def __init__(self, df):
        both = pd.concat([
            df[["winner_id", "winner_name", "date"]].set_axis(["id", "name", "date"], axis=1),
            df[["loser_id", "loser_name", "date"]].set_axis(["id", "name", "date"], axis=1),
        ]).dropna(subset=["name"])
        last = both.sort_values("date").groupby("id").tail(1)
        self.table = last[["id", "name", "date"]].reset_index(drop=True)
        self.table["key"] = self.table["name"].str.lower().str.strip()

    def find(self, name, allow_new=False):
        key = name.lower().strip()
        t = self.table
        hit = t[t["key"] == key]
        if len(hit) == 0:
            hit = t[t["key"].str.contains(key, regex=False)]
        if len(hit) > 1:  # prefer players active most recently
            recent = hit[hit["date"] >= hit["date"].max() - pd.Timedelta(days=730)]
            hit = recent if len(recent) == 1 else hit
        if len(hit) == 1:
            return hit.iloc[0]["id"], hit.iloc[0]["name"]
        if len(hit) > 1:
            opts = ", ".join(hit.sort_values("date", ascending=False)["name"].head(8))
            raise SystemExit(f'"{name}" matches several players: {opts}. Type more of the name.')
        if allow_new:
            return f"new:{name.strip()}", name.strip()
        raise SystemExit(f'No player called "{name}" in the data. Check the spelling, or add their results with --results.')


def read_new_results(path, names: Names):
    """Simple results file -> rows in the cleaned-data format.

    Required columns: date, surface, best_of, winner, loser
    Optional: w_svpt, w_1stWon, w_2ndWon, l_svpt, l_1stWon, l_2ndWon  (serve stats)
    Players not in the database are added as new players.
    """
    r = pd.read_csv(path)
    need = {"date", "surface", "best_of", "winner", "loser"}
    missing = need - set(r.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns: {', '.join(sorted(missing))}")
    rows = []
    for k, x in r.iterrows():
        wid, wname = names.find(str(x["winner"]), allow_new=True)
        lid, lname = names.find(str(x["loser"]), allow_new=True)
        surface = str(x["surface"]).strip().title()
        if surface not in SURFACES:
            raise SystemExit(f"Row {k + 2}: surface must be Hard, Clay or Grass (got {x['surface']}).")
        row = dict(date=pd.to_datetime(x["date"]), tourney_date=pd.to_datetime(x["date"]), tourney_id=f"new{k}",
                   surface=surface, best_of=int(x["best_of"]), level="new", round="R32", round_idx=ROUND_ORDER["R32"],
                   match_num=k, winner_id=wid, loser_id=lid, winner_name=wname, loser_name=lname)
        stats = ["w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon"]
        if all(c in r.columns and pd.notna(x[c]) for c in stats):
            row.update(w_sv_pts=float(x["w_svpt"]), w_sv_won=float(x["w_1stWon"] + x["w_2ndWon"]),
                       l_sv_pts=float(x["l_svpt"]), l_sv_won=float(x["l_1stWon"] + x["l_2ndWon"]))
            row["has_stats"] = bool(row["w_sv_pts"] >= 20 and row["l_sv_pts"] >= 20)
        else:
            row.update(w_sv_pts=np.nan, w_sv_won=np.nan, l_sv_pts=np.nan, l_sv_won=np.nan, has_stats=False)
        row["year"] = row["date"].year
        row["split"] = "new"
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- forecast
def forecast(model: BayesSkillModel, df, a_id, b_id, surface, best_of, when, n_samples=4000, seed=0):
    """P(player a beats player b), with a 90% credible interval."""
    p = model.p
    ids = model.ids
    weeks_now = (when - df["date"].min()).days / 7.0
    last_date = pd.concat([df[["winner_id", "date"]].set_axis(["id", "date"], axis=1),
                           df[["loser_id", "date"]].set_axis(["id", "date"], axis=1)]).groupby("id")["date"].max()
    c = SURFACES.index(surface)
    q = np.array([p.drift_sd**2] * 2 + [p.surf_drift_sd**2 if p.use_surface else 0.0] * 6)
    cap = np.array([p.prior_sd**2] * 2 + [p.surf_sd**2 if p.use_surface else 1e-10] * 6)

    def state(pid):
        if pid not in ids:  # unseen player: the prior
            m = np.zeros(D); m[:2] = p.prior_mean
            return m, np.diag(cap), None
        i = ids.get_loc(pid)
        m, P = model.M[i].copy(), model.P[i].copy()
        last = last_date.get(pid)
        if p.dynamic and last is not None:
            dt = max(weeks_now - (last - df["date"].min()).days / 7.0, 0.0)
            for k in range(D):
                P[k, k] = min(P[k, k] + q[k] * dt, max(cap[k], P[k, k]))
        return m, P, last

    ma, Pa, la = state(a_id)
    mb, Pb, lb = state(b_id)
    m = np.concatenate([ma, mb])
    S = np.zeros((2 * D, 2 * D)); S[:D, :D] = Pa; S[D:, D:] = Pb
    H = np.zeros((2, 2 * D))
    H[0, 0] = 1; H[0, D + 1] = -1; H[1, D + 0] = 1; H[1, 1] = -1
    if p.use_surface:
        H[0, 2 + c] = 1; H[0, D + 5 + c] = -1; H[1, D + 2 + c] = 1; H[1, 5 + c] = -1
    mu = H @ m + p.alpha
    cov = H @ S @ H.T
    rng = np.random.default_rng(seed)
    eta = rng.multivariate_normal(mu, cov, size=n_samples)
    probs = match_win(_sig(eta[:, 0]), _sig(eta[:, 1]), best_of)
    return {
        "p": float(probs.mean()), "lo": float(np.percentile(probs, 5)), "hi": float(np.percentile(probs, 95)),
        "a_serve_pts": float(_sig(mu[0])), "b_serve_pts": float(_sig(mu[1])),
        "a_last": la, "b_last": lb,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with the yearly TennisMyLife CSVs")
    ap.add_argument("--params", default=os.path.join(HERE, "..", "results", "summary.json"),
                    help="tuned parameters written by run.py")
    ap.add_argument("--results", help="CSV of extra completed matches to learn from (see new_results_example.csv)")
    ap.add_argument("--match", nargs=2, metavar=("PLAYER1", "PLAYER2"), help="predict one match")
    ap.add_argument("--surface", default="Hard", choices=SURFACES)
    ap.add_argument("--best-of", type=int, default=3, choices=[3, 5])
    ap.add_argument("--date", help="match date (YYYY-MM-DD); default = the day after the last match in the data")
    ap.add_argument("--fixtures", help="CSV of upcoming matches: player1, player2, surface, best_of[, date]")
    ap.add_argument("--out", help="save fixture predictions to this CSV")
    args = ap.parse_args()
    if not args.match and not args.fixtures:
        ap.error("give --match PLAYER1 PLAYER2 or --fixtures FILE")

    df = load(args.data)
    names = Names(df)
    if args.results:
        new = read_new_results(args.results, names)
        df = pd.concat([df, new], ignore_index=True).sort_values(["date", "round_idx"], kind="mergesort").reset_index(drop=True)
        names = Names(df)
        print(f"Added {len(new)} new results from {args.results}.")
    last_day = df["date"].max()
    print(f"Learning from {len(df):,} matches up to {last_day:%Y-%m-%d} ...")
    model = BayesSkillModel(load_params(args.params)).fit_predict(df)

    if args.match:
        fx = pd.DataFrame([{"player1": args.match[0], "player2": args.match[1], "surface": args.surface,
                            "best_of": args.best_of, "date": args.date}])
    else:
        fx = pd.read_csv(args.fixtures)
        if "date" not in fx:
            fx["date"] = None
    rows = []
    for _, x in fx.iterrows():
        a_id, a_name = names.find(str(x["player1"]))
        b_id, b_name = names.find(str(x["player2"]))
        surface = str(x["surface"]).strip().title()
        when = pd.to_datetime(x["date"]) if isinstance(x["date"], str) and x["date"] else last_day + pd.Timedelta(days=1)
        if when <= last_day:
            print(f"\n(Warning: {when:%Y-%m-%d} is not after the last match in the data, {last_day:%Y-%m-%d}. "
                  "The model has already seen results from after that date, so this is not a true forecast.)")
        f = forecast(model, df, a_id, b_id, surface, int(x["best_of"]), when)
        fav, pf = (a_name, f["p"]) if f["p"] >= 0.5 else (b_name, 1 - f["p"])
        rows.append({"player1": a_name, "player2": b_name, "surface": surface, "best_of": int(x["best_of"]),
                     "date": when.date(), "p_player1": round(f["p"], 3), "p_player1_90lo": round(f["lo"], 3),
                     "p_player1_90hi": round(f["hi"], 3), "favorite": fav, "p_favorite": round(pf, 3)})
        print(f"\n{a_name} vs {b_name}  ({surface}, best of {int(x['best_of'])}, {when:%Y-%m-%d})")
        print(f"  P({a_name} wins) = {f['p']:.1%}   90% interval {f['lo']:.1%} to {f['hi']:.1%}")
        print(f"  Expected serve points won: {a_name} {f['a_serve_pts']:.1%}, {b_name} {f['b_serve_pts']:.1%}")
        for nm, last in ((a_name, f["a_last"]), (b_name, f["b_last"])):
            if last is None:
                print(f"  Note: {nm} has no matches in the data, so the model uses its new-player prior.")
            elif (when - last).days > 120:
                print(f"  Note: {nm} last played {last:%Y-%m-%d}; the model is less sure about them.")
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\nSaved {len(rows)} predictions to {args.out}")


if __name__ == "__main__":
    main()
