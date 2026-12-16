"""Synthetic ATP-like data with known true skills, for testing the pipeline.

Players have serve and return skills that drift as weekly Gaussian random
walks, plus fixed surface offsets. Matches are played point by point, so the
serve-point counts and winners follow exactly the model the Bayesian filter
assumes. Output uses the same columns as the real data after data.clean().
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import ROUND_ORDER, SPLITS, SURFACES


def _play_game(rng, p):
    a = b = 0
    while True:
        if rng.random() < p:
            a += 1
        else:
            b += 1
        if a >= 4 and a - b >= 2:
            return True, a + b, a
        if b >= 4 and b - a >= 2:
            return False, a + b, a


def play_match(rng, pa, pb, best_of):
    """Simulate a match point by point. Returns (a_won, a_pts, a_won_pts, b_pts, b_won_pts, sets)."""
    need = best_of // 2 + 1
    sa = sb = 0
    a_srv_first = rng.random() < 0.5
    stats = np.zeros(4, dtype=int)  # a_pts, a_won, b_pts, b_won
    while sa < need and sb < need:
        ga = gb = 0
        g = 0
        while True:
            a_srv = (g % 2 == 0) == a_srv_first
            if ga == 6 and gb == 6:
                ta = tb = 0
                k = 0
                while not ((ta >= 7 or tb >= 7) and abs(ta - tb) >= 2):
                    a_s = (((k + 1) // 2) % 2 == 0) == a_srv
                    if a_s:
                        w = rng.random() < pa
                        stats[0] += 1; stats[1] += w
                    else:
                        w = not (rng.random() < pb)
                        stats[2] += 1; stats[3] += (not w)
                    ta += w; tb += (not w); k += 1
                a_set = ta > tb
                break
            if a_srv:
                won, n, srv_won = _play_game(rng, pa)
                stats[0] += n; stats[1] += srv_won
            else:
                won_b, n, srv_won = _play_game(rng, pb)
                won = not won_b
                stats[2] += n; stats[3] += srv_won
            ga += won; gb += (not won); g += 1
            if (ga >= 6 and ga - gb >= 2) or ga == 7:
                a_set = True; break
            if (gb >= 6 and gb - ga >= 2) or gb == 7:
                a_set = False; break
        a_srv_first = not a_srv_first if g % 2 == 1 else a_srv_first
        sa += a_set; sb += (not a_set)
    return sa > sb, stats[0], stats[1], stats[2], stats[3], sa + sb


def simulate(n_players=300, first_year=1991, last_year=2025, matches_per_week=55, seed=0,
             drift=0.008, surf_sd=0.07, alpha=0.6):
    rng = np.random.default_rng(seed)
    serve = rng.normal(0, 0.13, n_players)
    ret = rng.normal(0, 0.13, n_players)
    surf_s = rng.normal(0, surf_sd, (n_players, 3))
    surf_r = rng.normal(0, surf_sd, (n_players, 3))
    weeks = pd.date_range(f"{first_year}-01-07", f"{last_year}-11-30", freq="7D")
    rows = []
    rounds = ["R64", "R32", "R16", "QF", "SF", "F"]
    for wk_i, wk in enumerate(weeks):
        serve += rng.normal(0, drift, n_players)
        ret += rng.normal(0, drift, n_players)
        # a few players retire / new ones arrive each year
        if wk_i % 52 == 0 and wk_i > 0:
            new = rng.choice(n_players, 12, replace=False)
            serve[new] = rng.normal(-0.08, 0.1, 12); ret[new] = rng.normal(-0.08, 0.1, 12)
            surf_s[new] = rng.normal(0, surf_sd, (12, 3)); surf_r[new] = rng.normal(0, surf_sd, (12, 3))
        surface_i = rng.choice(3, p=[0.55, 0.32, 0.13])
        best_of = 5 if rng.random() < 0.12 else 3
        level = "G" if best_of == 5 else rng.choice(["M", "A"], p=[0.3, 0.7])
        strength = serve + ret
        rank = np.argsort(np.argsort(-(strength + rng.normal(0, 0.12, n_players)))) + 1
        for m in range(matches_per_week):
            i, j = rng.choice(n_players, 2, replace=False, p=None)
            pa = 1 / (1 + np.exp(-(alpha + serve[i] + surf_s[i, surface_i] - ret[j] - surf_r[j, surface_i])))
            pb = 1 / (1 + np.exp(-(alpha + serve[j] + surf_s[j, surface_i] - ret[i] - surf_r[i, surface_i])))
            a_won, ap, aw, bp, bw, sets = play_match(rng, pa, pb, best_of)
            w, l = (i, j) if a_won else (j, i)
            wp, ww, lp, lw = (ap, aw, bp, bw) if a_won else (bp, bw, ap, aw)
            rnd = rounds[min(m * len(rounds) // matches_per_week, 5)]
            rows.append(dict(
                tourney_date=wk, date=wk + pd.Timedelta(days=ROUND_ORDER[rnd] - 4), tourney_id=f"T{wk_i}",
                surface=SURFACES[surface_i], best_of=best_of, level=level, round=rnd,
                round_idx=ROUND_ORDER[rnd], match_num=m,
                winner_id=str(w), loser_id=str(l), winner_rank=rank[w], loser_rank=rank[l],
                w_sv_pts=wp, w_sv_won=ww, l_sv_pts=lp, l_sv_won=lw, has_stats=True,
                sets=sets, true_p_winner=None,
            ))
    df = pd.DataFrame(rows)
    df["year"] = df["tourney_date"].dt.year
    df["split"] = "none"
    for name, (a, b) in SPLITS.items():
        df.loc[df["year"].between(a, b), "split"] = name
    return df.sort_values(["date", "round_idx", "match_num"], kind="mergesort").reset_index(drop=True)


if __name__ == "__main__":
    import time

    t = time.time()
    d = simulate()
    print(len(d), "matches in", round(time.time() - t, 1), "s")
    print(d.groupby("split").size())
    d.to_pickle("/home/claude/tennis_project/data_sim.pkl")
