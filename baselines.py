"""Baseline models. Every function returns p_w: the pre-match probability that
the eventual winner wins, for every row, computed only from earlier matches.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


# ----------------------------------------------------------------------------- ranking
def ranking_baseline(df: pd.DataFrame, fit_mask: np.ndarray) -> np.ndarray:
    """Logistic regression on log-rank difference, fit on `fit_mask` rows.

    The model sees players in a random orientation so it cannot learn "the
    first player is the winner".
    """
    wr = df["winner_rank"].fillna(1500).clip(lower=1).to_numpy(float)
    lr = df["loser_rank"].fillna(1500).clip(lower=1).to_numpy(float)
    x_w = np.log(lr) - np.log(wr)  # positive when the winner is better ranked
    rng = np.random.default_rng(0)
    flip = rng.random(len(df)) < 0.5
    x = np.where(flip, -x_w, x_w)
    y = (~flip).astype(int)
    m = LogisticRegression().fit(x[fit_mask, None], y[fit_mask])
    return m.predict_proba(x_w[:, None])[:, 1]


# ----------------------------------------------------------------------------- Elo
def elo(df: pd.DataFrame, k_scale=250.0, k_offset=5.0, k_shape=0.4, surface_weight=0.0) -> np.ndarray:
    """Elo with FiveThirtyEight-style decaying k-factor.

    surface_weight > 0 blends an overall rating with a surface-only rating
    (0.5 = the common 50/50 'surface Elo').
    """
    R = defaultdict(lambda: 1500.0)
    N = defaultdict(int)
    RS = defaultdict(lambda: 1500.0)
    NS = defaultdict(int)
    out = np.empty(len(df))
    w_ids, l_ids, surf = df["winner_id"].to_numpy(), df["loser_id"].to_numpy(), df["surface"].to_numpy()
    for t in range(len(df)):
        w, l, s = w_ids[t], l_ids[t], surf[t]
        rw = (1 - surface_weight) * R[w] + surface_weight * RS[(w, s)]
        rl = (1 - surface_weight) * R[l] + surface_weight * RS[(l, s)]
        out[t] = 1 / (1 + 10 ** ((rl - rw) / 400))
        for table, n, kw, kl in ((R, N, w, l), (RS, NS, (w, s), (l, s))):
            e = 1 / (1 + 10 ** ((table[kl] - table[kw]) / 400))
            k_w = k_scale / (n[kw] + k_offset) ** k_shape
            k_l = k_scale / (n[kl] + k_offset) ** k_shape
            table[kw] += k_w * (1 - e)
            table[kl] -= k_l * (1 - e)
            n[kw] += 1
            n[kl] += 1
    return out


# ----------------------------------------------------------------------------- Glicko-2
_SCALE = 173.7178


def _g(phi):
    return 1 / math.sqrt(1 + 3 * phi * phi / math.pi**2)


def _new_sigma(sigma, phi, v, delta, tau, eps=1e-6):
    a = math.log(sigma * sigma)

    def f(x):
        ex = math.exp(x)
        return ex * (delta**2 - phi**2 - v - ex) / (2 * (phi**2 + v + ex) ** 2) - (x - a) / tau**2

    A = a
    if delta**2 > phi**2 + v:
        B = math.log(delta**2 - phi**2 - v)
    else:
        k = 1
        while f(a - k * tau) < 0:
            k += 1
        B = a - k * tau
    fA, fB = f(A), f(B)
    while abs(B - A) > eps:  # Illinois-variant regula falsi (Glickman 2012)
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB <= 0:
            A, fA = B, fB
        else:
            fA /= 2
        B, fB = C, fC
    return math.exp(A / 2)


def glicko2(df: pd.DataFrame, tau=0.5, sigma0=0.06, phi0=350 / _SCALE, period_days=7) -> np.ndarray:
    """Glicko-2, one match per update. Rating deviation grows with each
    rating period (week) a player is inactive: phi^2 += n_periods * sigma^2.
    """
    mu = defaultdict(float)
    phi = defaultdict(lambda: phi0)
    sig = defaultdict(lambda: sigma0)
    last = {}
    out = np.empty(len(df))
    w_ids, l_ids = df["winner_id"].to_numpy(), df["loser_id"].to_numpy()
    days = (df["date"] - df["date"].min()).dt.days.to_numpy()
    for t in range(len(df)):
        w, l, d = w_ids[t], l_ids[t], days[t]
        for p in (w, l):  # inflate deviation for inactivity
            if p in last:
                n = (d - last[p]) / period_days
                phi[p] = min(math.sqrt(phi[p] ** 2 + n * sig[p] ** 2), phi0)
        g = _g(math.sqrt(phi[w] ** 2 + phi[l] ** 2))
        out[t] = 1 / (1 + math.exp(-g * (mu[w] - mu[l])))
        new = {}
        for p, o, s in ((w, l, 1.0), (l, w, 0.0)):
            gj = _g(phi[o])
            e = 1 / (1 + math.exp(-gj * (mu[p] - mu[o])))
            v = 1 / (gj * gj * e * (1 - e))
            delta = v * gj * (s - e)
            sp = _new_sigma(sig[p], phi[p], v, delta, tau)
            phi_star = math.sqrt(phi[p] ** 2 + sp * sp)
            phi_new = 1 / math.sqrt(1 / phi_star**2 + 1 / v)
            mu_new = mu[p] + phi_new**2 * gj * (s - e)
            new[p] = (mu_new, phi_new, sp)
        for p, (m_, f_, s_) in new.items():
            mu[p], phi[p], sig[p] = m_, f_, s_
            last[p] = d
    return out
