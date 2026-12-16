"""Bayesian dynamic serve/return skill model, run as an online filter.

State per player (8 numbers, with a full 8x8 covariance):
    [serve, return, serve_hard, serve_clay, serve_grass, ret_hard, ret_clay, ret_grass]

Point-on-serve model for player i serving to j on surface c:
    logit p_ij = alpha + s_i + s_{i,c} - r_j - r_{j,c}

Observations: serve points won ~ Binomial(serve points played, p) for both
players (or, when serve stats are missing, just who won the match).

Dynamics: general skills follow a Gaussian random walk whose variance grows
with weeks since the player's last match; surface offsets drift more slowly.

Each match: (1) predict - widen both players' beliefs for elapsed time,
(2) record the pre-match predictive distribution of (eta_i, eta_j),
(3) update - Laplace approximation of the binomial likelihood in the 2-D eta
space, then an exact Kalman-style update of the 16-D joint state.
Correlations between different players are not tracked (as in TrueSkill/Glicko).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numba as nb
import numpy as np
import pandas as pd

from data import SURFACES
from markov import match_win

D = 8  # state size per player


@dataclass
class Params:
    alpha: float = 0.60          # tour-average logit of winning a serve point
    prior_mean: float = -0.10    # new players start a bit below the average
    prior_sd: float = 0.20       # prior sd of general serve / return skill
    surf_sd: float = 0.10        # prior sd of surface offsets
    drift_sd: float = 0.015      # weekly random-walk sd of general skills
    surf_drift_sd: float = 0.004 # weekly random-walk sd of surface offsets
    overdispersion: float = 2.0  # inflate point-likelihood noise (points are not iid)
    use_points: bool = True      # False = learn from match results only (ablation)
    use_surface: bool = True     # False = no surface offsets (ablation)
    dynamic: bool = True         # False = skills frozen over time (ablation)


@nb.njit(cache=True)
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@nb.njit(cache=True)
def _run(w_idx, l_idx, surf, weeks, has_stats, best5, ws_pts, ws_won, ls_pts, ls_won,
         n_players, alpha, prior_mean, prior_var, surf_var, q_g, q_s, kappa,
         use_points, use_surface, dynamic, slope3, slope5):
    T = len(w_idx)
    M = np.zeros((n_players, D))
    P = np.zeros((n_players, D, D))
    last = np.full(n_players, -1.0)
    for p in range(n_players):
        M[p, 0] = prior_mean
        M[p, 1] = prior_mean
        P[p, 0, 0] = prior_var
        P[p, 1, 1] = prior_var
        for k in range(2, D):
            P[p, k, k] = surf_var if use_surface else 1e-10
    cap = np.empty(D)
    cap[0] = prior_var
    cap[1] = prior_var
    for k in range(2, D):
        cap[k] = surf_var if use_surface else 1e-10

    mu_out = np.zeros((T, 2))     # pre-match mean of (eta_winner, eta_loser), incl. alpha
    cov_out = np.zeros((T, 2, 2))
    sd_out = np.zeros((T, 4))     # pre-match sd of serve/return for winner and loser
    post_out = np.zeros((T, 4))   # post-match mean serve, return (winner), serve, return (loser)
    post_var = np.zeros((T, 2))   # post-match variance of serve+return (winner, loser)
    q = np.array([q_g, q_g, q_s, q_s, q_s, q_s, q_s, q_s])
    if not use_surface:
        q[2:] = 0.0

    for t in range(T):
        a = w_idx[t]
        b = l_idx[t]
        c = surf[t]
        # ---- predict: inflate for time since last match
        for p in (a, b):
            if last[p] >= 0 and dynamic:
                dt = weeks[t] - last[p]
                for k in range(D):
                    P[p, k, k] = min(P[p, k, k] + q[k] * dt, max(cap[k], P[p, k, k]))
            last[p] = weeks[t]
        # ---- joint state z = [x_a, x_b]
        m = np.zeros(2 * D)
        S = np.zeros((2 * D, 2 * D))
        m[:D] = M[a]
        m[D:] = M[b]
        S[:D, :D] = P[a]
        S[D:, D:] = P[b]
        H = np.zeros((2, 2 * D))
        H[0, 0] = 1.0; H[0, D + 1] = -1.0          # a serving: s_a - r_b
        H[1, D + 0] = 1.0; H[1, 1] = -1.0          # b serving: s_b - r_a
        if use_surface:
            H[0, 2 + c] = 1.0; H[0, D + 5 + c] = -1.0
            H[1, D + 2 + c] = 1.0; H[1, 5 + c] = -1.0
        mu = H @ m + alpha
        SH = S @ H.T                # 16x2
        Seta = H @ SH               # 2x2
        mu_out[t] = mu
        cov_out[t] = Seta
        sd_out[t, 0] = np.sqrt(P[a, 0, 0]); sd_out[t, 1] = np.sqrt(P[a, 1, 1])
        sd_out[t, 2] = np.sqrt(P[b, 0, 0]); sd_out[t, 3] = np.sqrt(P[b, 1, 1])

        # ---- update
        if use_points and has_stats[t]:
            n = np.array([ws_pts[t], ls_pts[t]])
            y = np.array([ws_won[t], ls_won[t]])
            Sinv = np.linalg.inv(Seta)
            eta = mu.copy()
            for _ in range(20):  # Newton for the posterior mode of eta
                s = _sigmoid(eta)
                g = -(Sinv @ (eta - mu)) + (y - n * s) / kappa
                Hs = -Sinv.copy()
                Hs[0, 0] -= n[0] * s[0] * (1 - s[0]) / kappa
                Hs[1, 1] -= n[1] * s[1] * (1 - s[1]) / kappa
                step = np.linalg.solve(Hs, g)
                eta = eta - step
                if np.abs(step).max() < 1e-8:
                    break
            s = _sigmoid(eta)
            Wd = np.maximum(n * s * (1 - s) / kappa, 1e-9)
            ytil = eta + ((y - n * s) / kappa) / Wd
            R = np.diag(1.0 / Wd)
            innov = ytil - mu
        else:
            # match-result-only update: P(a beats b) ~ sigmoid(slope * (eta_a - eta_b))
            k = slope5 if best5[t] else slope3
            hvec = np.array([1.0, -1.0])
            v = hvec @ Seta @ hvec
            d0 = mu[0] - mu[1]
            d = d0
            for _ in range(20):
                s1 = _sigmoid(k * d)
                g1 = -(d - d0) / v + k * (1 - s1)
                h1 = -1.0 / v - max(k * k * s1 * (1 - s1), 1e-12)
                st = g1 / h1
                d = d - st
                if abs(st) < 1e-10:
                    break
            s1 = _sigmoid(k * d)
            w1 = max(k * k * s1 * (1 - s1), 1e-9)
            dtil = d + k * (1 - s1) / w1
            # 1-D pseudo-observation on (eta_a - eta_b)
            H1 = hvec @ H
            SH1 = S @ H1
            gain = SH1 / (H1 @ SH1 + 1.0 / w1)
            m = m + gain * (dtil - d0)
            S = S - np.outer(gain, SH1)
            M[a] = m[:D]; M[b] = m[D:]
            P[a] = S[:D, :D]; P[b] = S[D:, D:]
            post_out[t, 0] = M[a, 0]; post_out[t, 1] = M[a, 1]
            post_out[t, 2] = M[b, 0]; post_out[t, 3] = M[b, 1]
            post_var[t, 0] = P[a, 0, 0] + P[a, 1, 1] + 2 * P[a, 0, 1]
            post_var[t, 1] = P[b, 0, 0] + P[b, 1, 1] + 2 * P[b, 0, 1]
            continue
        K = SH @ np.linalg.inv(Seta + R)
        m = m + K @ innov
        S = S - K @ SH.T
        S = 0.5 * (S + S.T)
        M[a] = m[:D]; M[b] = m[D:]
        P[a] = S[:D, :D]; P[b] = S[D:, D:]
        post_out[t, 0] = M[a, 0]; post_out[t, 1] = M[a, 1]
        post_out[t, 2] = M[b, 0]; post_out[t, 3] = M[b, 1]
        post_var[t, 0] = P[a, 0, 0] + P[a, 1, 1] + 2 * P[a, 0, 1]
        post_var[t, 1] = P[b, 0, 0] + P[b, 1, 1] + 2 * P[b, 0, 1]
    return mu_out, cov_out, sd_out, M, P, post_out, post_var


def _match_slopes():
    """Slope k so that match_win ~ sigmoid(k * (eta_a - eta_b)) near average players."""
    e = np.linspace(-0.6, 0.6, 61)
    out = []
    for bo in (3, 5):
        p = match_win(_sig(0.6 + e / 2), _sig(0.6 - e / 2), bo)
        logit = np.log(p / (1 - p))
        out.append(float(np.polyfit(e, logit, 1)[0]))
    return out


def _sig(x):
    return 1 / (1 + np.exp(-x))


class BayesSkillModel:
    def __init__(self, params: Params | None = None):
        self.p = params or Params()

    def fit_predict(self, df: pd.DataFrame):
        """Run the filter over all matches in order. Stores pre-match predictive
        distributions; call predict_proba() to turn them into match probabilities."""
        p = self.p
        ids = pd.Index(pd.unique(pd.concat([df["winner_id"], df["loser_id"]])))
        self.ids = ids
        w_idx = ids.get_indexer(df["winner_id"]).astype(np.int64)
        l_idx = ids.get_indexer(df["loser_id"]).astype(np.int64)
        surf = df["surface"].map({s: i for i, s in enumerate(SURFACES)}).to_numpy(np.int64)
        weeks = ((df["date"] - df["date"].min()).dt.days / 7.0).to_numpy(float)
        slope3, slope5 = _match_slopes()
        f = lambda c: df[c].fillna(0).to_numpy(float)
        mu, cov, sd, M, P, post, post_var = _run(
            w_idx, l_idx, surf, weeks, df["has_stats"].to_numpy(bool), (df["best_of"] == 5).to_numpy(bool),
            f("w_sv_pts"), f("w_sv_won"), f("l_sv_pts"), f("l_sv_won"), len(ids),
            p.alpha, p.prior_mean, p.prior_sd**2, p.surf_sd**2, p.drift_sd**2, p.surf_drift_sd**2,
            p.overdispersion, p.use_points, p.use_surface, p.dynamic, slope3, slope5,
        )
        self.mu, self.cov, self.skill_sd, self.M, self.P = mu, cov, sd, M, P
        self.post, self.post_var = post, post_var
        self.best_of = df["best_of"].to_numpy()
        return self

    def predict_proba(self, mask=None, n_samples=0, seed=0, chunk=4000):
        """P(actual winner wins) for each match.

        n_samples = 0: plug in the posterior mean (fast, used for tuning).
        n_samples > 0: average over posterior samples of the two serve-point
        probabilities (the full Bayesian predictive probability).
        """
        idx = np.arange(len(self.mu)) if mask is None else np.flatnonzero(mask)
        out = np.empty(len(idx))
        rng = np.random.default_rng(seed)
        for s in range(0, len(idx), chunk):
            j = idx[s:s + chunk]
            mu, cov, bo = self.mu[j], self.cov[j], self.best_of[j]
            if n_samples == 0:
                out[s:s + chunk] = match_win(_sig(mu[:, 0]), _sig(mu[:, 1]), bo)
            else:
                L = np.linalg.cholesky(cov + 1e-12 * np.eye(2))
                z = rng.standard_normal((n_samples, len(j), 2))
                eta = mu[None] + np.einsum("tij,stj->sti", L, z)
                pw = match_win(_sig(eta[..., 0]), _sig(eta[..., 1]), bo[None, :])
                out[s:s + chunk] = pw.mean(axis=0)
        return out

    def interval(self, mask, n_samples=400, seed=0):
        """90% credible interval of the match probability for each match."""
        j = np.flatnonzero(mask)
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(self.cov[j] + 1e-12 * np.eye(2))
        z = rng.standard_normal((n_samples, len(j), 2))
        eta = self.mu[j][None] + np.einsum("tij,stj->sti", L, z)
        pw = match_win(_sig(eta[..., 0]), _sig(eta[..., 1]), self.best_of[j][None, :])
        return np.percentile(pw, 5, axis=0), np.percentile(pw, 95, axis=0)

    def player_skills(self):
        """Current posterior mean and sd of serve/return skill for every player."""
        return pd.DataFrame({
            "player_id": self.ids, "serve": self.M[:, 0], "return": self.M[:, 1],
            "serve_sd": np.sqrt(self.P[:, 0, 0]), "return_sd": np.sqrt(self.P[:, 1, 1]),
        })
