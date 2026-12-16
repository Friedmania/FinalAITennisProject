"""Point -> game -> set -> match probabilities (Barnett & Clarke, 2005).

All functions are vectorised over numpy arrays, so thousands of matches (or
thousands of posterior samples) are evaluated at once.

    pa = P(player A wins a point on A's serve)
    pb = P(player B wins a point on B's serve)

Assumes points are independent and identically distributed within a match.
"""
from __future__ import annotations

import numpy as np


def game_win(p):
    """P(server wins a standard game) given point-on-serve probability p."""
    p = np.asarray(p, dtype=float)
    q = 1.0 - p
    deuce = p**2 / (p**2 + q**2)  # P(win from deuce)
    return p**4 * (1 + 4 * q + 10 * q**2) + 20 * p**3 * q**3 * deuce


def tiebreak_win(pa, pb):
    """P(A wins a 7-point tiebreak) where A serves the first point.

    Serve order in a tiebreak: A, B, B, A, A, B, B, ...  Solved by DP over the
    score up to 6-6, then the two-point-lead phase in closed form.
    """
    pa = np.asarray(pa, dtype=float)
    pb = np.asarray(pb, dtype=float)

    def a_serves(k):  # k = points already played
        return ((k + 1) // 2) % 2 == 0

    # P[a][b] = probability of reaching score a-b (a,b <= 6, not yet decided)
    P = {(0, 0): np.ones_like(pa)}
    win = np.zeros_like(pa)
    for total in range(0, 13):
        for a in range(0, min(total, 6) + 1):
            b = total - a
            if b > 6 or (a, b) not in P:
                continue
            prob = P.pop((a, b))
            if a == 6 and b == 6:
                P[(6, 6)] = prob
                continue
            pt = pa if a_serves(total) else 1 - pb  # P(A wins this point)
            for na, nb, w in ((a + 1, b, pt), (a, b + 1, 1 - pt)):
                if na == 7:
                    win = win + prob * w
                elif nb == 7:
                    pass
                else:
                    P[(na, nb)] = P.get((na, nb), 0) + prob * w
    # From 6-6 (12 points played): each pair of points has one serve each
    # (points 13,14 are served by B,A ... order within the pair does not matter).
    x = pa * (1 - pb)          # A wins both points of the pair
    y = (1 - pa) * pb          # B wins both
    from66 = x / (x + y)
    return win + P[(6, 6)] * from66


def set_win(pa, pb, a_serves_first=True):
    """P(A wins a set with a tiebreak at 6-6)."""
    pa = np.asarray(pa, dtype=float)
    pb = np.asarray(pb, dtype=float)
    ga = game_win(pa)            # A holds serve
    gb = 1 - game_win(pb)        # A breaks B
    P = {(0, 0): np.ones_like(pa)}
    win = np.zeros_like(pa)
    for total in range(0, 13):
        for a in range(0, min(total, 7) + 1):
            b = total - a
            if (a, b) not in P:
                continue
            prob = P.pop((a, b))
            if a == 6 and b == 6:
                tb_first_a = (total % 2 == 0) == a_serves_first
                t = tiebreak_win(pa, pb) if tb_first_a else 1 - tiebreak_win(pb, pa)
                win = win + prob * t
                continue
            a_srv = (total % 2 == 0) == a_serves_first
            g = ga if a_srv else gb
            for na, nb, w in ((a + 1, b, g), (a, b + 1, 1 - g)):
                if (na >= 6 and na - nb >= 2) or na == 7:
                    win = win + prob * w
                elif (nb >= 6 and nb - na >= 2) or nb == 7:
                    pass
                else:
                    P[(na, nb)] = P.get((na, nb), 0) + prob * w
    return win


def match_win(pa, pb, best_of=3):
    """P(A wins the match). Sets are treated as independent, each averaged
    over who serves first (an approximation that matters very little)."""
    pa = np.asarray(pa, dtype=float)
    pb = np.asarray(pb, dtype=float)
    s = 0.5 * (set_win(pa, pb, True) + set_win(pa, pb, False))
    best_of = np.broadcast_to(np.asarray(best_of), s.shape)
    m3 = s**2 * (3 - 2 * s)
    m5 = s**3 * (10 - 15 * s + 6 * s**2)
    return np.where(best_of == 5, m5, m3)


def expected_sets(pa, pb, best_of=3):
    """Distribution of the number of sets played (for the bonus analysis)."""
    s = 0.5 * (set_win(pa, pb, True) + set_win(pa, pb, False))
    t = 1 - s
    if best_of == 3:
        return {2: s**2 + t**2, 3: 2 * s * t}
    return {3: s**3 + t**3, 4: 3 * s * t * (s**2 + t**2), 5: 6 * s**2 * t**2}
