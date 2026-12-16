"""Load and clean ATP match data (TennisMyLife / Sackmann column format).

Each row of the cleaned frame is one completed match, sorted in the order the
matches were played. Columns used downstream:

    date          approximate match date (tourney start + round offset)
    surface       Hard / Clay / Grass (Carpet folded into Hard)
    best_of       3 or 5
    level         tournament level code (G, M, A, F, D, ...)
    round         R128 ... F
    winner_id, loser_id, winner_rank, loser_rank, winner_rank_points, ...
    w_sv_pts, w_sv_won, l_sv_pts, l_sv_won   serve points played / won
    has_stats     True when serve-point counts are present and sane
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROUND_ORDER = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3,
    "R128": 4, "R64": 5, "R32": 6, "R16": 7, "QF": 8, "SF": 9, "F": 10,
    "RR": 8, "BR": 10, "ER": 4,
}

SURFACES = ["Hard", "Clay", "Grass"]

# Train / tune / test split (chronological; no future information leaks back).
SPLITS = {
    "warmup": (1991, 2004),   # used only to warm up ratings, never scored
    "train": (2005, 2021),
    "tune": (2022, 2023),
    "test": (2024, 2025),
}


def _read_all(data_dir: str) -> pd.DataFrame:
    """Read every yearly ATP tour-level CSV in data_dir.

    Accepts TennisMyLife names (``2024.csv``) and Sackmann names
    (``atp_matches_2024.csv``). Challenger, qualifying, WTA and ongoing files
    are skipped.
    """
    files = []
    for path in glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True):
        name = os.path.basename(path).lower()
        stem = name.replace("atp_matches_", "").replace(".csv", "")
        if stem.isdigit() and len(stem) == 4:
            files.append((int(stem), path))
    if not files:
        raise FileNotFoundError(f"No yearly ATP CSVs found in {data_dir}")
    frames = [pd.read_csv(p, low_memory=False) for _, p in sorted(files)]
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["tourney_date", "winner_id", "loser_id"])

    # Drop walkovers, retirements and defaults: they say little about skill.
    score = df.get("score", pd.Series("", index=df.index)).astype(str)
    bad = score.str.contains("W/O|RET|DEF|Def|Walkover|ABN|unfinished", case=False, regex=True)
    df = df[~bad]

    # Davis Cup / team events have odd formats; keep tour-level individual events.
    if "tourney_level" in df:
        df = df[df["tourney_level"].astype(str).isin(["G", "M", "A", "F", "O", "250", "500"])]

    df["surface"] = df["surface"].replace({"Carpet": "Hard"})
    df = df[df["surface"].isin(SURFACES)]
    df["best_of"] = pd.to_numeric(df["best_of"], errors="coerce").fillna(3).astype(int)
    df["level"] = df["tourney_level"].astype(str)

    df["round_idx"] = df["round"].map(ROUND_ORDER).fillna(4).astype(int)
    # Older files give every match the tournament's start date; newer ones (e.g. 2026)
    # give each match its own date. Only add a round offset in the first case.
    per_match = df.groupby("tourney_id")["tourney_date"].transform("nunique") > 1
    offset = pd.to_timedelta(df["round_idx"] - 4, unit="D").clip(lower=pd.Timedelta(0))
    df["date"] = df["tourney_date"] + offset.where(~per_match, pd.Timedelta(0))
    df["year"] = df["tourney_date"].dt.year

    # Serve points won = first-serve points won + second-serve points won.
    for side in ("w", "l"):
        pts = pd.to_numeric(df.get(f"{side}_svpt"), errors="coerce")
        won = pd.to_numeric(df.get(f"{side}_1stWon"), errors="coerce") + pd.to_numeric(df.get(f"{side}_2ndWon"), errors="coerce")
        df[f"{side}_sv_pts"] = pts
        df[f"{side}_sv_won"] = won
    ok = (
        df[["w_sv_pts", "w_sv_won", "l_sv_pts", "l_sv_won"]].notna().all(axis=1)
        & (df["w_sv_pts"] >= 20) & (df["l_sv_pts"] >= 20)
        & (df["w_sv_won"] <= df["w_sv_pts"]) & (df["l_sv_won"] <= df["l_sv_pts"])
    )
    df["has_stats"] = ok

    for c in ("winner_rank", "loser_rank", "winner_rank_points", "loser_rank_points"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["winner_id"] = df["winner_id"].astype(str)
    df["loser_id"] = df["loser_id"].astype(str)

    df = df.sort_values(["date", "tourney_date", "tourney_id", "round_idx", "match_num"], kind="mergesort")
    return df.reset_index(drop=True)


def load(data_dir: str, first_year: int = 1991, last_year: int = 2100) -> pd.DataFrame:
    df = clean(_read_all(data_dir))
    df = df[(df["year"] >= first_year) & (df["year"] <= last_year)]
    df = df.reset_index(drop=True)
    df["split"] = "none"
    for name, (a, b) in SPLITS.items():
        df.loc[df["year"].between(a, b), "split"] = name
    return df


if __name__ == "__main__":
    import sys

    d = load(sys.argv[1] if len(sys.argv) > 1 else "data")
    print(d.groupby("split").size())
    print("share with serve stats:", round(d["has_stats"].mean(), 3))
