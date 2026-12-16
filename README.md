# Tennis match prediction with a Bayesian dynamic skill model

CS 5100 final project, Alex Friedman.

## Setup (once)

1. Install Python 3.10 or newer.
2. Unzip this project, open a terminal in the `tennis_project` folder, and install the packages:

```
pip install numpy pandas scipy scikit-learn numba matplotlib
```

3. Put the TennisMyLife CSVs in a folder, e.g. `tennis_project/data/` (unzip the "Download All" file there). Only the yearly ATP files (`1991.csv` ... `2026.csv`) are used; Challenger, WTA and "ongoing" files are ignored.

## 1. Reproduce the results (tuning + evaluation)

```
cd src
python run.py --data ../data --out ../results
```

Takes a few minutes. Writes `results/metrics.csv`, `results/summary.json` (the tuned settings, which `predict.py` uses) and `results/predictions.csv`. To redraw the charts: `python analysis.py` then `python plots.py` (`analysis.py` expects the data in `/home/claude/tml_data`; change the path on its `load(...)` line).

## 2. Predict upcoming matches

One match:

```
python predict.py --data ../data --match "Sinner" "Alcaraz" --surface Hard --best-of 5 --date 2027-01-25
```

Many matches at once: make a CSV like `upcoming_example.csv` (columns `player1, player2, surface, best_of, date`) and run:

```
python predict.py --data ../data --fixtures ../upcoming_example.csv --out ../my_predictions.csv
```

Names can be partial (`"de Minaur"`, `"Fritz"`); if a name matches several players, the script lists them. Surface is `Hard`, `Clay` or `Grass`. The output gives each player's win chance with a 90% interval, and flags players who haven't played for a while (the model is less sure about them).

## 3. Feed it new results

Two ways:

- **Easiest:** download the latest files from TennisMyLife again and replace the old ones in `data/`. Everything picks them up automatically, including new years.
- **By hand:** list extra finished matches in a CSV like `new_results_example.csv` and add `--results`:

```
python predict.py --data ../data --results ../my_new_results.csv --match "Sinner" "Alcaraz" --surface Clay
```

Columns: `date, surface, best_of, winner, loser`, plus optional serve stats `w_svpt, w_1stWon, w_2ndWon, l_svpt, l_1stWon, l_2ndWon` (serve points played, first-serve points won, second-serve points won, for winner `w_` and loser `l_`). With serve stats the model learns more from each match; without them it learns from the result only. Unknown players are added as new players.

The model never needs retraining for new matches: it simply replays all results in date order and updates every player's skill. Re-run `run.py` only if you want to re-tune its settings (e.g. once a year).

## Files

| File | What it does |
| --- | --- |
| `src/data.py` | Loads TennisMyLife / Sackmann-format CSVs; drops walkovers and retirements; computes serve points played/won; orders matches by date and round; makes the splits (warm-up 1991–2004, train 2005–21, tune 2022–23, test 2024–25) |
| `src/markov.py` | Point → game → tiebreak → set → match probabilities (Barnett & Clarke), vectorised. Checked against point-by-point simulation |
| `src/bayes_filter.py` | **Main model.** Serve and return skills plus surface offsets per player; Gaussian random-walk drift scaled by weeks inactive; Laplace/Kalman update from binomial serve-point counts (or match result when stats are missing); predictions averaged over posterior samples |
| `src/baselines.py` | ATP-ranking logistic regression, Elo, surface Elo, Glicko-2 (written from scratch) |
| `src/metrics.py` | Accuracy, log loss, Brier score, expected calibration error, paired bootstrap CIs |
| `src/simulate.py` | Synthetic tour with known drifting skills, played point by point, for testing |
| `src/predict.py` | Forecasts upcoming matches from current skills; can add new results (`--results`) |
| `src/run.py` | Tunes the filter's hyperparameters on 2022–23 (Nelder–Mead on log loss), scores all models on 2024–25, runs ablations (each re-tuned) |

## Status

- [x] Step 1: data pipeline (TennisMyLife data, 1991–2025; 98% of matches have serve stats)
- [x] Step 2: baselines
- [x] Step 3: Bayesian filter + Markov chain conversion + tuning + ablations
- [ ] Step 4: second-stage learned model (logistic regression / XGBoost on posterior skills + form, fatigue, H2H)
- [ ] Step 5: analysis (reliability diagrams, splits by surface/level/format, uncertainty vs error, sensitivity, skill trajectories, sets prediction, odds comparison)

## Real ATP results (test seasons 2024–25, 5,270 matches)

| Model | Accuracy | Log loss | Brier | ECE |
| --- | --- | --- | --- | --- |
| ATP ranking | 0.641 | 0.635 | 0.222 | 0.027 |
| Elo | 0.645 | 0.632 | 0.220 | 0.058 |
| Surface Elo | 0.645 | 0.629 | 0.219 | 0.053 |
| Glicko-2 | 0.645 | 0.631 | 0.220 | 0.047 |
| **Bayesian (full posterior)** | **0.654** | **0.618** | **0.215** | 0.038 |
| Bayesian, no surface offsets | 0.648 | 0.622 | 0.217 | 0.041 |
| Bayesian, match results only | 0.646 | 0.622 | 0.217 | 0.015 |
| Bayesian, static skills | 0.625 | 0.639 | 0.224 | 0.020 |

Log-loss improvement of the Bayesian model, with 95% paired bootstrap CIs: vs ATP ranking 0.017 [0.008, 0.026], vs Elo 0.015 [0.008, 0.022], vs surface Elo 0.011 [0.005, 0.017], vs Glicko-2 0.014 [0.006, 0.021]. All four are significant. Removing surface offsets or skill drift makes it significantly worse; using serve points instead of match results helps by 0.005, but that CI just crosses zero ([-0.001, 0.011]).

Current top players by learned skill (serve + return): Sinner, Alcaraz, Djokovic, de Minaur, Zverev, Fritz.

## Simulated-data results (test seasons, 5,500 matches)

| Model | Accuracy | Log loss | Brier | ECE |
| --- | --- | --- | --- | --- |
| ATP ranking | 0.762 | 0.502 | 0.166 | 0.031 |
| Elo | 0.763 | 0.484 | 0.160 | 0.015 |
| Surface Elo | 0.761 | 0.484 | 0.160 | 0.018 |
| Glicko-2 | 0.771 | 0.466 | 0.154 | 0.014 |
| **Bayesian (full posterior)** | **0.781** | **0.441** | **0.145** | **0.010** |
| Bayesian, no surface offsets | 0.778 | 0.453 | 0.149 | 0.010 |
| Bayesian, match results only | 0.778 | 0.457 | 0.151 | 0.017 |
| Bayesian, static skills | 0.673 | 0.627 | 0.213 | 0.051 |

The simulation follows the model's own assumptions, so these numbers show the code works, not how it will do on real tennis. Real ATP matches are harder to predict (top models get about 65–70% accuracy).
