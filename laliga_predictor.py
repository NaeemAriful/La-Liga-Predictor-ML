"""La Liga match predictor.

Predicts Home win / Draw / Away win for La Liga matches from:
  * Elo ratings (team strength, updated after every match)
  * recent form (exponentially weighted averages of goals, shots, ...)

Run `python laliga_predictor.py` to train, evaluate on the 2024-25 and
2025-26 seasons and print a results table that compares the model with
simple baselines and with the bookmakers.

The functions here are also used by the Streamlit app (app.py).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"

# Outcomes are always from the home team's point of view.
CLASSES = ["H", "D", "A"]  # home win, draw, away win

# Elo settings
ELO_START = 1500       # rating of a team the first time we see it
ELO_K = 20             # how fast ratings move after each match
ELO_HOME_ADV = 60      # home advantage, in Elo points
ELO_SEASON_KEEP = 0.8  # each summer ratings move 20% back towards 1500

# Recent-form statistics (one value per team per match)
FORM_STATS = ["GoalsFor", "GoalsAgainst", "Shots", "ShotsOnTarget", "Corners"]
FORM_SPAN = 5  # EWMA span: the last ~5 matches matter most

# Shots and corners are only in the data from 2005-06, so earlier seasons
# are used to "warm up" the Elo ratings but are not used for training.
FIRST_TRAIN_SEASON = 2005
CHOSEN_MODEL = "Logistic regression"  # won on the 2023-24 validation season
TEST_START = "2024-08-01"         # test = 2024-25 and 2025-26
VALID_START = "2023-08-01"        # validation season (model choice) = 2023-24

FEATURES = (
    ["elo_diff"]
    + [f"home_{s}" for s in FORM_STATS]
    + [f"away_{s}" for s in FORM_STATS]
)


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load_matches(data_dir=DATA_DIR):
    """Read every season CSV and return one clean row per match, sorted by date."""
    keep = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
            "HS", "AS", "HST", "AST", "HC", "AC", "AvgH", "AvgD", "AvgA"]
    frames = []
    for path in sorted(Path(data_dir).glob("*.csv")):
        df = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
        frames.append(df.reindex(columns=keep))  # missing columns become NaN
    matches = pd.concat(frames, ignore_index=True)

    matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, format="mixed")
    matches = matches.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    matches = matches.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"])
    matches = matches.sort_values("Date", kind="stable").reset_index(drop=True)

    # A season starts in August: Jan-Jul 2021 belongs to the 2020-21 season.
    matches["Season"] = np.where(matches["Date"].dt.month >= 8,
                                 matches["Date"].dt.year,
                                 matches["Date"].dt.year - 1)
    return matches


# ---------------------------------------------------------------------------
# 2. Elo ratings
# ---------------------------------------------------------------------------
def add_elo(matches):
    """Add each team's Elo rating *before* the match (so no future information).

    Returns the matches with Home_Elo / Away_Elo columns and the final ratings
    (after the last match), which are used for predicting upcoming games.
    """
    ratings = {}
    home_elos, away_elos = [], []
    season = None

    for row in matches.itertuples(index=False):
        if row.Season != season:  # new season: pull everyone back towards average
            ratings = {t: ELO_START + ELO_SEASON_KEEP * (r - ELO_START)
                       for t, r in ratings.items()}
            season = row.Season

        h = ratings.setdefault(row.HomeTeam, ELO_START)
        a = ratings.setdefault(row.AwayTeam, ELO_START)
        home_elos.append(h)
        away_elos.append(a)

        expected_home = 1 / (1 + 10 ** ((a - (h + ELO_HOME_ADV)) / 400))
        actual_home = 1.0 if row.FTHG > row.FTAG else 0.5 if row.FTHG == row.FTAG else 0.0
        shift = ELO_K * (actual_home - expected_home)
        ratings[row.HomeTeam] = h + shift
        ratings[row.AwayTeam] = a - shift

    matches = matches.copy()
    matches["Home_Elo"] = home_elos
    matches["Away_Elo"] = away_elos
    return matches, ratings


# ---------------------------------------------------------------------------
# 3. Recent form
# ---------------------------------------------------------------------------
def team_view(matches):
    """One row per team per match (home and away), sorted by team and date."""
    home = pd.DataFrame({
        "match_id": matches.index, "side": "home", "Date": matches["Date"], "Team": matches["HomeTeam"],
        "GoalsFor": matches["FTHG"], "GoalsAgainst": matches["FTAG"],
        "Shots": matches["HS"], "ShotsOnTarget": matches["HST"], "Corners": matches["HC"],
    })
    away = pd.DataFrame({
        "match_id": matches.index, "side": "away", "Date": matches["Date"], "Team": matches["AwayTeam"],
        "GoalsFor": matches["FTAG"], "GoalsAgainst": matches["FTHG"],
        "Shots": matches["AS"], "ShotsOnTarget": matches["AST"], "Corners": matches["AC"],
    })
    teams = pd.concat([home, away], ignore_index=True)
    return teams.sort_values(["Team", "Date"], kind="stable").reset_index(drop=True)


def add_form(matches):
    """Add both teams' recent form *before* the match.

    Returns the matches with home_*/away_* form columns, plus each team's
    latest form *after* its last match (used for upcoming games).
    """
    teams = team_view(matches)
    grouped = teams.groupby("Team")[FORM_STATS]

    # shift(1): only matches played before this one count (no leakage)
    before = grouped.transform(lambda x: x.shift(1).ewm(span=FORM_SPAN, adjust=False).mean())
    after = grouped.transform(lambda x: x.ewm(span=FORM_SPAN, adjust=False).mean())

    teams_before = pd.concat([teams[["match_id", "side"]], before], axis=1)
    latest_form = pd.concat([teams[["Team"]], after], axis=1).groupby("Team").last()

    matches = matches.copy()
    for side in ["home", "away"]:
        side_form = teams_before[teams_before["side"] == side].set_index("match_id")
        matches = matches.join(side_form[FORM_STATS].add_prefix(f"{side}_"))
    return matches, latest_form


def build_dataset(data_dir=DATA_DIR):
    """Load data and build all features. Returns (matches, final_elo, latest_form)."""
    matches = load_matches(data_dir)
    matches, final_elo = add_elo(matches)
    matches, latest_form = add_form(matches)
    matches["elo_diff"] = matches["Home_Elo"] - matches["Away_Elo"]
    return matches, final_elo, latest_form


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
def make_models():
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=20,
            random_state=SEED, n_jobs=-1),
    }


def trainable(matches):
    """Matches we can learn from: 2005-06 onwards, with all features present."""
    ok = (matches["Season"] >= FIRST_TRAIN_SEASON) & matches[FEATURES].notna().all(axis=1)
    return matches[ok]


def probs_in_order(model, X):
    """Predicted probabilities with columns in CLASSES order (H, D, A)."""
    p = model.predict_proba(X)
    order = [list(model.classes_).index(c) for c in CLASSES]
    return p[:, order]


def log_loss(y_true, probs):
    """Average of -log(probability given to what actually happened). Lower is better.

    Guessing 1/3 for everything gives log(3) = 1.099.
    """
    true_idx = pd.Series(y_true).map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    p_true = np.clip(probs[np.arange(len(probs)), true_idx], 1e-15, 1)
    return float(-np.mean(np.log(p_true)))


def score(y_true, probs):
    preds = np.array(CLASSES)[probs.argmax(axis=1)]
    return {
        "Accuracy": accuracy_score(y_true, preds),
        "Log loss": log_loss(y_true, probs),
        "Draws predicted": int((preds == "D").sum()),
    }


def bookmaker_probs(df):
    """Turn average bookmaker odds into probabilities (removing their margin)."""
    implied = 1 / df[["AvgH", "AvgD", "AvgA"]].to_numpy()
    return implied / implied.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 5. Evaluation
# ---------------------------------------------------------------------------
def evaluate(matches):
    data = trainable(matches)
    train = data[data["Date"] < VALID_START]
    valid = data[(data["Date"] >= VALID_START) & (data["Date"] < TEST_START)]
    train_full = data[data["Date"] < TEST_START]
    test = data[data["Date"] >= TEST_START]

    # Step A: choose the model on the validation season (2023-24) only.
    print(f"Validation season 2023-24 ({len(valid)} matches), trained on "
          f"{train['Season'].min()}-{train['Season'].max() + 1}:")
    valid_scores = {}
    for name, model in make_models().items():
        model.fit(train[FEATURES], train["FTR"])
        valid_scores[name] = score(valid["FTR"], probs_in_order(model, valid[FEATURES]))
        print(f"  {name:<20} log loss {valid_scores[name]['Log loss']:.4f}  "
              f"accuracy {valid_scores[name]['Accuracy']:.1%}")
    best_name = min(valid_scores, key=lambda n: valid_scores[n]["Log loss"])
    print(f"  -> chosen: {best_name}\n")

    # Step B: retrain on everything before the test period, score once on test.
    rows = {}
    n = len(test)

    # Baseline 1: always predict a home win, with the training-set frequencies.
    freq = train_full["FTR"].value_counts(normalize=True).reindex(CLASSES).to_numpy()
    rows["Always home win (baseline)"] = score(test["FTR"], np.tile(freq, (n, 1)))

    # Baseline 2: Elo rating difference only.
    elo_only = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    elo_only.fit(train_full[["elo_diff"]], train_full["FTR"])
    rows["Elo only (baseline)"] = score(test["FTR"], probs_in_order(elo_only, test[["elo_diff"]]))

    # Our models.
    for name, model in make_models().items():
        model.fit(train_full[FEATURES], train_full["FTR"])
        label = f"{name} (chosen)" if name == best_name else name
        rows[label] = score(test["FTR"], probs_in_order(model, test[FEATURES]))

    # Bookmakers: the "target to beat".
    has_odds = test[["AvgH", "AvgD", "AvgA"]].notna().all(axis=1)
    if has_odds.all():
        rows["Bookmakers (avg odds)"] = score(test["FTR"], bookmaker_probs(test))

    table = pd.DataFrame(rows).T
    table["Accuracy"] = (table["Accuracy"] * 100).round(1).astype(str) + "%"
    table["Log loss"] = table["Log loss"].astype(float).round(3)
    table["Draws predicted"] = table["Draws predicted"].astype(int)
    print(f"Test: {n} matches from {test['Date'].min():%d %b %Y} "
          f"to {test['Date'].max():%d %b %Y}")
    print(f"Actual results: {test['FTR'].value_counts(normalize=True).reindex(CLASSES).round(3).to_dict()}\n")
    print(table.to_string())
    return table


# ---------------------------------------------------------------------------
# 6. Predict an upcoming match
# ---------------------------------------------------------------------------
def train_final_model(matches):
    """Train the chosen model on every match we have (used by the app)."""
    data = trainable(matches)
    model = make_models()[CHOSEN_MODEL]
    model.fit(data[FEATURES], data["FTR"])
    return model


def match_features(home, away, final_elo, latest_form):
    row = {"elo_diff": final_elo[home] - final_elo[away]}
    for s in FORM_STATS:
        row[f"home_{s}"] = latest_form.loc[home, s]
        row[f"away_{s}"] = latest_form.loc[away, s]
    return pd.DataFrame([row])[FEATURES]


def predict_match(model, home, away, final_elo, latest_form):
    """Return {'H': p, 'D': p, 'A': p} for home team vs away team."""
    probs = probs_in_order(model, match_features(home, away, final_elo, latest_form))[0]
    return dict(zip(CLASSES, probs))


if __name__ == "__main__":
    matches, final_elo, latest_form = build_dataset()
    evaluate(matches)

    model = train_final_model(matches)
    home, away = "Girona", "Getafe"
    p = predict_match(model, home, away, final_elo, latest_form)
    print(f"\nExample: {home} (home) vs {away}")
    print(f"  {home} win {p['H']:.1%} | Draw {p['D']:.1%} | {away} win {p['A']:.1%}")
