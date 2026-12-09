# ⚽ La Liga Match Predictor (2000–2026)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://naeem-laliga-predictor.streamlit.app)

**▶ Try it live: [naeem-laliga-predictor.streamlit.app](https://naeem-laliga-predictor.streamlit.app)**
(Pick two teams and get home win / draw / away win probabilities. If the app has
been asleep, click "wake up" and wait about 30 seconds.)

Predicts the result of a La Liga match (**home win, draw or away win**) from
25 years of historical results, using Elo ratings and each team's recent form.
The model is tested honestly on matches it never saw, and compared with simple
baselines and with the bookmakers.

## Results

Test set: **578 matches** from the 2024-25 season and 2025-26 up to 19 January 2026.
The model was trained only on earlier seasons.

| Method | Accuracy | Log loss ↓ |
|---|---|---|
| Always predict home win | 45.2% | 1.068 |
| Elo rating difference only | 54.5% | 0.970 |
| **Logistic regression (this model)** | **55.7%** | **0.963** |
| Random forest (same features) | 52.1% | 0.974 |
| Bookmakers (average pre-match odds) | 55.5% | 0.953 |

- **Accuracy** = how often the most likely outcome was the real one.
- **Log loss** = how good the probabilities are (lower is better; guessing ⅓ each gives 1.099).
  This matters more than accuracy for a probability model.

**What this shows:** the model beats both simple baselines and matches the
bookmakers on accuracy, but the bookmakers still give slightly better
probabilities (log loss 0.953 vs 0.963). Like most football models, it almost
never picks a draw as the single most likely result, even though 26% of matches
end level. Its draw *probabilities* are still used in the log loss.

## How it works

1. **Data:** season CSVs from [football-data.co.uk](https://www.football-data.co.uk/spainm.php) in `data/raw/`, 2000-01 to 2025-26.
2. **Elo ratings:** each team starts at 1500 and gains or loses points after every
   match. Home teams get a 60-point advantage when calculating the expected result,
   and every summer ratings move 20% back towards 1500.
3. **Recent form:** for both teams, exponentially weighted averages over about the
   last 5 matches of goals scored, goals conceded, shots, shots on target and corners.
4. **No leakage:** every feature only uses matches played *before* the one being predicted.
5. **One row per match** from the home team's point of view, so each match is counted once.
6. **Train / validation / test split by time:**
   - train on 2005-06 to 2022-23. Shots data starts in 2005-06, so 2000-2005 is
     used only to warm up the Elo ratings.
   - choose the model on 2023-24 (lowest log loss).
   - retrain on everything up to 2023-24 and score once on 2024-25 and 2025-26.

One test match (Villarreal vs Oviedo, 15 Aug 2025) is skipped because Oviedo had
no shots history yet.

## Run it

```bash
git clone https://github.com/NaeemAriful/La-Liga-Predictor-ML.git
cd La-Liga-Predictor-ML
pip install -r requirements.txt

python laliga_predictor.py   # train, evaluate and print the results table
streamlit run app.py         # interactive demo in your browser
```

## Files

| File | What it does |
|---|---|
| `laliga_predictor.py` | Loads data, builds Elo and form features, trains, evaluates, predicts |
| `app.py` | Streamlit demo: pick two teams and get probabilities |
| `data/raw/*.csv` | One CSV per season |
| `requirements.txt` | Python packages |

## Ideas for next steps

- Add expected goals (xG) and team news (injuries, rest days).
- Model goals directly (Poisson / Dixon–Coles) to get better draw probabilities.
- Update the data automatically each week.
