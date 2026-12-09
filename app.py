"""Streamlit demo: pick two La Liga teams and get Home / Draw / Away probabilities.

Run locally with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

import laliga_predictor as lp

st.set_page_config(page_title="La Liga Match Predictor", page_icon="⚽")


@st.cache_resource
def load():
    """Build features and train the model once, then reuse it for every visitor."""
    matches, final_elo, latest_form = lp.build_dataset()
    model = lp.train_final_model(matches)
    latest_season = matches["Season"].max()
    current = matches[matches["Season"] == latest_season]
    teams = sorted(set(current["HomeTeam"]) | set(current["AwayTeam"]))
    return matches, final_elo, latest_form, model, teams


matches, final_elo, latest_form, model, teams = load()
last_date = matches["Date"].max()

st.title("⚽ La Liga Match Predictor")
st.caption(
    f"Logistic regression on Elo ratings and recent form. "
    f"Data up to {last_date:%d %B %Y} (football-data.co.uk)."
)

col1, col2 = st.columns(2)
home = col1.selectbox("Home team", teams, index=teams.index("Girona") if "Girona" in teams else 0)
away_options = [t for t in teams if t != home]
away = col2.selectbox("Away team", away_options,
                      index=away_options.index("Getafe") if "Getafe" in away_options else 0)

p = lp.predict_match(model, home, away, final_elo, latest_form)

c1, c2, c3 = st.columns(3)
c1.metric(f"{home} win", f"{p['H']:.0%}")
c2.metric("Draw", f"{p['D']:.0%}")
c3.metric(f"{away} win", f"{p['A']:.0%}")

st.subheader("What the model sees")
form = pd.DataFrame({
    "Elo rating": [final_elo[home], final_elo[away]],
    **{f"Recent {s}": [latest_form.loc[home, s], latest_form.loc[away, s]]
       for s in lp.FORM_STATS},
}, index=[home, away]).round(1)
st.dataframe(form.T, width="stretch")

st.subheader("How good is it?")
st.markdown(
    "Tested on 578 matches from the 2024-25 and 2025-26 seasons it never saw while training:\n\n"
    "| Method | Accuracy | Log loss (lower is better) |\n"
    "|---|---|---|\n"
    "| Always home win | 45.2% | 1.068 |\n"
    "| Elo only | 54.5% | 0.970 |\n"
    "| **This model** | **55.7%** | **0.963** |\n"
    "| Bookmakers | 55.5% | 0.953 |\n\n"
    "Football is hard to predict: even bookmakers pick the right result only about 55% of the time."
)
