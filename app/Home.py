"""Run with streamlit run app/Home.py from the project root."""

from pathlib import Path

import streamlit as st
from components.explore import explorer, overview, scouting
from components.predictions import classification, evaluation, regression
from services.store import table

from scoutiq.settings import DATA, ROOT

st.set_page_config(page_title="ScoutIQ · Football Intelligence", page_icon="⚽", layout="wide")
style = (Path(__file__).parent / "assets/style.css").read_text()
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
pages = [
    "Overview",
    "Player Explorer",
    "Position Classification",
    "Scouting Engine",
    "Performance Prediction",
    "Model Evaluation",
    "Methodology",
]
with st.sidebar:
    st.markdown(
        """<div class="brand"><svg viewBox="0 0 40 44"><path fill="#37d6a1" d="M2 3H38V23Q36 34 20 42Q4 34 2 23Z"/>
    <path stroke="#0d2033" stroke-width="3" fill="none" d="M3 19H37M13 4V10H27V4"/><circle cx="20" cy="19" r="7" stroke="#0d2033" stroke-width="3" fill="#37d6a1"/></svg>ScoutIQ</div>""",
        unsafe_allow_html=True,
    )
    page = st.radio("Football Intelligence", pages)
    st.divider()
    st.caption("TEK-UP · Football Intelligence")
    st.caption("Five leagues · Two seasons")
try:
    title, control = st.columns([3, 1])
    title.title(page if page != "Overview" else "Season overview")
    if page in ("Overview", "Player Explorer", "Scouting Engine"):
        season = control.selectbox("Season", DATA.seasons, label_visibility="collapsed")
        data = table("players_features")
        {"Overview": overview, "Player Explorer": explorer, "Scouting Engine": scouting}[page](
            data[data.season == season].sort_values("player")
        )
    elif page in ("Position Classification", "Performance Prediction"):
        task = "classification" if page == pages[2] else "regression"
        data = table(task + "_population").merge(
            table("splits/" + task), on="player_id", validate="one_to_one"
        )
        (classification if task == "classification" else regression)(data.sort_values("player"))
    elif page == "Model Evaluation":
        evaluation()
    else:
        st.markdown((ROOT / "docs/methodology.md").read_text(encoding="utf8"))
except FileNotFoundError as error:
    st.error(
        f"Missing {Path(error.filename).name if error.filename else 'artifact'}. Run python scripts/evaluate_all.py from the project root."
    )
except ValueError as error:
    st.error(f"Could not process these inputs. {error}")
